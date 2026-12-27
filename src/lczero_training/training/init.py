import gzip
import logging
import os
import sys
from typing import Any, Optional, cast

import orbax.checkpoint as ocp
from flax import nnx
from google.protobuf import text_format

from lczero_training.convert.leela_to_jax import (
    LeelaImportOptions,
    fix_older_weights_file,
    leela_to_jax,
)
from lczero_training.convert.leela_to_modelconfig import leela_to_modelconfig
from lczero_training.model.loss_function import RMOB_SCORE_BUCKETS
from lczero_training.model.model import LczeroModel
from lczero_training.training.state import TrainingState
from proto import hlo_pb2, net_pb2
from proto.model_config_pb2 import ModelConfig
from proto.root_config_pb2 import RootConfig

logger = logging.getLogger(__name__)

# Input plane with the reset mobility accrual. It was all zeros before, so what
# the networks have as its weights means nothing.
_ACCRUAL_PLANE = 110


def _without_new_buckets(
    expected: ModelConfig, leela: ModelConfig
) -> tuple[ModelConfig, list[str]]:
    """Removes from the expected config the categorical outputs which the lc0
    network doesn't have. Returns the config and the names of these heads."""
    result = ModelConfig()
    result.CopyFrom(expected)
    leela_buckets = {
        head.name: head.num_categorical_buckets for head in leela.value_head
    }
    new_heads = []
    for head in result.value_head:
        if (
            head.num_categorical_buckets > 0
            and leela_buckets.get(head.name) == 0
        ):
            head.ClearField("num_categorical_buckets")
            new_heads.append(head.name)
    return result, new_heads


def _add_categorical_outputs(
    model_state: nnx.State, config: ModelConfig, head_names: list[str]
) -> None:
    """Adds newly initialized categorical outputs to an imported network. The
    other outputs of the network don't change."""
    new_state = nnx.state(LczeroModel(config=config, rngs=nnx.Rngs(params=42)))
    buckets = {
        head.name: head.num_categorical_buckets for head in config.value_head
    }
    for name in head_names:
        logger.info(f"Adding {buckets[name]} categorical outputs to {name}")
        head = cast(Any, model_state["value_heads"])[name]
        new_head = cast(Any, new_state["value_heads"])[name]
        head["categorical"] = new_head["categorical"]
    if "winner" in head_names and buckets["winner"] == RMOB_SCORE_BUCKETS:
        logger.info("Adding the reset mobility accrual to the inputs")
        kernel = cast(Any, model_state["embedding"])["embedding"]["kernel"]
        kernel.value = kernel.value.at[_ACCRUAL_PLANE].set(0.0)


def _load_lc0_model_state(
    path: str,
    expected_config: ModelConfig,
    compute_dtype: hlo_pb2.XlaShapeProto.Type,
    ignore_config_mismatch: bool = False,
) -> tuple[nnx.State, int]:
    """Load lc0 weights, validate config, return (model_state, training_steps)."""
    lc0_weights = net_pb2.Net()
    with gzip.open(path, "rb") as f:
        lc0_weights.ParseFromString(f.read())
    fix_older_weights_file(lc0_weights)

    leela_config = leela_to_modelconfig(
        lc0_weights, hlo_pb2.XlaShapeProto.F32, compute_dtype
    )
    expected_lc0_config, new_heads = _without_new_buckets(
        expected_config, leela_config
    )
    if leela_config != expected_lc0_config:
        if ignore_config_mismatch:
            logger.warning(
                "The provided lczero model configuration "
                "differs from the one in the config file (ignored)."
            )
        else:
            logger.error(
                "The provided lczero model configuration "
                "differs from the one in the config file."
            )
            logger.error(f"Config file model config: {expected_config}")
            logger.error(f"Leela model config: {leela_config}")
            sys.exit(1)

    import_options = LeelaImportOptions(
        weights_dtype=hlo_pb2.XlaShapeProto.F32, compute_dtype=compute_dtype
    )
    model_state = leela_to_jax(lc0_weights, import_options)
    if new_heads and not ignore_config_mismatch:
        _add_categorical_outputs(model_state, expected_config, new_heads)
    return model_state, lc0_weights.training_params.training_steps


def init(
    config_filename: str,
    lczero_model: Optional[str],
    seed: int = 42,
    dry_run: bool = False,
    swa_initial_nets: int = 0,
    override_training_steps: Optional[int] = None,
    overwrite: bool = False,
    no_copy_swa: bool = False,
    ignore_config_mismatch: bool = False,
) -> None:
    """
    Initializes a new training run.
    """

    config = RootConfig()
    logger.info("Reading configuration from proto file")
    with open(config_filename, "r") as f:
        text_format.Parse(f.read(), config)

    checkpoint_path = config.training.checkpoint.path
    checkpoint_exists = checkpoint_path and os.path.exists(checkpoint_path)

    if not dry_run and checkpoint_exists and not overwrite:
        logger.error(f"Checkpoint path {checkpoint_path} already exists.")
        sys.exit(1)

    logger.info("Creating initial training state from configuration")
    training_state = TrainingState.new_from_config(
        model_config=config.model,
        training_config=config.training,
    )

    if checkpoint_exists:
        logger.info(f"Loading from existing checkpoint: {checkpoint_path}")
        source_mgr = ocp.CheckpointManager(
            checkpoint_path,
            options=ocp.CheckpointManagerOptions(create=False),
        )
        training_state = source_mgr.restore(
            source_mgr.latest_step(),
            args=ocp.args.PyTreeRestore(training_state),
        )

    swa_enabled = config.training.HasField("swa")

    if lczero_model is None:
        if override_training_steps is not None:
            training_state = training_state.with_updated_step(
                override_training_steps
            )
        if swa_enabled and swa_initial_nets > 0:
            training_state = training_state.replace(
                jit_state=training_state.jit_state.replace(
                    num_averages=float(swa_initial_nets),
                )
            )
    else:
        logger.info(f"Loading lczero model: {lczero_model}")
        model_state, lc0_steps = _load_lc0_model_state(
            lczero_model,
            config.model,
            config.model.defaults.compute_dtype,
            ignore_config_mismatch,
        )
        step = override_training_steps or lc0_steps
        new_swa_state = (
            training_state.jit_state.swa_state
            if no_copy_swa
            else (model_state if swa_enabled else None)
        )
        training_state = training_state.replace(
            jit_state=training_state.jit_state.replace(
                model_state=model_state,
                swa_state=new_swa_state,
                num_averages=float(swa_initial_nets) if swa_enabled else 0.0,
            )
        ).with_updated_step(step)

    if dry_run:
        logger.info(
            f"Would save checkpoint to {config.training.checkpoint.path} "
            f"at step {training_state.jit_state.step}"
        )
    else:
        checkpoint_mgr = ocp.CheckpointManager(
            config.training.checkpoint.path,
            options=ocp.CheckpointManagerOptions(create=True),
        )

        step = training_state.jit_state.step
        if step in checkpoint_mgr.all_steps():
            logger.info(f"Deleting existing checkpoint at step {step}")
            checkpoint_mgr.delete(step)
            checkpoint_mgr.wait_until_finished()

        logger.info(
            f"Saving checkpoint to {config.training.checkpoint.path} at step {step}"
        )
        checkpoint_mgr.save(step=step, args=ocp.args.PyTreeSave(training_state))
        checkpoint_mgr.wait_until_finished()
    logger.info("Initialization complete.")
