"""Tests of the loss of the reset mobility scores."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lczero_training.model.loss_function import ValueCategoricalLoss
from proto.training_config_pb2 import (
    BEST,
    RMOB_SCORE,
    ValueCategoricalLossConfig,
)


def _loss(weight: float) -> ValueCategoricalLoss:
    return ValueCategoricalLoss(
        ValueCategoricalLossConfig(
            head_name="winner", value_type=RMOB_SCORE, no_mate_weight=weight
        )
    )


LOGITS = jnp.asarray(np.random.default_rng(1).normal(size=25), jnp.float32)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_is_the_cross_entropy_without_weight(weight: float) -> None:
    for target in range(25):
        np.testing.assert_allclose(
            _loss(weight)._rmob_loss(LOGITS, jnp.float32(target)),
            -jax.nn.log_softmax(LOGITS)[target],
            rtol=1e-5,
        )


def test_weight_does_not_change_the_probability_of_a_mate() -> None:
    # With the best possible outputs, the mates have their real frequency, and
    # the other scores too.
    truth = np.random.default_rng(2).dirichlet(np.ones(25))
    truth[0] += 1.5
    truth /= truth.sum()
    loss = _loss(3.0)

    def mean_loss(logits: jax.Array) -> jax.Array:
        losses = jax.vmap(lambda t: loss._rmob_loss(logits, t))(
            jnp.arange(25, dtype=jnp.float32)
        )
        return jnp.dot(jnp.asarray(truth, jnp.float32), losses)

    gradient = jax.grad(mean_loss)(jnp.log(jnp.asarray(truth, jnp.float32)))
    np.testing.assert_allclose(gradient, 0.0, atol=1e-6)


def test_unknown_and_missing_scores() -> None:
    loss = _loss(3.0)
    value, gradient = jax.value_and_grad(loss._rmob_loss)(
        LOGITS, jnp.float32(-1)
    )
    assert value == 0
    assert not np.any(gradient)
    assert np.isnan(loss._rmob_loss(LOGITS, jnp.float32(np.nan)))


def test_weight_is_only_for_reset_mobility() -> None:
    with pytest.raises(ValueError):
        ValueCategoricalLoss(
            ValueCategoricalLossConfig(
                head_name="winner", value_type=BEST, no_mate_weight=3.0
            )
        )
