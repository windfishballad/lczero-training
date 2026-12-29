"""Tests of the policy loss which blends the policies of two networks."""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lczero_training.model.loss_function import PolicyLoss, _unpack_policies
from lczero_training.model.model import ModelPrediction
from lczero_training.training.state import TrainingSample
from proto.training_config_pb2 import PolicyBlendConfig, PolicyLossConfig

MOVES = 30
RNG = np.random.default_rng(1)
VISITS = RNG.dirichlet(np.full(MOVES, 0.3))
OTHER = RNG.dirichlet(np.full(MOVES, 0.3))
LOGITS = RNG.normal(size=1858)


def _pack(visits: np.ndarray, other: np.ndarray) -> np.ndarray:
    # As PackPolicies() of lc0.
    packed = np.full(1858, -1.0, np.float32)
    packed[: len(visits)] = np.round(4095 * visits) * 4096 + np.round(
        4095 * np.sqrt(other)
    )
    return packed


def _loss(share: float, temperature: float, logits: jax.Array) -> jax.Array:
    loss = PolicyLoss(
        PolicyLossConfig(
            head_name="vanilla",
            type=PolicyLossConfig.KL,
            illegal_moves=PolicyLossConfig.MASK,
            blend=PolicyBlendConfig(share=share, temperature=temperature),
        )
    )
    prediction = ModelPrediction(
        value={}, policy={"vanilla": logits}, movesleft={}
    )
    sample = TrainingSample(
        inputs=jnp.zeros(1),
        probabilities=jnp.asarray(_pack(VISITS, OTHER)),
        values=jnp.zeros((7, 3)),
    )
    return cast(jax.Array, loss(prediction, sample))


def test_unpack() -> None:
    visits, other = _unpack_policies(jnp.asarray(_pack(VISITS, OTHER)))
    np.testing.assert_allclose(visits[:MOVES], VISITS, atol=2e-3)
    np.testing.assert_allclose(other[:MOVES], OTHER, atol=2e-3)
    assert (visits[MOVES:] == -1).all() and (other[MOVES:] == 0).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_is_the_blend_of_lc0(dtype: jnp.dtype) -> None:
    share, temperature = 0.2, 1.4
    policy = np.exp(LOGITS[:MOVES] / temperature)
    blend = (1 - share) * OTHER + share * policy / policy.sum()
    expected = np.sum(VISITS * np.log(VISITS / blend))
    np.testing.assert_allclose(
        _loss(share, temperature, jnp.asarray(LOGITS, dtype)),
        expected,
        atol=2e-2,
    )


def test_learns_what_the_other_network_misses() -> None:
    logits = jnp.asarray(LOGITS, jnp.float32)
    gradient_of = jax.jit(jax.value_and_grad(lambda x: _loss(0.2, 1.0, x)))
    first = None
    for _ in range(3000):
        value, gradient = gradient_of(logits)
        assert jnp.isfinite(gradient).all()
        assert (gradient[MOVES:] == 0).all()
        first = value if first is None else first
        logits = logits - 5.0 * gradient
    assert value < first
    learned = jax.nn.softmax(logits[:MOVES])
    missed = np.argmax(VISITS - 0.8 * OTHER)
    assert jnp.argmax(learned) == missed
