import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model
from openpi.models import physical_latent
from openpi.models import pi0_config


def test_projector_shape_and_input_gradient():
    projector = physical_latent.PhysicalLatentProjector(
        input_dim=32,
        token_count=4,
        token_width=64,
        hidden_dim=16,
        rngs=nnx.Rngs(0),
    )
    latent = jnp.ones((2, 32), dtype=jnp.float32)

    projected = projector(latent)
    gradient = jax.grad(lambda value: jnp.mean(jnp.square(projector(value))))(latent)

    assert projected.shape == (2, 4, 64)
    assert gradient.shape == latent.shape
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert bool(jnp.any(gradient != 0))


def test_pi0_config_adds_physical_latent_input_spec():
    config = pi0_config.Pi0Config(physical_latent_dim=32, physical_latent_token_count=4)
    observation, _ = config.inputs_spec(batch_size=3)

    assert observation.physical_latent.shape == (3, 32)
    assert observation.physical_latent.dtype == jnp.float32


def test_observation_preserves_physical_latent():
    latent = np.arange(64, dtype=np.float32).reshape(2, 32)
    observation = model.Observation.from_dict(
        {
            "image": {"base_0_rgb": np.zeros((2, 8, 8, 3), dtype=np.float32)},
            "image_mask": {"base_0_rgb": np.ones((2,), dtype=bool)},
            "state": np.zeros((2, 7), dtype=np.float32),
            "physical_latent": latent,
        }
    )

    np.testing.assert_array_equal(observation.physical_latent, latent)
    np.testing.assert_array_equal(observation.to_dict()["physical_latent"], latent)
