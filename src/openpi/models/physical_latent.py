"""Projection head for environment-level physical latent conditioning."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp


class PhysicalLatentProjector(nnx.Module):
    """Projects one physical latent vector into prefix tokens for PaliGemma."""

    def __init__(
        self,
        input_dim: int,
        token_count: int,
        token_width: int,
        hidden_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        if min(input_dim, token_count, token_width, hidden_dim) <= 0:
            raise ValueError("Physical latent projector dimensions must all be positive.")

        self.input_dim = input_dim
        self.token_count = token_count
        self.token_width = token_width
        self.input_projection = nnx.Linear(input_dim, hidden_dim, rngs=rngs)
        self.output_projection = nnx.Linear(hidden_dim, token_count * token_width, rngs=rngs)

    def __call__(self, physical_latent: jax.Array) -> jax.Array:
        if physical_latent.ndim != 2:
            raise ValueError(
                f"physical_latent must have shape [batch, latent_dim], got {physical_latent.shape}."
            )
        if physical_latent.shape[-1] != self.input_dim:
            raise ValueError(
                f"physical_latent has dimension {physical_latent.shape[-1]}, expected {self.input_dim}."
            )

        hidden = nnx.swish(self.input_projection(physical_latent))
        projected = self.output_projection(hidden)
        return jnp.reshape(projected, (physical_latent.shape[0], self.token_count, self.token_width))
