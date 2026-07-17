# Physical latent conditioning

This extension lets the JAX Pi0 and Pi0.5 flow models consume an environment-level physical latent `Z`. It is intended
for properties such as friction, gravity, compliance, or a learned compact environment memory that is shared by
multiple episodes.

## Architecture

The optional head is a two-layer MLP:

```text
Z [batch, latent_dim]
  -> Linear(latent_dim, hidden_dim)
  -> SiLU
  -> Linear(hidden_dim, token_count * paligemma_width)
  -> Z tokens [batch, token_count, paligemma_width]
```

The projected Z tokens are appended to the bidirectional PaliGemma prefix after image and language tokens. Therefore:

- image, language, and Z tokens share the same prefix attention block;
- the action expert can attend to Z through the existing prefix-to-suffix attention;
- action dimensions and the action head are unchanged;
- disabling the feature preserves the official model structure.

This first implementation targets the JAX Pi0 and Pi0.5 flow models. Pi0-FAST and the PyTorch implementation do not yet
consume `physical_latent`.

## Configuration

```python
from openpi.models import pi0_config

model_config = pi0_config.Pi0Config(
    physical_latent_dim=32,
    physical_latent_token_count=4,
    physical_latent_hidden_dim=256,
)
```

Each transformed sample must retain a float32 field with the configured width:

```python
sample["physical_latent"] = context_vector.astype("float32")  # shape: [32]
```

After batching, `Observation.from_dict` exposes it as `observation.physical_latent` with shape `[batch, 32]`. The model
raises an error if conditioning is enabled but the field is missing, which prevents accidentally training an
unconditioned policy.

The caller is responsible for applying the same Z normalization during training and inference. For BWM context tables,
load the selected record's `context` array, flatten it, and preserve the normalization used to train that table.

## Starting from an official checkpoint

Released openpi checkpoints do not contain the new projection head. `CheckpointWeightLoader` now restores official
weights while retaining the initialized `physical_latent_projector` parameters. This is the intended initialization path
for fine-tuning. A checkpoint saved after physical-latent training contains the complete model and can be loaded normally.

To train only the projection head, use:

```python
freeze_filter = model_config.get_physical_latent_only_freeze_filter()
```

Pass that filter to `TrainConfig.freeze_filter`. Full-model fine-tuning remains available by leaving the freeze filter at
its default.

## Stage 1 and test-time adaptation

For Stage 1, attach either an oracle physical value or a learned per-environment Z to every sample. Episodes from the same
environment can share the same vector.

For Stage 2, freeze model parameters and optimize only Z on support episodes. A minimal inner loop is:

```python
import dataclasses

import jax
import jax.numpy as jnp


def support_loss(z, *, model, rng, observation, actions):
    batch_z = jnp.broadcast_to(z[None, :], (actions.shape[0], z.shape[0]))
    conditioned = dataclasses.replace(observation, physical_latent=batch_z)
    return model.compute_loss(rng, conditioned, actions, train=False).mean()


for learning_rate in schedule:
    gradient = jax.grad(support_loss)(
        z,
        model=model,
        rng=fixed_support_rng,
        observation=support_observation,
        actions=support_actions,
    )
    z = z - learning_rate * gradient
```

Keep support examples and diffusion noise/timestep randomness fixed while comparing inner-loop schedules; otherwise
gradient noise can be mistaken for physical adaptation. The adapted Z can then be reused for query episodes from the same
environment.
