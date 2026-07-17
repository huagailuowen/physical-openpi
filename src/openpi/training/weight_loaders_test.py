import numpy as np

from openpi.training import weight_loaders


def test_merge_params_can_initialize_missing_physical_latent_head():
    reference = {
        "backbone": {"kernel": np.ones((2, 2), dtype=np.float32)},
        "physical_latent_projector": {"kernel": np.full((2, 2), 3.0, dtype=np.float32)},
    }
    checkpoint = {"backbone": {"kernel": np.zeros((2, 2), dtype=np.float32)}}

    merged = weight_loaders._merge_params(  # noqa: SLF001
        checkpoint,
        reference,
        missing_regex=".*(lora|physical_latent_projector).*",
    )

    np.testing.assert_array_equal(merged["backbone"]["kernel"], checkpoint["backbone"]["kernel"])
    np.testing.assert_array_equal(
        merged["physical_latent_projector"]["kernel"],
        reference["physical_latent_projector"]["kernel"],
    )
