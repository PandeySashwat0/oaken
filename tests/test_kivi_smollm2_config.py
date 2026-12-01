from types import SimpleNamespace

import pytest

from kivi_main import _configure_kivi


def test_smollm2_uses_supported_group_size_for_64_wide_value_head():
    config = SimpleNamespace(
        head_dim=64,
        num_attention_heads=15,
        hidden_size=960,
    )

    configured = _configure_kivi("smollm2", config)

    assert configured.k_bits == 4
    assert configured.v_bits == 4
    assert configured.group_size == 64
    assert configured.residual_length == 128


def test_existing_llama_wrapper_defaults_remain_unchanged():
    config = SimpleNamespace(
        head_dim=128,
        num_attention_heads=32,
        hidden_size=4096,
    )

    configured = _configure_kivi("llama2", config)

    assert configured.group_size == 128
    assert configured.residual_length == 128


def test_kivi_rejects_geometry_that_cannot_be_packed_without_padding():
    config = SimpleNamespace(
        head_dim=64,
        num_attention_heads=15,
        hidden_size=960,
    )
    with pytest.raises(ValueError, match="must divide head_dim"):
        _configure_kivi("smollm2-invalid", config)
