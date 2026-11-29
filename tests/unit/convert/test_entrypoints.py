"""Unit tests for the external-checkpoint auto-conversion dispatch."""

from unittest.mock import patch

import pytest

from speculators.convert.entrypoints import (
    convert_model,
    maybe_convert_external_checkpoint,
)


@patch("speculators.convert.entrypoints.DSparkConverter", autospec=True)
def test_convert_model_dispatches_dspark(converter):
    convert_model(
        "external/draft",
        "Qwen/Qwen3-8B",
        "dspark",
        output_path="converted",
        validate_device="cpu",
        aux_hidden_state_layer_ids=[2, 10],
        cache_dir="cache",
    )
    converter.return_value.convert.assert_called_once_with(
        "external/draft",
        "converted",
        "Qwen/Qwen3-8B",
        validate=True,
        aux_hidden_state_layer_ids=[2, 10],
        cache_dir="cache",
    )


class TestMaybeConvertExternalCheckpoint:
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_speculators_checkpoint_passes_through(self, mock_cfg):
        mock_cfg.return_value = ({"speculators_model_type": "dflash"}, None)
        assert maybe_convert_external_checkpoint("some/speculators-model") == (
            "some/speculators-model"
        )

    @patch("speculators.convert.entrypoints.convert_model")
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_external_dflash_converts(self, mock_cfg, mock_convert):
        mock_cfg.return_value = ({"dflash_config": {}, "model_type": "qwen3"}, None)
        out = maybe_convert_external_checkpoint(
            "z-lab/Qwen3-8B-DFlash-b16",
            verifier="Qwen/Qwen3-8B",
            output_path="/tmp/out",
        )
        assert out == "/tmp/out"
        mock_convert.assert_called_once()
        assert mock_convert.call_args.kwargs["algorithm"] == "dflash"
        assert mock_convert.call_args.kwargs["verifier"] == "Qwen/Qwen3-8B"

    @pytest.mark.parametrize(
        "config", [{"markov_rank": 0}, {"architectures": ["Qwen3DSparkModel"]}]
    )
    @patch("speculators.convert.entrypoints.DSparkConverter", autospec=True)
    def test_external_dspark_takes_precedence_over_dflash(self, converter, config):
        out = maybe_convert_external_checkpoint(
            "external/draft",
            verifier="Qwen/Qwen3-8B",
            output_path="converted",
            cache_dir="cache",
            config_dict={"dflash_config": {}, **config},
        )
        assert out == "converted"
        converter.return_value.convert.assert_called_once_with(
            "external/draft",
            "converted",
            "Qwen/Qwen3-8B",
            validate=False,
            cache_dir="cache",
        )

    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_external_without_verifier_raises(self, mock_cfg):
        mock_cfg.return_value = ({"architectures": ["DFlashDraftModel"]}, None)
        with pytest.raises(ValueError, match="requires a verifier"):
            maybe_convert_external_checkpoint("z-lab/Qwen3-8B-DFlash-b16")

    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_unrecognized_format_raises(self, mock_cfg):
        mock_cfg.return_value = ({"model_type": "qwen3"}, None)
        with pytest.raises(NotImplementedError, match="unrecognized external"):
            maybe_convert_external_checkpoint("some/model", verifier="Qwen/Qwen3-8B")
