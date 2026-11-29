"""Unit tests for external DSpark checkpoint conversion."""

from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.dspark.converter import DSparkConverter
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _tiny_dspark_config(verifier="dummy"):
    return DSparkSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
        ),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=[0],
        mask_token_id=1,
        markov_rank=8,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        speculators_config=SpeculatorsConfig(
            algorithm="dspark",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=4)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=verifier, architectures=[]),
        ),
    )


def _source_config(**overrides):
    # DSpark keeps its algorithm fields flat at the top level (no dflash_config).
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3DSparkModel"],
        "block_size": 16,
        "mask_token_id": 151669,
        "target_layer_ids": [1, 9, 17, 25, 33],
        "num_anchors": 512,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    config.update(overrides)
    return config


class TestBuildConfig:
    @pytest.mark.parametrize(
        ("anchor_override", "expected_tokens"),
        [({}, 7), ({"sample_from_anchor": False}, 6)],
    )
    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_happy_path(self, mock_get_config, anchor_override, expected_tokens):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "architectures": ["Qwen3ForCausalLM"]},
            None,
        )
        config = DSparkConverter()._build_config(
            _source_config(block_size=7, **anchor_override), "Qwen/Qwen3-8B", None
        )

        assert config.speculators_config.algorithm == "dspark"
        assert config.speculators_config.verifier.name_or_path == "Qwen/Qwen3-8B"
        assert config.block_size == 7
        assert config.sample_from_anchor is (expected_tokens == 7)
        assert config.draft_vocab_size == 151936
        assert config.mask_token_id == 151669
        proposal = config.speculators_config.proposal_methods[0]
        assert isinstance(proposal, GreedyTokenProposalConfig)
        assert proposal.speculative_tokens == expected_tokens
        # target_layer_ids are offset by +1 to speculators hidden_states indices
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26, 34]
        # DSpark head fields round-trip onto the config
        assert config.markov_rank == 256
        assert config.markov_head_type == "vanilla"
        assert config.enable_confidence_head is True
        assert config.confidence_head_with_markov is True
        # non-transformer keys are stripped from transformer_layer_config
        assert config.transformer_layer_config.num_hidden_layers == 5
        assert not hasattr(config.transformer_layer_config, "markov_rank")
        assert not hasattr(config.transformer_layer_config, "target_layer_ids")
        assert not hasattr(config.transformer_layer_config, "sample_from_anchor")

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_embedding_layer_id_maps_to_zero(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        source = _source_config(target_layer_ids=[-1, 9, 17])
        config = DSparkConverter()._build_config(source, "Qwen/Qwen3-8B", None)
        # -1 (embedding output) maps to hidden_states index 0; the rest are +1.
        assert config.aux_hidden_state_layer_ids == [0, 10, 18]

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_explicit_aux_layer_ids_override(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        config = DSparkConverter()._build_config(
            _source_config(), "Qwen/Qwen3-8B", [3, 11, 19]
        )
        assert config.aux_hidden_state_layer_ids == [3, 11, 19]

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_hidden_size_mismatch_raises(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 2048}, None)
        with pytest.raises(ValueError, match="Architecture mismatch"):
            DSparkConverter()._build_config(_source_config(), "some/model", None)

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_missing_target_layer_ids_raises(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        source = _source_config()
        del source["target_layer_ids"]
        with pytest.raises(ValueError, match="target_layer_ids"):
            DSparkConverter()._build_config(source, "Qwen/Qwen3-8B", None)

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_missing_block_size_raises(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        source = _source_config()
        del source["block_size"]
        with pytest.raises(ValueError, match="block_size"):
            DSparkConverter()._build_config(source, "Qwen/Qwen3-8B", None)

    @patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
    def test_missing_mask_token_id_raises(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        source = _source_config()
        del source["mask_token_id"]
        with pytest.raises(ValueError, match="mask_token_id"):
            DSparkConverter()._build_config(source, "Qwen/Qwen3-8B", None)


@patch("speculators.convert.dspark.converter.DSparkConverter._save")
@patch("speculators.convert.dspark.converter.PretrainedConfig.get_config_dict")
@patch("speculators.convert.dspark.converter.load_checkpoint_weights")
@patch("speculators.convert.dspark.converter.load_checkpoint_config")
@patch("speculators.convert.dspark.converter.ensure_checkpoint_is_local")
def test_convert_forwards_cache_dir(
    local_checkpoint, load_config, load_weights, get_config, save, tmp_path
):
    local_checkpoint.return_value = tmp_path / "source"
    load_config.return_value = _source_config()
    load_weights.return_value = {}
    get_config.return_value = ({"hidden_size": 4096}, {})
    output_path = tmp_path / "converted"
    cache_dir = tmp_path / "cache"

    DSparkConverter().convert(
        "external/draft",
        output_path,
        "Qwen/Qwen3-8B",
        validate=False,
        cache_dir=cache_dir,
    )

    local_checkpoint.assert_called_once_with("external/draft", cache_dir)
    get_config.assert_called_once_with("Qwen/Qwen3-8B", cache_dir=cache_dir)
    save.assert_called_once()


class TestSave:
    def test_saves_and_validates_external_weights(self, tmp_path):
        verifier_path = tmp_path / "verifier"
        config = _tiny_dspark_config(str(verifier_path))
        verifier = Qwen3ForCausalLM(config.transformer_layer_config)
        verifier.save_pretrained(verifier_path)

        # Export a tiny draft with the flat weight names used by DeepSeek.
        source_path = tmp_path / "source"
        draft = DSparkDraftModel(config)
        draft.save_pretrained(source_path)
        source_weights = load_file(source_path / "model.safetensors")
        assert "fc.weight" in source_weights

        converter = DSparkConverter()
        output_path = tmp_path / "converted"
        assert converter._save(config, source_weights, output_path) == output_path
        converter._validate(output_path)

        converted_weights = load_file(output_path / "model.safetensors")
        assert converted_weights.keys() == source_weights.keys()
        for name, weight in source_weights.items():
            torch.testing.assert_close(converted_weights[name], weight)

        converted_weights["fc.weight"].fill_(torch.nan)
        save_file(
            converted_weights,
            output_path / "model.safetensors",
            metadata={"format": "pt"},
        )
        with pytest.raises(ValueError, match=r"NaN in backbone\.fc\.weight"):
            converter._validate(output_path)

    def test_unexpected_draft_weights_raise(self, tmp_path):
        with pytest.raises(ValueError, match="Unexpected keys.*extra.weight"):
            DSparkConverter()._save(
                _tiny_dspark_config(), {"extra.weight": torch.zeros(1)}, tmp_path
            )

    def test_missing_draft_weights_raise(self, tmp_path):
        # No source weights: every draft-body weight (fc, norm, hidden_norm,
        # layers.*, markov_head.*, confidence_head.*) is missing and must be
        # flagged, not silently kept as NaN. Raises before load_verifier_weights.
        with pytest.raises(ValueError, match="Draft weights missing"):
            DSparkConverter()._save(_tiny_dspark_config(), {}, tmp_path)
