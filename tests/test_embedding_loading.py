"""Standalone table loading, independent of decoder construction and training."""
import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from transformers import (
    AutoModel, GPT2Config, GPT2Model, LlamaConfig, LlamaModel,
    Qwen3Config, Qwen3ForCausalLM, PreTrainedModel,
)

from mouse_core.models import Backbone, Embedding, LoRAConfig, MultiEmbedding


def _source(kind) -> PreTrainedModel:
    if kind == "gpt2":
        return GPT2Model(GPT2Config(vocab_size=16, n_embd=8, n_layer=1,
                                   n_head=2, n_inner=16, n_positions=16))
    config: dict[str, Any] = dict(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                  num_attention_heads=2, num_key_value_heads=2, intermediate_size=16)
    if kind == "llama":
        return LlamaModel(LlamaConfig(**config))
    return Qwen3ForCausalLM(Qwen3Config(**config, head_dim=4))


@pytest.mark.parametrize("kind", ["llama", "gpt2", "qwen3_lm"])
@pytest.mark.parametrize("sharded", [False, True])
def test_embedding_loads_only_the_table_without_allocating_a_decoder(tmp_path, monkeypatch, kind, sharded):
    source = _source(kind)
    cast(torch.nn.Module, source).to(dtype=torch.bfloat16)
    source.save_pretrained(tmp_path, max_shard_size="1KB" if sharded else "1GB")
    table = source.get_input_embeddings()
    assert isinstance(table, torch.nn.Embedding)
    expected = table.weight.detach().float().clone()
    build = AutoModel.from_config
    inspected = []

    def meta_layout(*args, **kwargs):
        model = build(*args, **kwargs)
        assert all(p.device.type == "meta" for p in model.parameters())
        inspected.append(True)
        return model

    def no_full_load(*args, **kwargs):
        raise AssertionError("loading an embedding must not load a decoder")

    monkeypatch.setattr(AutoModel, "from_config", meta_layout)
    monkeypatch.setattr(AutoModel, "from_pretrained", no_full_load)
    from transformers import modeling_utils
    load_state_dict = modeling_utils.load_state_dict
    loaded_files = []

    def load_shard(path, *args, **kwargs):
        loaded_files.append(Path(path).name)
        return load_state_dict(path, *args, **kwargs)

    monkeypatch.setattr(modeling_utils, "load_state_dict", load_shard)
    embedding = Embedding(pretrained=tmp_path, numeric_field_names=("sensor.value",), numeric_encoding="fourier",
                          hub_kwargs={"local_files_only": True})
    assert inspected == [True]
    assert len(loaded_files) == 1
    if sharded:
        index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
        table_key = {"gpt2": "wte.weight", "llama": "embed_tokens.weight",
                     "qwen3_lm": "model.embed_tokens.weight"}[kind]
        assert loaded_files == [index["weight_map"][table_key]]
    torch.testing.assert_close(embedding.embed_tokens.weight, expected, atol=0, rtol=0)
    assert embedding.hidden_dim == 8 and embedding.vocab_size == 16
    assert all(p.dtype == torch.float32 and p.requires_grad for p in embedding.parameters())
    assert set(embedding.state_dict()) == {"embed_tokens.weight", "features.numeric.0.proj.weight"}
    ids = torch.tensor([2, 5, 2])
    embedding.embed_tokens(ids).sum().backward()
    grad = embedding.embed_tokens.weight.grad
    assert grad is not None
    torch.testing.assert_close(grad[2], torch.full((8,), 2.))


def test_embedding_supports_local_pytorch_weights_and_checks_dimensions(tmp_path):
    source = _source("llama")
    source.config.save_pretrained(tmp_path)
    torch.save(source.state_dict(), tmp_path / "pytorch_model.bin")
    embedding = Embedding(pretrained=tmp_path)
    torch.testing.assert_close(embedding.embed_tokens.weight, source.get_input_embeddings().weight)
    with pytest.raises(ValueError, match="does not match"):
        Embedding(pretrained=tmp_path, hidden_dim=4)
    with pytest.raises(ValueError, match="does not match"):
        Embedding(pretrained=tmp_path, vocab_size=7)


@pytest.mark.parametrize("hidden_dim", [128, 256, 512])
@pytest.mark.parametrize("pretrained_scale", [None, 0.02, 0.2])
def test_fourier_initial_norm_matches_token_table(monkeypatch, hidden_dim, pretrained_scale):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if pretrained_scale is None:
            embedding = Embedding(vocab_size=64, hidden_dim=hidden_dim,
                                  numeric_field_names=("sensor.value",), numeric_encoding="fourier")
        else:
            table = torch.nn.Embedding(64, hidden_dim)
            with torch.no_grad():
                # A nonzero mean distinguishes RMS matching from std matching.
                table.weight.normal_(mean=pretrained_scale, std=pretrained_scale / 4)
            monkeypatch.setattr(
                "mouse_core.models.embedding.token.load_token_table",
                lambda pretrained, hub_kwargs: table,
            )
            embedding = Embedding(pretrained="test-table", numeric_field_names=("sensor.value",), numeric_encoding="fourier")
    assert embedding.features.numeric[0] is not None
    values = torch.linspace(-0.95, 0.95, 257)
    with torch.no_grad():
        output = embedding.features.numeric[0](values)
        token_norm = embedding.embed_tokens.weight.square().sum(-1).mean().sqrt()
        fourier_norm = output.square().sum(-1).mean().sqrt()
    assert fourier_norm.item() == pytest.approx(token_norm.item(), rel=0.15)
    assert not torch.allclose(output[0], output[-1])


def test_embedding_trainability_is_independent_of_backbone_lora():
    embedding = Embedding(hidden_dim=8, vocab_size=16, numeric_field_names=("sensor.value",), numeric_encoding="fourier")
    backbone = Backbone(architecture="qwen3", hidden_dim=8, num_layers=1,
                        num_heads=2,
                        dtype=torch.bfloat16, lora=LoRAConfig(rank=2))
    assert any(not p.requires_grad for p in backbone.parameters())
    assert all(p.requires_grad for p in embedding.parameters())
    embedding.embed_tokens.requires_grad_(False)
    assert embedding.features.numeric[0] is not None and embedding.features.numeric[0].get_parameter("proj.weight").requires_grad
    assert any(p.requires_grad for p in backbone.parameters())


@pytest.mark.parametrize("init_rms", [0.02, 0.2, 1.0])
def test_new_table_rms_and_fourier_scale_are_initialization_only(init_rms):
    torch.manual_seed(42)
    embedding = Embedding(vocab_size=128, hidden_dim=256, init_rms=init_rms,
                          numeric_field_names=("value",), numeric_encoding="fourier",
                          position_encoding="fourier")
    rms = lambda x: x.detach().square().mean().sqrt().item()
    assert rms(embedding.embed_tokens.weight) == pytest.approx(init_rms, rel=0.03)
    values = torch.linspace(-0.99, 0.99, 257)
    assert rms(embedding.features.numeric[0](values)) == pytest.approx(init_rms, rel=0.1)
    assert embedding.features.position is not None
    assert rms(embedding.features.position(values)) == pytest.approx(init_rms, rel=0.1)
    ids = torch.tensor([0, 1])
    before = embedding(ids).detach().clone()
    with torch.no_grad():
        embedding.embed_tokens.weight.mul_(3)
    torch.testing.assert_close(embedding(ids), before * 3)
    embedding(ids).sum().backward()
    assert embedding.embed_tokens.weight.grad is not None
    torch.testing.assert_close(embedding.embed_tokens.weight.grad[:2], torch.ones(2, 256))


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "0.02"])
def test_invalid_initial_rms(value):
    with pytest.raises(ValueError, match="init_rms"):
        Embedding(vocab_size=4, hidden_dim=8, init_rms=value)


def test_initial_rms_does_not_rescale_pretrained_tables(monkeypatch):
    torch.manual_seed(42)
    table = torch.nn.Embedding(128, 256)
    with torch.no_grad():
        table.weight.normal_(mean=0.01, std=0.02)
    original = table.weight.detach().clone()
    monkeypatch.setattr("mouse_core.models.embedding.token.load_token_table", lambda *args: table)
    with pytest.raises(ValueError, match="only applies to new tables"):
        Embedding(pretrained="reference", init_rms=0.02)
    reference = Embedding(pretrained="reference")
    reference_rms = original.square().mean().sqrt().item()
    fresh = Embedding(vocab_size=32, hidden_dim=256, init_rms=reference_rms)
    combined = MultiEmbedding(embeddings={"text": reference, "identity": fresh},
                              numeric_field_names=("value",), numeric_encoding="fourier")
    torch.testing.assert_close(reference.embed_tokens.weight, original, rtol=0, atol=0)
    assert fresh.embed_tokens.weight.square().mean().sqrt().item() == pytest.approx(reference_rms, rel=0.05)
    numeric = combined.features.numeric[0](torch.linspace(-0.99, 0.99, 257))
    assert numeric.square().mean().sqrt().item() == pytest.approx(reference_rms, rel=0.1)


def test_initial_rms_does_not_change_checkpoint_weights():
    original = Embedding(vocab_size=32, hidden_dim=64, init_rms=0.02)
    restored = Embedding(vocab_size=32, hidden_dim=64, init_rms=1.0)
    restored.load_state_dict(original.state_dict())
    torch.testing.assert_close(original(torch.tensor([0, 1])), restored(torch.tensor([0, 1])), rtol=0, atol=0)
