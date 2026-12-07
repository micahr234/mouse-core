from __future__ import annotations

from typing import Any, cast
from tests._event_fixtures import encode_measurement, measurement_events

"""Tests for Tokenizer (fake tokenizer / embeddings, no Hub)."""
from tests._model_helpers import simple_model
from tests._token_batch_helpers import embed_batch


import torch
import torch.nn as nn
from mouse_core.data import Tokenizer
from tests._token_batch_helpers import (
    IntIdTokenizer,
    batch_to_packed,
    batch_to_token_batch,
)

from mouse_core.models import Embedding
from mouse_core.models.backbone import IdentityBackbone
from mouse_core.models.mlp import MLP


class _FakeTokenizer:

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None):
        ids = [ord(c) % 20 + 1 for c in text] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


_DEFAULT_FIELDS: list[dict[str, Any]] = [
    {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
    {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "observation", "format": '{observation}'},
    {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "reward", "format": lambda ctx: f"{ctx['reward']}" if ('reward' in ctx and ctx['reward'] != 0.0) else ""},
    {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "repeat_episode_done", "format": lambda ctx: f"{ctx['repeat_episode_done']}" if ('repeat_episode_done' in ctx and ctx['repeat_episode_done'] != 0) else ""},
]


def _tokenizer_fields(fields: list[dict[str, Any]], head_output: str = "action") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for field in fields:
        data = dict(field)
        if data.get("type") == "text" and "format" not in data:
            data["format"] = "{" + data["input_field"] + "}"
        if data.get("input_field") == head_output:
            data["head_output"] = "all"
        out.append(data)
    return out


def _obj(*names: str) -> list[dict[str, str]]:
    return [{"input_field": name} for name in names]


def _text_pair(hidden_dim: int = 8, **kwargs):
    vocab = 32
    emb = kwargs.pop("embed_tokens", None)
    hf_tok = kwargs.pop("tokenizer", _FakeTokenizer())
    input_fields = kwargs.pop("input_fields", list(_DEFAULT_FIELDS))
    image_tokenizer = kwargs.pop("image_tokenizer", None)
    objective_fields = kwargs.pop(
        "objective_fields",
        _obj("action", "observation", "reward", "repeat_episode_done", "episode_done"),
    )
    head_output = kwargs.pop("head_output", "action")
    if kwargs:
        raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")
    fields = _tokenizer_fields(input_fields, head_output=head_output)
    if not any(
        field.get("input_field") == "repeat_episode_index"
        for field in fields
    ):
        head_at = next(
            (i for i, field in enumerate(fields) if field.get("head_output", "none") != "none"),
            len(fields),
        )
        fields.insert(
            head_at,
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        )
    backends = {"default": hf_tok}
    if image_tokenizer is not None:
        backends["image"] = image_tokenizer
        fields = [{**field, "tokenizer": "image"} if field["type"] == "image" else field for field in fields]
    tokenizer = Tokenizer(
        input_fields=fields,
        tokenizers=backends,
        objective_fields=objective_fields,
    )
    backbone = Embedding(hidden_dim=hidden_dim, vocab_size=vocab)
    if emb is not None:
        with torch.no_grad():
            backbone.embed_tokens.weight.copy_(emb.weight)
    if image_tokenizer is not None:
        from mouse_core.models import MultiEmbedding
        backbone = MultiEmbedding(embeddings={
            "default": backbone, "image": Embedding(hidden_dim=hidden_dim, vocab_size=vocab),
        })
    return tokenizer, backbone


def test_text_tokenizer_when_not_equals_omits_value() -> None:
    tokenizer, backbone = _text_pair()
    batch = [
        [
            {"observation": 1, "action": 0, "reward": 0.0, "repeat_episode_done": 0, "episode_done": 0},
            {"observation": 2, "action": 1, "reward": 1.0, "repeat_episode_done": 1, "episode_done": 0},
        ]
    ]
    tb, obj = batch_to_packed(tokenizer, batch)
    embeds = embed_batch(backbone, tb)
    indices = tb.to(embeds.device)["head_mask"].nonzero(as_tuple=True)[0]
    assert obj["reward"].dtype == torch.float32
    assert obj["action"].dtype == torch.float64
    assert obj["reward"].tolist() == [0.0, 1.0]
    assert embeds.ndim == 2 and embeds.shape[1] == 8
    # when not_equals shortens step 0 relative to step 1; head-output indices point at
    # each step's action token (the flagged head-output field).
    import numpy as np

    st0 = encode_measurement(tokenizer, {**batch[0][0], "grouping_id": 0})
    st1 = encode_measurement(tokenizer, {**batch[0][1], "grouping_id": 0})
    assert st0.T < st1.T
    assert embeds.shape[0] == st0.T + st1.T
    assert indices.tolist() == [
        int(np.flatnonzero(st0.head_mask)[0]),
        st0.T + int(np.flatnonzero(st1.head_mask)[0]),
    ]
    seen: list[str] = []

    class _CaptureTok:

        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ):
            seen.append(text)
            ids = [ord(c) % 20 + 1 for c in text] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    emb = nn.Embedding(32, 8)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[ord("0") % 20 + 1] = 7.0
    tokenizer2, backbone2 = _text_pair(tokenizer=_CaptureTok(), embed_tokens=emb)
    out = embed_batch(backbone2, batch_to_token_batch(tokenizer2, [[{'observation': 1, 'action': 0, 'reward': 0.0, 'repeat_episode_done': 0, 'episode_done': 0}]]))
    assert seen == ["0", "1"]
    matches = (out == 7.0).all(dim=-1)
    assert int(matches.sum().item()) == 1


def test_text_tokenizer_field_format_uses_str() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "reward", "format": '{reward}', "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"reward": 1.0, "grouping_id": 0})
    assert step.token_ids.tolist() == [ord(c) % 20 + 1 for c in "1.0"]


def test_text_tokenizer_field_format_spec() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "reward",
                "format": '{reward:.0f}',
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"reward": 1.0, "grouping_id": 0})
    assert step.token_ids.tolist() == [ord("1") % 20 + 1]


def test_text_tokenizer_omitted_input_field_is_const() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": ",value",
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    spec = next(field for field in tokenizer.input_fields if field.format == ",value")
    assert spec.input_field is None
    assert spec.format == ",value"
    step = encode_measurement(tokenizer, {"action": 3, "grouping_id": 0})
    assert step.token_ids.tolist() == [ord(c) % 20 + 1 for c in "3"] + [
        ord(c) % 20 + 1 for c in ",value"
    ]
    assert step.head_mask.tolist() == [False] * len("3") + [True] * len(",value")


def test_text_tokenizer_const_format_keeps_the_word_field() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": "field",
                "head_output": "all",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"action": 1})
    assert step.token_ids.tolist() == _enc("1") + _enc("field")


def test_text_tokenizer_unfiltered_format_uses_payload_names() -> None:
    tokenizer = Tokenizer(input_fields=[dict(type="text", format=",{value}", head_output="all")],
                          tokenizers={"default": _FakeTokenizer()})
    assert encode_measurement(tokenizer, {"value": 3}).token_ids.tolist() == _enc(",3")


def test_text_tokenizer_max_tokens_allows_at_limit() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": "x",
                "max_tokens": 1,
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"grouping_id": 0})
    assert len(step.token_ids) == 1


def test_text_tokenizer_max_tokens_raises_when_exceeded() -> None:
    import pytest

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": "xy",
                "max_tokens": 1,
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    with pytest.raises(ValueError, match="tokenized to 2 tokens"):
        encode_measurement(tokenizer, {"grouping_id": 0})


def test_text_tokenizer_max_tokens_must_be_positive() -> None:
    import pytest

    with pytest.raises(ValueError, match="max_tokens must be >= 1"):
        Tokenizer(
            input_fields=[
                {'descriptors': {'role': "sensor"},
                    "type": "text",
                    "format": "x",
                    "max_tokens": 0,
                    "head_output": "all",
                },
                {'descriptors': {'role': "sensor"},
                    "type": "text",
                    "input_field": "repeat_episode_index",
                    "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
                },
            ],
            tokenizers={"default": _FakeTokenizer()},
        )


def test_text_tokenizer_when_gates_cover_skip_literal_pattern() -> None:
    """Former skip/format_skipped=',' is two when-gated fields."""
    seen: list[str] = []

    class _CaptureTok:

        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ):
            seen.append(text)
            ids = [ord(c) % 20 + 1 for c in text] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}', "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "reward",
                "format": lambda ctx: f"{ctx['reward']:.0f}," if ('reward' in ctx and ctx['reward'] != 0.0) else "",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": lambda ctx: f',' if ('reward' in ctx and ctx['reward'] == 0.0) else "",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _CaptureTok()},
    )
    encode_measurement(tokenizer, {"action": 1, "reward": 0.0, "grouping_id": 0})
    encode_measurement(tokenizer, {"action": 1, "reward": 2.0, "grouping_id": 0})
    assert seen == ["1", ",", "1", "2,"]


def test_text_tokenizer_when_or_in_callable() -> None:
    """OR of emit reasons is written inside the callable with | / or."""

    def when_any_reward(ctx):
        if "reward" not in ctx:
            return False
        return (ctx["reward"] == 0.0) | (ctx["reward"] != 0.0)

    tok = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "reward",
                "format": lambda ctx: f"{ctx['reward']}" if when_any_reward(ctx) else "",
            },
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}', "head_output": "all"},
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    zero = encode_measurement(tok, {"action": 1, "reward": 0.0, "grouping_id": 0})
    assert zero.token_ids.tolist() == (
        _FakeTokenizer()("0.0")["input_ids"].view(-1).tolist() + _enc("1")
    )
    nonzero = encode_measurement(tok, {"action": 1, "reward": 2.0, "grouping_id": 0})
    assert nonzero.token_ids.tolist() == (
        _FakeTokenizer()("2.0")["input_ids"].view(-1).tolist() + _enc("1")
    )


def test_text_tokenizer_requires_field_format() -> None:
    import pytest

    with pytest.raises(ValueError, match="requires format="):
        Tokenizer(
            input_fields=[
                {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "observation", "head_output": "all"},
                {'descriptors': {'role': "sensor"},
                    "type": "text",
                    "input_field": "repeat_episode_index",
                    "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
                },
            ],
            tokenizers={"default": _FakeTokenizer()},
        )


def test_text_format_evaluates_expression_on_field() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": ',episode {repeat_episode_index+1}',
                "head_output": "all",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"repeat_episode_index": 0})
    assert step.token_ids.tolist() == _enc(",episode 1")


def test_text_tokenizer_format_rejects_unselected_names() -> None:
    import pytest
    with pytest.raises(ValueError, match="not selected"):
        Tokenizer(input_fields=[dict(type="text", input_field="observation", format="{field}")],
                  tokenizers={"default": _FakeTokenizer()})


def _enc(text: str) -> list[int]:
    return [ord(c) % 20 + 1 for c in text]


def test_optional_literal_text_uses_field_presence_and_roundtrips(tmp_path) -> None:
    from mouse_core.data import load_tokenizer, save_tokenizer

    tok = Tokenizer(tokenizers={"default": _FakeTokenizer()}, input_fields=[
        {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "inner_terminated", "format": ",terminated"},
        {'descriptors': {'role': "sensor"}, "type": "token", "format": "\n", "head_output": "all"},
    ])
    save_tokenizer(tokenizer=tok, path=tmp_path)
    loaded = load_tokenizer(repo_id_or_path=str(tmp_path), tokenizers={"default": _FakeTokenizer()})
    assert isinstance(loaded, Tokenizer)
    for encode in (tok, loaded):
        assert encode_measurement(encode, {}).token_ids.tolist() == _enc("\n")
        assert encode_measurement(encode, {"inner_terminated": None}).token_ids.tolist() == _enc("\n")
        # Emission follows presence; the collector decides which values to omit.
        for value in (True, False, 0):
            assert encode_measurement(encode, {"inner_terminated": value}).token_ids.tolist() == _enc(",terminated\n")


def test_text_tokenizer_const_and_when_gated_unescape_braces() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "a", "format": '{{{a}}}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": lambda ctx: f'{{-}}' if ('r' in ctx and ctx['r'] == 0) else "",
            },
            {'descriptors': {'role': "sensor"}, "type": "text", "format": "{{c}}", "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"a": 1, "r": 0, "grouping_id": 0})
    assert step.token_ids.tolist() == _enc("{1}") + _enc("{-}") + _enc("{c}")


def test_text_tokenizer_optional_missing_value_emits_nothing() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "a", "format": '{a},'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "r",
                "format": lambda ctx: f"{ctx['r']}," if ('r' in ctx and ctx['r'] != 0.0) else "",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": lambda ctx: f',' if ('r' in ctx and ctx['r'] == 0.0) else "",
            },
            {'descriptors': {'role': "sensor"}, "type": "text", "format": "\n", "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    assert encode_measurement(tokenizer, {"a": 1, "r": 0.0, "grouping_id": 0}).token_ids.tolist() == _enc("1,,\n")
    assert encode_measurement(tokenizer, {"a": 1, "r": None, "grouping_id": 0}).token_ids.tolist() == _enc("1,\n")
    assert encode_measurement(tokenizer, {"a": 1, "grouping_id": 0}).token_ids.tolist() == _enc("1,\n")


def test_missing_inputs_leave_constant_readout() -> None:
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "a", "format": '{a}'},
            {'descriptors': {'role': "sensor"}, "type": "token", "format": "x", "head_output": "all"},
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    assert encode_measurement(tokenizer, {}).token_ids.tolist() == _enc("x")
    assert encode_measurement(tokenizer, {"a": None}).token_ids.tolist() == _enc("x")


def test_unknown_tokenizer_types_rejected() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    for kind in ("discrete", "fourier", "continuous", "learnable", "end"):
        with pytest.raises(ValueError, match="unknown tokenizer modality type"):
            TokenizerModalitySpec(descriptors={'role': "sensor"}, type=kind, input_field="a")


def test_text_tokenizer_max_tokens_only_on_variable_length_types() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    for kwargs in (
        {'descriptors': {'role': "sensor"},
            "type": "token",
            "input_field": "a", "numeric_field": "a",
            "format": "*",
            "fourier_min": 0.0,
            "fourier_max": 1.0,
        },
        {'descriptors': {'role': "sensor"}, "type": "token", "format": "\n"},
    ):
        with pytest.raises(TypeError, match="does not accept max_tokens="):
            TokenizerModalitySpec(max_tokens=1, **kwargs)  # type: ignore[arg-type]
    assert TokenizerModalitySpec(descriptors={'role': "sensor"}, type="image", input_field="img", max_tokens=4).max_tokens == 4
    assert (
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="text", input_field="a", format='{a}', max_tokens=4).max_tokens
        == 4
    )


def test_text_tokenizer_repeated_filters_emit_in_order() -> None:
    tokenizer = Tokenizer(input_fields=[
        dict(type="text", input_field="value", format="{value}"),
        dict(type="token", input_field="value", format="x", head_output="all"),
    ], tokenizers={"default": _FakeTokenizer()})
    step = encode_measurement(tokenizer, {"value": 12})
    assert step.token_ids.tolist() == _enc("12x")
    assert step.head_mask.tolist() == [False, False, True]


def _capture_tokenizer(seen: list[str]):
    class _CaptureTok:
        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ):
            seen.append(text)
            ids = [ord(c) % 20 + 1 for c in text] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    return _CaptureTok()


def _ids_for(text: str) -> list[int]:
    return [ord(c) % 20 + 1 for c in text] or [1]


def test_text_input_index_emits_each_element_in_field_order() -> None:
    import numpy as np

    seen: list[str] = []
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "format": "["},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": '{observation:.2f}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 1,
                "format": ',{observation:.2f}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": "]",
                "head_output": "all",
            },
        ],
        tokenizers={"default": _capture_tokenizer(seen)},
    )
    step = encode_measurement(tokenizer, {"observation": [1.25, -0.5]})
    assert seen == ["[", "1.25", ",-0.50", "]"]
    assert step.token_ids.tolist() == (
        _ids_for("[") + _ids_for("1.25") + _ids_for(",-0.50") + _ids_for("]")
    )

    first = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "format": '{observation:.2f}',
                "head_output": "all",
            }
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    second = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "format": ',{observation:.2f}',
                "head_output": "all",
            }
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    assert encode_measurement(first, {"observation": 1.25}).token_ids.tolist() == _ids_for("1.25")
    assert encode_measurement(second, {"observation": -0.5}).token_ids.tolist() == _ids_for(",-0.50")

    seen.clear()
    swapped = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 1,
                "format": '{observation:.2f}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": ',{observation:.2f}',
                "head_output": "all",
            },
        ],
        tokenizers={"default": _capture_tokenizer(seen)},
    )
    encode_measurement(swapped, {"observation": [1.25, -0.5]})
    assert seen == ["-0.50", ",1.25"]

    for value in (
        np.array([1.25, -0.5]),
        torch.tensor([1.25, -0.5]),
    ):
        seen.clear()
        encode_measurement(tokenizer, {"observation": value})
        assert seen == ["[", "1.25", ",-0.50", "]"]


def test_text_scalar_without_input_index_renders_once() -> None:
    seen: list[str] = []
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "format": '{observation:.2f}',
                "head_output": "all",
            }
        ],
        tokenizers={"default": _capture_tokenizer(seen)},
    )
    encode_measurement(tokenizer, {"observation": 1.25})
    assert seen == ["1.25"]


def test_text_input_index_rejects_bad_shapes() -> None:
    import numpy as np
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    vector = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "format": '{observation}',
                "head_output": "all",
            }
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    assert encode_measurement(vector, {"observation": [1.25, -0.5]}).token_ids.tolist() == _enc("[1.25, -0.5]")

    indexed = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 1,
                "format": '{observation:.2f}',
                "head_output": "all",
            }
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    with pytest.raises(ValueError, match="requires a 1-D vector"):
        encode_measurement(indexed, {"observation": 1.25})
    with pytest.raises(ValueError, match="out of range"):
        encode_measurement(indexed, {"observation": [1.25]})
    with pytest.raises(ValueError, match="rank 2"):
        encode_measurement(indexed, {"observation": [[1.25, -0.5], [0.0, 1.0]]})

    with pytest.raises(ValueError, match="input_index must be >= 0"):
        TokenizerModalitySpec(descriptors={'role': "sensor"},
            type="text", input_field="observation", input_index=-1, format='{observation}'
        )


def test_text_input_index_repeated_filters_and_rejected_types() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": '{observation}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 1,
                "format": '{observation}',
                "head_output": "all",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": '{observation}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": '{observation}',
                "head_output": "all",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    with pytest.raises(ValueError, match="single input_field"):
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token", format="\n", input_index=0)
    with pytest.raises(ValueError, match="single input_field"):
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="text", format="c", input_index=0)
    with pytest.raises(TypeError, match="does not accept input_index="):
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="image", input_field="img", input_index=0)


def test_text_input_index_roundtrip(tmp_path) -> None:
    from mouse_core.data import load_tokenizer, save_tokenizer

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "format": "["},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 0,
                "format": '{observation:.2f}',
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "observation",
                "input_index": 1,
                "format": ',{observation:.2f}',
                "head_output": "all",
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    save_tokenizer(tokenizer=tokenizer, path=tmp_path)
    loaded = load_tokenizer(repo_id_or_path=str(tmp_path), tokenizers={"default": _FakeTokenizer()})
    assert isinstance(loaded, Tokenizer)
    assert [spec.input_index for spec in loaded.input_fields] == [None, 0, 1]


def test_token_modality_is_single_embed_row() -> None:
    D = 8
    emb = nn.Embedding(32, D)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[16] = 3.0
    tokenizer, backbone = _text_pair(
        hidden_dim=D,
        embed_tokens=emb,
        tokenizer=IntIdTokenizer(),
        input_fields=[{'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        objective_fields=_obj("action"),
    )
    tb = batch_to_token_batch(tokenizer, [[{"action": 16}]])
    embeds = embed_batch(backbone, tb)
    indices = tb.to(embeds.device)["head_mask"].nonzero(as_tuple=True)[0]
    assert embeds.shape[0] == 1
    assert int(indices[0].item()) == 0
    assert torch.equal(embeds[0], emb.weight[16])


def test_text_tokenizer_tokenizes_each_field_separately() -> None:
    seen: list[str] = []

    class _CaptureTok:

        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ):
            seen.append(text)
            ids = [ord(c) % 20 + 1 for c in text] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    emb = nn.Embedding(32, 8)
    tokenizer, backbone = _text_pair(
        tokenizer=_CaptureTok(),
        embed_tokens=emb,
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "observation", "format": 'o={observation}'},
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": 'a={action}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        objective_fields=_obj("action"),
    )
    embed_batch(backbone, batch_to_token_batch(tokenizer, [[{'observation': 3, 'action': 2}]]))
    assert seen == ["o=3", "a=2"]


def test_identity_embed_image_token_ids() -> None:
    D = 8

    def fake_image_tok(image):
        return [3, 4]

    emb = nn.Embedding(32, D)
    tokenizer, backbone = _text_pair(
        hidden_dim=D,
        embed_tokens=emb,
        image_tokenizer=fake_image_tok,
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "observation", "format": '{observation}'},
            {'descriptors': {'role': "sensor"}, "type": "image", "input_field": "pixels"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        objective_fields=_obj("observation", "pixels"),
        head_output="pixels",
    )
    batch = [[{"observation": 3, "pixels": [1, 2, 3]}]]
    tb, obj = batch_to_packed(tokenizer, batch)
    embeds = embed_batch(backbone, tb)
    indices = tb.to(embeds.device)["head_mask"].nonzero(as_tuple=True)[0]
    assert "pixels" in obj.keys()
    assert embeds.ndim == 2 and embeds.shape[1] == D
    # "3" (1 char → 1 token), then the two image tokens (the head-output tokens).
    assert indices.tolist() == [1, 2]
    assert embeds.shape[0] == 3


def test_text_tokenizer_missing_objective_field_raises() -> None:
    import pytest

    tokenizer, _ = _text_pair(objective_fields=_obj("action", "old_log_prob"))
    step = {"action": 1, "observation": "x", "reward": 1.0, "repeat_episode_done": 0, "grouping_id": 0}
    with pytest.raises(KeyError, match="old_log_prob"):
        encode_measurement(tokenizer, step)


def test_text_tokenizer_keeps_length_one_vector_as_vector() -> None:
    import numpy as np

    tokenizer, _ = _text_pair(objective_fields=_obj("action", "q"))
    step = {"action": 1, "observation": "x", "reward": 1.0, "repeat_episode_done": 0, "grouping_id": 0, "q": np.array([0.5])}
    st = encode_measurement(tokenizer, step)
    assert isinstance(st.objective_fields["q"], np.ndarray)
    assert st.objective_fields["q"].shape == (1,)


def test_text_model_card_describes_tokenizer(tmp_path) -> None:
    from mouse_core.models.io import _write_model_card
    model = simple_model(backbone=IdentityBackbone(hidden_dim=8), heads=({'action_value': (head := MLP(in_features=8, out_features=4, hidden_dim=8, num_layers=1, propagate_gradient=1.0, rms_norm_eps=1e-6))}), reasoner=None)
    path = tmp_path / 'README.md'
    _write_model_card(repo_id='user/mouse-text', model=model, path=path)
    text = path.read_text()
    assert 'embed_tokens' in text
    assert 'tokenizer' in text
    assert 'mouse_core.data.load_tokenizer' in text
    assert 'user/mouse-text' in text and 'stored in this repository' in text


def test_repeat_episode_index_emits_only_on_step_zero() -> None:
    """``repeat_episode_index`` is text only when ``step_index`` is 0, including a later episode."""
    seen: list[str] = []

    class _CaptureTok:

        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ):
            seen.append(text)
            ids = [ord(c) % 20 + 1 for c in text] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    tok = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f",e={ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": "\n",
                "max_tokens": 1,
                "head_output": "all",
            },
        ],
        tokenizers={"default": _CaptureTok()},
    )

    def rendered(*, repeat_episode_index: int, step_index: Any) -> list[str]:
        seen.clear()
        encode_measurement(tok,
            {
                "action": 1,
                "repeat_episode_index": repeat_episode_index,
                "step_index": step_index,
                "episode_index": 3,
            }
        )
        return list(seen)

    assert rendered(repeat_episode_index=0, step_index=0) == ["1", ",e=0", "\n"]
    assert rendered(repeat_episode_index=0, step_index=torch.tensor(0)) == ["1", ",e=0", "\n"]
    assert rendered(repeat_episode_index=0, step_index=1) == ["1", "\n"]
    assert rendered(repeat_episode_index=0, step_index=2) == ["1", "\n"]
    # Same episode, later episode, its own zero step.
    assert rendered(repeat_episode_index=4, step_index=0) == ["1", ",e=4", "\n"]
    assert rendered(repeat_episode_index=4, step_index=5) == ["1", "\n"]
    seen.clear()
    encode_measurement(tok, {"action": 1, "repeat_episode_index": 2, "episode_index": 3})
    assert seen == ["1", "\n"]


def test_token_repeat_episode_index_emits_only_on_step_zero() -> None:
    tok = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}', "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "repeat_episode_index",
                "format": lambda ctx: f"{ctx['repeat_episode_index']}" if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
        ],
        tokenizers={"default": IntIdTokenizer()},
    )
    zero = encode_measurement(tok, {"action": 1, "repeat_episode_index": 4, "step_index": 0, "episode_index": 0})
    assert zero.token_ids.tolist() == [1, 4]
    assert zero.head_mask.tolist() == [True, False]
    later = encode_measurement(tok, {"action": 1, "repeat_episode_index": 4, "step_index": 2, "episode_index": 0})
    assert later.token_ids.tolist() == [1]
    again = encode_measurement(tok, {"action": 1, "repeat_episode_index": 9, "step_index": 0, "episode_index": 0})
    assert again.token_ids.tolist() == [1, 9]


def test_removed_when_keyword_is_rejected() -> None:
    import pytest

    with pytest.raises(TypeError, match="unexpected keyword argument.*when"):
        Tokenizer(
            tokenizers={"default": _FakeTokenizer()},
            input_fields=[
                {'descriptors': {'role': "sensor"},
                    "type": "text",
                    "input_field": "repeat_episode_index",
                    "format": '{repeat_episode_index}',
                    "when": 0,
                    "head_output": "all",
                }
            ],
        )


def test_constant_format_callback_controls_emission() -> None:
    tok = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "format": lambda ctx: f'x' if ('step_index' in ctx and ctx['step_index'] == 0) else "",
            },
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}', "head_output": "all"},
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    zero = encode_measurement(tok, {"action": 1, "step_index": 0, "episode_index": 0})
    assert zero.token_ids.tolist() == _FakeTokenizer()("x")["input_ids"].view(-1).tolist() + _enc("1")
    later = encode_measurement(tok, {"action": 1, "step_index": 2, "episode_index": 0})
    assert later.token_ids.tolist() == _enc("1")


def _scaled(value: float, lo: float, hi: float) -> float:
    import numpy as np

    return float(np.float32(2.0 * (value - lo) / (hi - lo) - 1.0))


def _encoded(text: str) -> list[int]:
    return _FakeTokenizer()(text)["input_ids"].view(-1).tolist()


def test_numeric_field_tokenizes_star_and_stores_scaled_value() -> None:
    import pytest


    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "action",
                "format": '{action}',
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "token",
                "input_field": "observation", "numeric_field": "observation", "numeric_index": 0,
                "input_index": 0,
                "format": "*",
                "fourier_min": -4.8,
                "fourier_max": 4.8,
            },
            {'descriptors': {'role': "sensor"},
                "type": "token",
                "input_field": "observation", "numeric_field": "observation", "numeric_index": 1,
                "input_index": 1,
                "format": "*",
                "fourier_min": -10.0,
                "fourier_max": 10.0,
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"action": 0, "observation": [1.2, -5.0]})
    assert step.token_ids.tolist() == _encoded("0") + _encoded("*") + _encoded("*")
    mask = step.numeric_mask
    assert step.numeric_values[mask].tolist() == pytest.approx(
        [_scaled(1.2, -4.8, 4.8), _scaled(-5.0, -10.0, 10.0)]
    )
    assert step.numeric_values[~mask].tolist() == [0.0]
    # A value outside the window is stored, not clipped.
    wide = encode_measurement(tokenizer, {"action": 0, "observation": [20.0, 0.0]})
    assert wide.numeric_values[wide.numeric_mask][0].item() == pytest.approx(
        _scaled(20.0, -4.8, 4.8)
    )
    assert wide.numeric_values[wide.numeric_mask][0].item() > 1.0


def test_zero_numeric_values_keep_their_mask_through_prefix_packing_and_embedding() -> None:
    from mouse_core.data import pack_token_batch

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "token", "input_field": "prefix", "numeric_field": "prefix", "format": "*",
             "fourier_min": -1., "fourier_max": 1.},
            {'descriptors': {'role': "sensor"}, "type": "token", "format": "*", "head_output": "all"},
            {'descriptors': {'role': "sensor"}, "type": "token", "input_field": "observation", "numeric_field": "observation", "format": "*",
             "fourier_min": -1., "fourier_max": 1.},
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"prefix": 0., "observation": 0.})
    batch, batch_objective_data = pack_token_batch(steps=[step, step], sequence_ids=[0, 0])
    tensors = batch.to("cpu")
    # Every token has the same ID and value; only the mask distinguishes them.
    assert tensors["token_ids"].unique().numel() == 1
    assert not tensors["numeric_values"].any()
    assert tensors["numeric_mask"].dtype == torch.bool
    assert tensors["numeric_mask"].tolist() == [True, False, True, True, False, True]
    assert tensors["head_mask"].nonzero(as_tuple=True)[0].tolist() == [1, 4]
    assert batch_objective_data["step_ids"].tolist() == [0, 1]

    embedding = Embedding(hidden_dim=8, vocab_size=32, numeric_field_names=tokenizer.numeric_field_names, numeric_encoding="fourier")
    assert embedding.features.numeric[0] is not None
    with torch.no_grad():
        embedding.embed_tokens.weight.zero_()
        for projection in embedding.features.numeric:
            projection.get_parameter("proj.weight").fill_(1.)
    output = embed_batch(embedding, batch)
    numeric = tensors["numeric_mask"]
    assert torch.all(output[numeric] > 0)
    assert torch.count_nonzero(output[~numeric]) == 0
    output.sum().backward()
    gradient = embedding.features.numeric[0].get_parameter("proj.weight").grad
    assert gradient is not None
    assert gradient.abs().sum() > 0
    assert embedding.embed_tokens.weight.grad is not None
    assert embedding.embed_tokens.weight.grad.abs().sum() > 0

    continued, continued_objective_data = pack_token_batch(steps=[step], sequence_ids=[0])
    assert continued['numeric_mask'].tolist() == [True, False, True]
    assert continued["head_mask"].nonzero(as_tuple=True)[0].tolist() == [1]


def test_text_only_embedding_accepts_just_token_ids() -> None:
    embedding = Embedding(hidden_dim=8, vocab_size=32)
    token_ids = torch.tensor([2, 7, 2])
    output = embedding(token_ids)
    torch.testing.assert_close(output, embedding.embed_tokens(token_ids))
    torch.testing.assert_close(output, embedding(
        token_ids, numeric_values=torch.zeros(3), numeric_mask=torch.zeros(3, dtype=torch.bool),
    ))


def test_token_with_numeric_addition_allows_formatted_text() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token",
        input_field="observation", numeric_field="observation",
        format='{observation}', fourier_min=0., fourier_max=1.)
    TokenizerModalitySpec(descriptors={'role': "sensor"},
        type="token",
        input_field="x", numeric_field="x",
        format="field",
        fourier_min=0.0,
        fourier_max=2.0,
    )
    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "token",
                "input_field": "x", "numeric_field": "x",
                "format": "field",
                "fourier_min": 0.0,
                "fourier_max": 2.0,
                "head_output": "all",
            }
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    with pytest.raises(ValueError, match="expected 1"):
        encode_measurement(tokenizer, {"x": 1.0})


def test_numeric_requires_distinct_finite_bounds() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    with pytest.raises(ValueError, match="fourier_min"):
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token", input_field="a", numeric_field="a", format="*")
    with pytest.raises(ValueError, match="positive range"):
        TokenizerModalitySpec(descriptors={'role': "sensor"},
            type="token",
            input_field="a", numeric_field="a",
            format="*",
            fourier_min=1.0,
            fourier_max=1.0,
        )
    with pytest.raises(ValueError, match="require numeric_field"):
        TokenizerModalitySpec(descriptors={'role': "sensor"},
            type="text",
            input_field="a",
            format='{a}',
            fourier_min=0.0,
            fourier_max=1.0,
        )
    with pytest.raises(TypeError, match="tokenizers"):
        Tokenizer(  # type: ignore[call-arg]
            input_fields=[
                {'descriptors': {'role': "sensor"},
                    "type": "token",
                    "input_field": "a", "numeric_field": "a",
                    "format": "*",
                    "fourier_min": 0.0,
                    "fourier_max": 1.0,
                    "head_output": "all",
                }
            ]
        )


def test_numeric_config_roundtrip(tmp_path) -> None:
    from mouse_core.data import load_tokenizer, save_tokenizer

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}', "head_output": "all"},
            {'descriptors': {'role': "sensor"},
                "type": "token",
                "input_field": "observation", "numeric_field": "observation", "numeric_index": 0,
                "input_index": 0,
                "format": "*",
                "fourier_min": -4.8,
                "fourier_max": 4.8,
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    save_tokenizer(tokenizer=tokenizer, path=tmp_path)
    loaded = load_tokenizer(repo_id_or_path=str(tmp_path), tokenizers={"default": _FakeTokenizer()})
    assert isinstance(loaded, Tokenizer)
    spec = loaded.input_fields[1]
    assert spec.type == "token"
    assert spec.numeric_field == "observation"
    assert spec.format == "*"
    assert spec.input_index == 0
    assert spec.fourier_min == -4.8
    assert spec.fourier_max == 4.8
    row = {"action": 1, "observation": [0.0, 9.0]}
    assert encode_measurement(loaded, row).numeric_values.tolist() == encode_measurement(tokenizer, row).numeric_values.tolist()


def test_numeric_embed_adds_fourier_of_the_scaled_value() -> None:
    import pytest

    from mouse_core.data import pack_token_batch

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"},
                "type": "text",
                "input_field": "action",
                "format": '{action}',
                "head_output": "all",
            },
            {'descriptors': {'role': "sensor"},
                "type": "token",
                "input_field": "observation", "numeric_field": "observation",
                "format": "*",
                "fourier_min": -1.0,
                "fourier_max": 1.0,
            },
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    fresh = Embedding(hidden_dim=8, vocab_size=32, numeric_field_names=tokenizer.numeric_field_names, numeric_encoding="fourier")
    assert fresh.features.numeric[0] is not None
    assert torch.count_nonzero(fresh.features.numeric[0].get_parameter("proj.weight")) > 0
    low = encode_measurement(tokenizer, {"action": 0, "observation": -0.5})
    batch, batch_objective_data = pack_token_batch(
        steps=[low], sequence_ids=[0], batch_size=1
    )
    embeds = embed_batch(fresh, batch)
    mask = torch.tensor(low.numeric_mask)
    star = low.token_ids[low.numeric_mask]
    looked = fresh.embed_tokens.weight[torch.tensor(star.tolist())]
    assert not torch.allclose(embeds[mask], looked)
    high = encode_measurement(tokenizer, {"action": 0, "observation": 0.5})
    low_batch, low_batch_objective_data = pack_token_batch(
        steps=[low], sequence_ids=[0], batch_size=1
    )
    high_batch, high_batch_objective_data = pack_token_batch(
        steps=[high], sequence_ids=[0], batch_size=1
    )
    low_embeds = embed_batch(fresh, low_batch)
    high_embeds = embed_batch(fresh, high_batch)
    assert not torch.allclose(low_embeds[mask], high_embeds[mask])
    low_value = torch.tensor(low.numeric_values[low.numeric_mask])
    high_value = torch.tensor(high.numeric_values[high.numeric_mask])
    delta = high_embeds[mask] - low_embeds[mask]
    fourier_delta = fresh.features.numeric[0](high_value) - fresh.features.numeric[0](low_value)
    assert torch.allclose(delta, fourier_delta)
    text = ~mask
    assert torch.allclose(high_embeds[text], low_embeds[text])

    plain = Embedding(hidden_dim=8, vocab_size=32)
    with pytest.raises(ValueError, match="identities"):
        embed_batch(plain, low_batch)

    loss = low_embeds.sum()
    loss.backward()
    grad = fresh.features.numeric[0].get_parameter("proj.weight").grad
    assert grad is not None
    assert float(grad.abs().sum()) > 0.0


def test_token_field_emits_one_text_token() -> None:
    import pytest

    from mouse_core.data import TokenizerModalitySpec

    tokenizer = Tokenizer(
        input_fields=[
            {'descriptors': {'role': "sensor"}, "type": "text", "input_field": "action", "format": '{action}'},
            {'descriptors': {'role': "sensor"}, "type": "token", "format": "\n", "head_output": "all"},
        ],
        tokenizers={"default": _FakeTokenizer()},
    )
    step = encode_measurement(tokenizer, {"action": 0})
    assert step.token_ids.tolist() == _encoded("0") + _encoded("\n")
    assert step.head_mask.tolist() == [False, True]
    wide = Tokenizer(
        input_fields=[{'descriptors': {'role': "sensor"}, "type": "token", "format": "ab", "head_output": "all"}],
        tokenizers={"default": _FakeTokenizer()},
    )
    with pytest.raises(ValueError, match="expected 1"):
        encode_measurement(wide, {})
    assert TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token", format="x", input_field="a").input_field == "a"
    with pytest.raises(TypeError, match="max_tokens"):
        TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token", format="\n", max_tokens=1)
    with pytest.raises(TypeError, match="max_tokens"):
        TokenizerModalitySpec(descriptors={'role': "sensor"},
            type="token",
            input_field="a", numeric_field="a",
            format="*",
            fourier_min=0.0,
            fourier_max=1.0,
            max_tokens=1,
        )
    assert TokenizerModalitySpec(descriptors={'role': "sensor"}, type="token", format="{value}").input_field is None


def test_frequency_count_is_not_a_constructor_setting() -> None:
    import pytest
    with pytest.raises(TypeError, match="num_frequencies"):
        cast(Any, Embedding)(hidden_dim=4, vocab_size=8, num_frequencies=2)
