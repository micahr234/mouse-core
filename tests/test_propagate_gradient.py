"""``propagate_gradient`` scales backbone grads through MLP head inputs."""

from __future__ import annotations

import copy

import pytest
import torch

from mouse_core.models.backbone import IdentityBackbone
from tests._model_helpers import simple_model
from mouse_core.models.mlp import MLP


def _filled_head(*, propagate_gradient: float) -> MLP:
    head = MLP(
        in_features=8,
        out_features=4,
        hidden_dim=8,
        rms_norm_eps=1e-6,
        num_layers=1,
        scale=1.0,
        propagate_gradient=propagate_gradient,
    )
    with torch.no_grad():
        for param in head.parameters():
            param.fill_(0.1)
    return head


def _backbone_grad(head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor | None:
    probe = hidden.detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    head(probe).sum().backward()
    return probe.grad


def test_propagate_gradient_scales_backbone_grad() -> None:
    """``1`` full flow; ``0`` detaches; ``0.5`` halves the backbone grad."""
    torch.manual_seed(0)
    hidden = torch.randn(3, 8)
    full_head = _filled_head(propagate_gradient=1.0)
    half_head = _filled_head(propagate_gradient=0.5)
    none_head = _filled_head(propagate_gradient=0.0)
    half_head.load_state_dict(full_head.state_dict())
    none_head.load_state_dict(full_head.state_dict())
    full = _backbone_grad(full_head, hidden)
    half = _backbone_grad(half_head, hidden)
    assert full is not None and half is not None
    assert torch.allclose(half, full * 0.5)
    assert _backbone_grad(none_head, hidden) is None
    assert any(
        param.grad is not None and float(param.grad.abs().sum()) > 0.0
        for param in none_head.parameters()
    )
    copied = copy.deepcopy(none_head)
    assert _backbone_grad(copied, hidden) is None
    assert any(
        param.grad is not None and float(param.grad.abs().sum()) > 0.0
        for param in copied.parameters()
    )


@pytest.mark.parametrize("bad", [None, True, -0.1, 1.1, float("nan"), float("inf")])
def test_propagate_gradient_rejects_bad_values(bad: object) -> None:
    with pytest.raises(ValueError, match="propagate_gradient"):
        MLP(
            in_features=8,
            out_features=4,
            hidden_dim=8,
            rms_norm_eps=1e-6,
            num_layers=1,
            propagate_gradient=bad,  # type: ignore[arg-type]
        )


def test_run_heads_fires_per_head_backward_hooks() -> None:
    """The pooled-state hook sees that head's scaled grad, not the sum."""
    torch.manual_seed(0)
    full = _filled_head(propagate_gradient=1.0)
    half = _filled_head(propagate_gradient=0.5)
    half.load_state_dict(full.state_dict())
    seen: dict[str, torch.Tensor | None] = {}

    def hook(name: str):
        def _hook(
            module: torch.nn.Module,
            grad_input: object,
            grad_output: object,
        ) -> None:
            del module, grad_output
            if isinstance(grad_input, tuple) and grad_input:
                seen[name] = grad_input[0]  # type: ignore[assignment]
            else:
                seen[name] = None

        return _hook

    full.register_full_backward_hook(hook("full"))
    half.register_full_backward_hook(hook("half"))
    hidden = torch.randn(3, 8, requires_grad=True)
    model = simple_model(backbone=IdentityBackbone(hidden_dim=8), heads={"full": full, "half_head": half}, reasoner=None)
    preds = model.head(h=hidden)
    (preds["full"].sum() + preds["half_head"].sum()).backward()
    full_grad = seen["full"]
    half_grad = seen["half"]
    assert full_grad is not None and half_grad is not None
    assert torch.allclose(half_grad, full_grad * 0.5)


def test_classification_head_accepts_propagate_gradient() -> None:
    head = MLP(
        in_features=8,
        out_features=4,
        hidden_dim=8,
        rms_norm_eps=1e-6,
        num_layers=1,
        propagate_gradient=0.0,
    )
    assert head.propagate_gradient == 0.0
    assert _backbone_grad(head, torch.randn(2, 8)) is None
