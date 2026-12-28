"""Independent token, recurrence, cache and gradient checks for reasoning variants."""
from copy import deepcopy
from typing import Literal, overload

import pytest
import torch
from tests._reasoning_input_reference import input_reference
from torch import nn
from mouse_core.models import ReasoningActionValues, ReasoningActionHeads

from mouse_core.models import Backbone, Embedding, MultiEmbedding, SequentialReasoner
from mouse_core.objectives import final_reasoning_loss, value_reasoning_loss
from tests.test_residual_reasoning import CausalBackbone, batch


VARIANTS = [(True, False), (False, True), (True, True)]


@overload
def components(*, latent_residual_enabled, adaptive_depth: Literal[False], latent_feedback_scope, cap=3, real: Literal[False] = False) -> tuple[MultiEmbedding, CausalBackbone, SequentialReasoner, nn.Linear]: ...

@overload
def components(*, latent_residual_enabled, adaptive_depth: Literal[True], latent_feedback_scope, cap=3, real: Literal[False] = False) -> tuple[MultiEmbedding, CausalBackbone, SequentialReasoner, ReasoningActionHeads[nn.Linear, nn.Linear]]: ...

@overload
def components(*, latent_residual_enabled, adaptive_depth: Literal[False], latent_feedback_scope, cap=3, real: Literal[True]) -> tuple[MultiEmbedding, Backbone, SequentialReasoner, nn.Linear]: ...

@overload
def components(*, latent_residual_enabled, adaptive_depth: Literal[True], latent_feedback_scope, cap=3, real: Literal[True]) -> tuple[MultiEmbedding, Backbone, SequentialReasoner, ReasoningActionHeads[nn.Linear, nn.Linear]]: ...

@overload
def components(*, latent_residual_enabled, adaptive_depth: bool, latent_feedback_scope, cap=3, real: bool = False) -> tuple[MultiEmbedding, Backbone | CausalBackbone, SequentialReasoner, ReasoningActionHeads[nn.Linear, nn.Linear] | nn.Linear]: ...


def components(*, latent_residual_enabled, adaptive_depth, latent_feedback_scope, cap=3, real=False):
    torch.manual_seed(73)
    embedding = MultiEmbedding(embeddings={'text': Embedding(vocab_size=16, hidden_dim=8)})
    backbone = (Backbone(architecture='qwen3', hidden_dim=8, num_layers=1, num_heads=2,
                         head_dim=4, max_position_embeddings=128, dtype=torch.float32)
                if real else CausalBackbone())
    reasoner = SequentialReasoner(input_mlp_intermediate_dim=24, input_mlp_output_scale=100., min_depth=1, hidden_dim=8, max_depth=cap,
                                 latent_residual_enabled=latent_residual_enabled, latent_feedback_scope=latent_feedback_scope, adaptive_depth=adaptive_depth, rms_norm_eps=1e-6)
    head = ReasoningActionHeads(action_head=nn.Linear(8, 4), reasoning_control_head=nn.Linear(8, 2)) if adaptive_depth else nn.Linear(8, 4)
    return embedding, backbone, reasoner, head


def generate(parts, tokens, *, lengths=None, backend='uncached', cache=None, calls=None):
    embedding, backbone, reasoner, head = parts
    def select(values, indices, depths):
        if calls is not None:
            calls.extend(zip(indices.tolist(), depths.tolist(), strict=True))
        if not reasoner.adaptive_depth:
            assert torch.isfinite(values[:, -1]).all()
            return torch.full_like(depths, 3)
        desired = (torch.full_like(depths, reasoner.max_depth) if lengths is None else lengths[indices])
        return torch.where(depths < desired, 4, 2)
    return reasoner.generate(tokens, embedding=embedding, backbone=backbone, action_values=head,
                             select_actions=select, backend=backend, max_active_requests=2, cache=cache)


def reference_states(parts, tokens, generated):
    """Build literal causal histories, independent of materialized position metadata."""
    embedding, backbone, reasoner, _ = parts
    table = embedding.embeddings['text'].embed_tokens.weight
    outputs = []
    decision = 0
    for group in range(tokens['num_sequences']):
        history = []
        group_start = decision
        state = torch.zeros_like(embedding.embeddings["text"].embed_tokens.weight[9:10][0])
        selected = tokens['sequence_ids'] == group
        for row in selected.nonzero().flatten().tolist():
            token = int(tokens['token_ids'][row])
            if row not in tokens['head_token_ids']:
                history.append(table[token])
                continue
            if reasoner.latent_feedback_scope != "sequence":
                state = torch.zeros_like(embedding.embeddings["text"].embed_tokens.weight[9:10][0])
            per_depth = []
            for depth in range(int(generated.lengths[decision])):
                latent = (generated.states[decision, depth].detach()
                          if reasoner.latent_feedback_scope != "none" and (depth > 0 or
                              (reasoner.latent_feedback_scope == "sequence" and decision > group_start))
                          else torch.zeros_like(embedding.embeddings["text"].embed_tokens.weight[9:10][0]))
                continued = reasoner.latent_feedback_scope != "none" and (depth > 0 or
                    (reasoner.latent_feedback_scope == "sequence" and decision > group_start))
                history.append(input_reference(reasoner, latent) if continued else table[token])
                packed = torch.stack(history)
                hidden = backbone(packed, sequence_ids=torch.zeros(len(packed), dtype=torch.long))[-1]
                update = hidden.float()
                base = state if reasoner.latent_feedback_scope != "none" else torch.zeros_like(embedding.embeddings["text"].embed_tokens.weight[9:10][0])
                state = base + update if reasoner.latent_residual_enabled else update
                per_depth.append(state)
            per_depth.extend([per_depth[-1]] * (reasoner.max_depth - len(per_depth)))
            outputs.append(torch.stack(per_depth))
            decision += 1
    return torch.stack(outputs)


@pytest.mark.parametrize('latent_residual_enabled,adaptive_depth', [(r, a) for r in (False, True) for a in (False, True)])
@pytest.mark.parametrize('latent_feedback_scope', ['none', 'decision', 'sequence'])
@pytest.mark.parametrize('cap', [1, 3])
def test_variant_positions_and_outputs_match_literal_token_history(latent_residual_enabled, adaptive_depth, cap, latent_feedback_scope):
    parts = components(latent_residual_enabled=latent_residual_enabled, latent_feedback_scope=latent_feedback_scope, adaptive_depth=adaptive_depth, cap=cap)
    embedding, backbone, reasoner, _ = parts
    tokens = batch(((2, 9, 3, 9, 4), (5, 9)))
    tokens['head_token_ids'] = (tokens['token_ids'] == 9).nonzero().flatten()
    tokens['step_readout_ids'] = tokens['head_token_ids'].clone()
    lengths = torch.tensor([1, cap, min(2, cap)] if adaptive_depth else [cap] * 3)
    calls = []
    trace = generate(parts, tokens, lengths=lengths, calls=calls)
    assert trace.lengths.tolist() == lengths.tolist()
    assert sorted(calls) == sorted((i, k) for i, length in enumerate(lengths.tolist())
                                  for k in (range(1, length + 1) if adaptive_depth else [cap]))
    assert len(trace.tokens['token_ids']) == len(tokens['token_ids']) + int((lengths - 1).sum())
    assert trace.readout_positions.tolist() == (trace.initial_positions + lengths - 1).tolist()
    if latent_feedback_scope == "none":
        table = embedding.embeddings['text'].embed_tokens.weight
        torch.testing.assert_close(trace.tokens['latent_values'][trace.tokens['latent_mask']],
                                   torch.zeros(int(lengths.sum()), reasoner.hidden_dim))
    actual = reasoner(trace, embedding=embedding, backbone=backbone)
    torch.testing.assert_close(actual, reference_states(parts, tokens, trace))
    torch.testing.assert_close(actual, trace.states[:, 1:])

    target = deepcopy(parts)
    with torch.no_grad():
        target[0].embeddings['text'].embed_tokens.weight.add_(.4)
        target[1].linear.weight.mul_(.7)
        target[2].norm.weight.mul_(1.5)
        target[0].embeddings["text"].embed_tokens.weight[9:10].add_(.1)
        target[2].input_projection.down_proj.weight.mul_(.8)
    delayed = target[2](trace, embedding=target[0], backbone=target[1])
    torch.testing.assert_close(delayed, reference_states(target, tokens, trace))
    assert not torch.allclose(delayed, actual)


@pytest.mark.parametrize('latent_residual_enabled,adaptive_depth', [(r, a) for r in (False, True) for a in (False, True)])
@pytest.mark.parametrize('latent_feedback_scope', ['none', 'decision', 'sequence'])
@pytest.mark.parametrize('cap', [1, 3])
@torch.no_grad()
def test_real_cache_retains_exact_generated_token_count_and_replays(latent_residual_enabled, adaptive_depth, cap, latent_feedback_scope):
    parts = components(latent_residual_enabled=latent_residual_enabled, latent_feedback_scope=latent_feedback_scope, adaptive_depth=adaptive_depth, cap=cap, real=True)
    embedding, backbone, reasoner, _ = parts
    first = batch(((2, 9), (4, 5, 9)))
    second = batch(((3, 9), (6, 9)))
    full = batch(((2, 9, 3, 9), (4, 5, 9, 6, 9)))
    full['head_token_ids'] = (full['token_ids'] == 9).nonzero().flatten()
    full['step_readout_ids'] = full['head_token_ids'].clone()
    session = backbone.decode_session(2, max_batch_tokens=3, cache_capacity_tokens=1024)
    try:
        generated_first = generate(parts, first, backend='continuous', cache=session)
        assert list(session.lengths) == [2 + cap - 1, 3 + cap - 1]
        generated_second = generate(parts, second, backend='continuous', cache=session)
        assert list(session.lengths) == [4 + 2 * (cap - 1), 5 + 2 * (cap - 1)]
        expected = generate(parts, full)
        torch.testing.assert_close(generated_first.states, expected.states[[0, 2]], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(generated_second.states, expected.states[[1, 3]], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(reasoner(expected, embedding=embedding, backbone=backbone),
                                   expected.states[:, 1:], atol=3e-5, rtol=3e-5)
        backbone.eval()
        session.reset_rows([0])
        assert not session.generation_state[0]
        if latent_feedback_scope == "sequence":
            assert "reasoning_latent" in session.generation_state[1]
        partial_reset = generate(parts, second, backend='continuous', cache=session)
        torch.testing.assert_close(partial_reset.states[0], generate(parts, second).states[0], atol=3e-5, rtol=3e-5)
        session.reset_rows([0, 1])
        assert not any(session.generation_state)
        reset = generate(parts, second, backend='continuous', cache=session)
        torch.testing.assert_close(reset.states, generate(parts, second).states, atol=3e-5, rtol=3e-5)
    finally:
        session.close()


def test_fixed_depth_evaluates_environment_head_and_selector_only_at_final_update():
    parts = components(latent_residual_enabled=True, latent_feedback_scope="decision", adaptive_depth=False, cap=4)
    embedding, backbone, reasoner, head = parts
    evaluations, choices = [], []
    hook = head.register_forward_pre_hook(lambda _, args: evaluations.append(args[0].clone()))
    try:
        trace = generate(parts, batch(), calls=choices)
    finally:
        hook.remove()
    assert sorted(choices) == [(0, 4), (1, 4), (2, 4)]
    assert sum(len(states) for states in evaluations) == 3
    assert trace.lengths.tolist() == [4, 4, 4]


def test_final_only_head_loss_reaches_all_residual_updates_and_no_intermediate_head_outputs():
    embedding, backbone, reasoner, head = parts = components(latent_residual_enabled=True, latent_feedback_scope="decision", adaptive_depth=False)
    trace = generate(parts, batch(((2, 9),)))
    outputs = []
    def capture(_, args, output):
        output.retain_grad()
        outputs.append(output)
    hook = backbone.register_forward_hook(capture)
    states = reasoner(trace, embedding=embedding, backbone=backbone)
    hook.remove()
    values = head(states)
    values.retain_grad()
    selected = values[:, -1, 2]
    loss, details = final_reasoning_loss(q_values=selected, environment_targets=torch.tensor([3.]),
                                       lengths=trace.lengths, weights=torch.ones(1), think_reward=-.2)
    loss.backward()
    assert values.grad[:, :-1].count_nonzero() == 0
    assert values.grad[0, -1, 2] != 0
    assert (outputs[0].grad[trace.update_positions].abs().sum(-1) > 0).all()
    assert outputs[0].grad[trace.readout_positions].count_nonzero() > 0
    assert trace.readout_positions[-1] == len(trace.tokens['token_ids']) - 1
    assert details['td_target'].item() == pytest.approx(2.6)


def test_value_reasoning_trains_each_generated_output_and_repeated_initial_embedding():
    embedding, backbone, reasoner, head = parts = components(latent_residual_enabled=False, latent_feedback_scope="none", adaptive_depth=True)
    trace = generate(parts, batch(((2, 9),)))
    states = reasoner(trace, embedding=embedding, backbone=backbone)
    values = head(states)
    values.action_values.retain_grad()
    values.control_values.retain_grad()
    loss, _ = value_reasoning_loss(min_depth=1, q_values=values, target_q_values=ReasoningActionValues(values.action_values.detach(), values.control_values.detach()),
                                  lengths=trace.lengths, environment_actions=torch.tensor([2]),
                                  environment_targets=torch.tensor([3.]), weights=torch.ones(1),
                                  think_reward=-.2, gamma_think=1.)
    loss.backward()
    assert (values.control_values.grad[0] != 0).nonzero().tolist() == [[0, 1], [1, 1], [2, 0]]
    assert (values.action_values.grad[0] != 0).nonzero().tolist() == [[2, 2]]
    assert embedding.embeddings["text"].embed_tokens.weight.grad is not None
    assert embedding.embeddings["text"].embed_tokens.weight.grad[9:10].abs().sum() > 0
    assert embedding.embeddings['text'].embed_tokens.weight.grad is not None
    assert embedding.embeddings['text'].embed_tokens.weight.grad[9].count_nonzero() > 0
    assert reasoner.norm.weight.grad is None


@pytest.mark.parametrize('latent_residual_enabled,adaptive_depth', [(0, True), (True, 1), (None, False)])
def test_reasoner_requires_boolean_mechanism_settings(latent_residual_enabled, adaptive_depth):
    with pytest.raises(ValueError, match='booleans'):
        SequentialReasoner(input_mlp_intermediate_dim=24, input_mlp_output_scale=100., min_depth=1, hidden_dim=8, max_depth=2, latent_residual_enabled=latent_residual_enabled, latent_feedback_scope="decision" if latent_residual_enabled else "none",
                           adaptive_depth=adaptive_depth, rms_norm_eps=1e-6)


@pytest.mark.parametrize('latent_residual_enabled', [False, True])
def test_input_projection_standard_initialization_and_zero_head_gradient_startup(latent_residual_enabled):
    torch.manual_seed(19)
    reasoner = SequentialReasoner(input_mlp_intermediate_dim=24, input_mlp_output_scale=100., hidden_dim=8, min_depth=1, max_depth=1,
                                  latent_residual_enabled=latent_residual_enabled, latent_feedback_scope="decision" if latent_residual_enabled else "none", adaptive_depth=True, rms_norm_eps=1e-6)
    assert not hasattr(reasoner, "update_norm")
    for parameter in reasoner.input_projection.parameters():
        assert parameter.count_nonzero() > 0
        assert parameter.abs().max() <= 8 ** -.5
    embedding = MultiEmbedding(embeddings={"text": Embedding(vocab_size=16, hidden_dim=8)})
    hidden = torch.randn(3, 8, requires_grad=True)
    head = ReasoningActionHeads(action_head=nn.Linear(8, 4), reasoning_control_head=nn.Linear(8, 2))
    for parameter in head.parameters():
        nn.init.zeros_(parameter)
    optimizer = torch.optim.SGD([*reasoner.parameters(), *head.parameters()], lr=.01)
    before = reasoner.input_projection.down_proj.weight.detach().clone()
    for step in range(2):
        optimizer.zero_grad()
        hidden.grad = None
        updates = reasoner.project_inputs(hidden)
        expected = input_reference(reasoner, hidden)
        torch.testing.assert_close(updates, expected)
        states = updates + embedding.embeddings["text"].embed_tokens.weight[9:10] if latent_residual_enabled else updates
        values = head(states)
        loss, _ = value_reasoning_loss(
            q_values=ReasoningActionValues(values.action_values[:, None], values.control_values[:, None]),
            target_q_values=ReasoningActionValues(values.action_values.detach()[:, None], values.control_values.detach()[:, None]),
            lengths=torch.ones(3, dtype=torch.long), environment_actions=torch.tensor([0, 1, 2]),
            environment_targets=torch.tensor([1., -2., 3.]), weights=torch.ones(3),
            think_reward=-0., gamma_think=1., min_depth=1)
        loss.backward()
        assert head.action_head.weight.grad is not None
        assert head.action_head.weight.grad.abs().sum() > 0
        if step == 1:
            assert reasoner.input_projection.down_proj.weight.grad is not None
            assert reasoner.input_projection.down_proj.weight.grad.abs().sum() > 0
            assert hidden.grad is not None
            assert hidden.grad.abs().sum() > 0
        optimizer.step()
    assert not torch.equal(reasoner.input_projection.down_proj.weight, before)


@pytest.mark.parametrize('latent_residual_enabled', [False, True])
@pytest.mark.parametrize('cap', [1, 3, 5])
@torch.no_grad()
def test_rollout_stops_without_trailing_feedback_or_extra_decoder_call(monkeypatch, latent_residual_enabled, cap):
    parts = components(latent_residual_enabled=latent_residual_enabled, latent_feedback_scope="decision" if latent_residual_enabled else "none", adaptive_depth=True, cap=cap, real=True)
    session = parts[1].decode_session(2, max_batch_tokens=64, cache_capacity_tokens=1024)
    calls = []
    decode = session._decode
    def counted(*args, **kwargs):
        calls.append(None)
        return decode(*args, **kwargs)
    monkeypatch.setattr(session, '_decode', counted)
    try:
        for _ in range(2):
            before = len(calls)
            generate(parts, batch(((2, 9), (4, 9))), backend='continuous', cache=session)
            assert len(calls) - before == cap
            assert not session._deferred
    finally:
        session.close()


@pytest.mark.parametrize('residual,adaptive', VARIANTS)
@torch.no_grad()
def test_one_step_uses_one_packed_forward_and_never_enters_generation(monkeypatch, residual, adaptive):
    import importlib
    module = importlib.import_module('mouse_core.models.sequential_reasoner')
    parts = components(latent_residual_enabled=residual, latent_feedback_scope="decision" if residual else "none", adaptive_depth=adaptive, cap=1)
    tokens = batch(((2, 9, 3, 9), (4, 9)))
    tokens['head_token_ids'] = (tokens['token_ids'] == 9).nonzero().flatten()
    tokens['step_readout_ids'] = tokens['head_token_ids'].clone()
    def forbidden(*args, **kwargs):
        raise AssertionError('One-step reasoning must not enter the sequential generator')
    monkeypatch.setattr(module, 'generate', forbidden)
    calls = []
    hook = parts[1].register_forward_hook(lambda *args: calls.append(1))
    trace = generate(parts, tokens, backend='continuous')
    hook.remove()
    assert calls == [1]
    assert trace.tokens['token_ids'].tolist() == tokens['token_ids'].tolist()
    assert trace.initial_positions.tolist() == trace.readout_positions.tolist() == [1, 3, 5]
    torch.testing.assert_close(trace.states[:, 1:], reference_states(parts, tokens, trace))


@pytest.mark.parametrize('backend,device', [('uncached', 'cpu'),
    pytest.param('continuous', 'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')),
    pytest.param('uncached', 'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required'))])
def test_generated_trace_remains_trainable_through_frozen_backbone(backend, device):
    parts = components(latent_residual_enabled=True, latent_feedback_scope='sequence',
                       adaptive_depth=True, cap=3, real=device == 'cuda')
    if device == 'cuda':
        # Compiled FlexAttention requires head dimensions of at least 16.
        parts = (parts[0], Backbone(architecture='qwen3', hidden_dim=8, num_layers=1,
                 num_heads=2, head_dim=16, dtype=torch.float32), *parts[2:])
    parts = tuple(root.to(device) for root in parts)
    embedding, backbone, reasoner, head = parts
    backbone.requires_grad_(False)
    tokens = batch(((2, 9, 3, 9), (4, 9)))
    tokens['head_token_ids'] = (tokens['token_ids'] == 9).nonzero().flatten()
    tokens['step_readout_ids'] = tokens['head_token_ids'].clone()
    trace = generate(parts, tokens, lengths=torch.tensor([2, 3, 1], device=device), backend=backend)
    for tensor in (trace.states, trace.lengths, trace.initial_positions,
                   trace.update_positions, trace.readout_positions,
                   *(value for value in trace.tokens.values() if isinstance(value, torch.Tensor))):
        assert not tensor.is_inference()
        assert not tensor.requires_grad
    predictions = head(reasoner(trace, embedding=embedding, backbone=backbone))
    (predictions.action_values.square().mean() + predictions.control_values.square().mean()).backward()
    for root in (embedding, reasoner, head):
        gradients = [parameter.grad for parameter in root.parameters() if parameter.requires_grad]
        assert gradients and all(gradient is not None and torch.isfinite(gradient).all()
                                 for gradient in gradients)
        total = 0.
        for gradient in gradients:
            assert gradient is not None
            total += float(gradient.abs().sum())
        assert total > 0
    assert all(parameter.grad is None for parameter in backbone.parameters())


@pytest.mark.parametrize('initial_training', [False, True])
def test_evaluation_scope_restores_mixed_modes_after_callback_failure(initial_training):
    from mouse_core.models.sequential_reasoner import _evaluating
    module = nn.Sequential(nn.Dropout(.5), nn.Linear(3, 3)).train(initial_training)
    module[0].training = not initial_training
    before = [part.training for part in module.modules()]
    with pytest.raises(RuntimeError, match='callback failed'):
        with _evaluating(module, module[0]):
            assert not any(part.training for part in module.modules())
            module[1].train()
            raise RuntimeError('callback failed')
    assert [part.training for part in module.modules()] == before
    module.eval()
    with _evaluating(module):
        module.train()
    assert not any(part.training for part in module.modules())


@pytest.mark.parametrize('latent_feedback_scope', ['none', 'decision', 'sequence'])
def test_live_projection_batch_matches_independent_ragged_histories(latent_feedback_scope):
    parts = components(latent_residual_enabled=True, adaptive_depth=True,
                       latent_feedback_scope=latent_feedback_scope, cap=3)
    reasoner = parts[2]
    tokens = batch(((2, 9, 3, 9, 4), (5, 9)))
    tokens['head_token_ids'] = (tokens['token_ids'] == 9).nonzero().flatten()
    tokens['step_readout_ids'] = tokens['head_token_ids'].clone()
    sizes = []
    hook = reasoner.input_projection.register_forward_pre_hook(
        lambda module, inputs: sizes.append(len(inputs[0])))
    try:
        trace = generate(parts, tokens, lengths=torch.tensor([2, 3, 2]))
    finally:
        hook.remove()
    torch.testing.assert_close(trace.states[:, 1:], reference_states(parts, tokens, trace))
    if latent_feedback_scope == 'none':
        assert sizes == []
    else:
        assert max(sizes) > 1


@pytest.mark.parametrize('latent_feedback_scope', ['none', 'decision', 'sequence'])
@pytest.mark.parametrize('latent_residual_enabled', [False, True])
@torch.no_grad()
def test_one_token_decisions_are_independent_of_maximum_budget(latent_feedback_scope, latent_residual_enabled):
    parts = components(latent_residual_enabled=latent_residual_enabled, adaptive_depth=True,
                       latent_feedback_scope=latent_feedback_scope, cap=1, real=True)
    tokens = batch(((2, 9, 3, 9, 4), (5, 9, 6, 9)))
    tokens['head_token_ids'] = (tokens['token_ids'] == 9).nonzero().flatten()
    tokens['step_readout_ids'] = tokens['head_token_ids'].clone()
    lengths = torch.ones(4, dtype=torch.long)
    original = generate(parts, tokens, lengths=lengths, backend='continuous')
    parts[2].max_depth = 5
    expanded = generate(parts, tokens, lengths=lengths, backend='continuous')
    for key in ('token_ids', 'sequence_ids', 'head_token_ids', 'step_readout_ids'):
        torch.testing.assert_close(expanded.tokens[key], tokens[key])
    torch.testing.assert_close(expanded.states[:, 1], original.states[:, 1], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(parts[2](expanded, embedding=parts[0], backbone=parts[1])[:, 0],
                               original.states[:, 1], atol=3e-5, rtol=3e-5)
    assert expanded.initial_positions.tolist() == expanded.readout_positions.tolist()


@pytest.mark.parametrize('cap', [1, 5])
def test_stopping_at_first_token_never_uses_input_mlp(monkeypatch, cap):
    parts = components(latent_residual_enabled=False, adaptive_depth=True, latent_feedback_scope='decision', cap=cap)
    def forbidden(*args, **kwargs):
        pytest.fail('An environment action must not project another latent input')
    monkeypatch.setattr(parts[2], 'project_inputs', forbidden)
    trace = generate(parts, batch(), lengths=torch.ones(3, dtype=torch.long))
    parts[2](trace, embedding=parts[0], backbone=parts[1])


@pytest.mark.parametrize('latent_feedback_scope', ['none', 'decision', 'sequence'])
@torch.no_grad()
def test_cached_first_token_stop_adds_no_feedback_at_large_cap(latent_feedback_scope):
    parts = components(latent_residual_enabled=False, adaptive_depth=True,
                       latent_feedback_scope=latent_feedback_scope, cap=5, real=True)
    session = parts[1].decode_session(2, max_batch_tokens=64, cache_capacity_tokens=1024)
    try:
        for step in range(3):
            trace = generate(parts, batch(((2, 9), (4, 9))), lengths=torch.ones(2, dtype=torch.long),
                             backend='continuous', cache=session)
            assert trace.lengths.tolist() == [1, 1]
            assert session.lengths == (2 * (step + 1),) * 2
            assert not session._deferred
    finally:
        session.close()
