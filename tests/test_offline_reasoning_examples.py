"""Offline reasoning notebooks load saved events; evaluation lives in example 15."""
import json
import sys
from types import ModuleType
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from tests._reasoning_replay_fixture import recorded_stores
from tests._hub_example_fixture import capture_upload
from tests.test_autoregressive_reasoning import local_checkpoint

EXAMPLES = Path(__file__).parents[1] / 'examples'


@pytest.mark.parametrize('kind,filename,reasoning_loss_mode,residual', [
    ('sequential', '25_train_reasoning_dqn.ipynb', loss, residual)
    for loss in ('transition_bellman', 'final_action') for residual in (False, True)
] + [('autoregressive', '23_train_autoregressive_reasoning_dqn.ipynb', None, None)])
def test_offline_checkpoint_loads_and_evaluates_only_in_inference_notebook(tmp_path, monkeypatch, kind, filename, reasoning_loss_mode, residual):
    source, output = tmp_path / 'base', tmp_path / 'saved'
    uploads = capture_upload(monkeypatch, output)
    local_checkpoint(source, newline=kind == "sequential")
    training_module = ModuleType("__main__")
    monkeypatch.setitem(sys.modules, "__main__", training_module)
    namespace = vars(training_module)
    def forbidden_environment(*args, **kwargs):
        raise AssertionError('Offline training notebooks must never create an environment')
    # Real model construction, tokenization, offline loading and checkpoint saving
    # on CPU; CUDA-only gradient training has its own tests.
    with monkeypatch.context() as patch:
        patch.setattr(gym, 'make', forbidden_environment)
        for index, cell in enumerate(json.loads((EXAMPLES / filename).read_text())['cells']):
            if cell['cell_type'] != 'code':
                continue
            code = ''.join(cell['source'])
            if 'if not torch.cuda.is_available():' in code:
                start = code.index('if not torch.cuda.is_available():')
                end = code.index('torch.manual_seed(SEED)', start)
                code = code[:start] + 'device = torch.device("cpu")\n' + code[end:]
            exec(compile(code, filename, 'exec'), namespace)
            if index == 1:
                namespace.update(PRETRAINED=str(source), load_stores_from_hub=lambda **_: recorded_stores(),
                    SAMPLE_BUDGET=2, NUM_WORKERS=0, MAX_EPISODE_STEPS=2, MAX_STEPS_PER_EPISODE=2, REPEAT_COUNT=2, NUM_CYCLES=0, MAX_REASONING_DEPTH=4, MIN_REASONING_DEPTH=4 if reasoning_loss_mode == "final_action" else 3,
                    REASONING_LOSS_MODE=reasoning_loss_mode, LATENT_RESIDUAL_ENABLED=residual, LATENT_FEEDBACK_SCOPE="decision" if residual else "none",
                    GENERATION_START_TOKEN='word2', MAX_NEW_TOKENS=64, MAX_ACTIVE_REQUESTS=2)
    assert len(uploads) == 1
    assert 'pytorch_model.bin' in uploads[0]['files']
    import huggingface_hub
    downloads = []
    def snapshot_download(*, repo_id, repo_type):
        downloads.append(repo_id)
        assert repo_type == 'model'
        return str(output)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    inference_module = ModuleType("__main__")
    monkeypatch.setitem(sys.modules, "__main__", inference_module)
    inference = vars(inference_module)
    cells = json.loads((EXAMPLES / '15_inference.ipynb').read_text())['cells']
    start = next(i for i, cell in enumerate(cells)
                 if cell['cell_type'] == 'markdown'
                 and ''.join(cell['source']).startswith('## Evaluate an Example ')
                 and kind.capitalize() in ''.join(cell['source']))
    for cell in cells[start + 1:]:
        source_code = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown' and source_code.startswith('## '):
            break
        if cell['cell_type'] == 'code':
            exec(compile(source_code, '15_inference.ipynb', 'exec'), inference)
    loaded = inference[f'load_{kind}_checkpoint'](uploads[0]['repo_id'], device=torch.device('cpu'))
    assert downloads == [uploads[0]["repo_id"]]
    policy = loaded[0]
    for name, parameter in namespace['online'].named_parameters():
        torch.testing.assert_close(dict(policy.named_parameters())[name], parameter)
    if kind == "sequential":
        _, spec, settings = loaded
    else:
        _, spec, backend, settings = loaded
    if kind == 'sequential':
        assert settings['latent_residual_enabled'] is namespace['online'].reasoner.latent_residual_enabled
        assert settings['latent_feedback_scope'] == namespace['online'].reasoner.latent_feedback_scope
        assert settings['min_depth'] == namespace['online'].reasoner.min_depth
        assert settings['reasoning_loss_mode'] == reasoning_loss_mode
        assert policy.reasoning_loss_mode == reasoning_loss_mode
        assert policy.reasoner.adaptive_depth is (reasoning_loss_mode == 'transition_bellman')
    events = recorded_stores(episodes=1)[0].to_dataset()
    original_steps = (namespace['tokenizer'].encode(events) if kind == 'sequential'
                      else namespace['train_transform'](events))
    if kind == 'sequential':
        encoded = inference['encode_reasoning_events'](events=list(events)[:3], token_spec=spec)
        np.testing.assert_array_equal(encoded['token_ids'].cpu(), original_steps[0].token_ids)
    names = (('reasoning_policy', 'reasoning_tokenizer', 'reasoning_settings')
             if kind == 'sequential' else ('autoregressive_policy', 'autoregressive_tokenizer', 'autoregressive_backend', 'autoregressive_settings'))
    inference.update(zip(names, loaded, strict=True))
    if kind == 'autoregressive':
        events = [event for step in range(2)
                  for event in inference['format_autoregressive_observation'](
                      observation=step, action=None if step == 0 else 1, reward=0., step_index=step)]
        for actual, expected in zip(spec.encode(events), original_steps[:2], strict=True):
            np.testing.assert_array_equal(actual.token_ids, expected.token_ids)
            np.testing.assert_array_equal(actual.head_mask, expected.head_mask)
    received_events = []
    if kind == 'sequential':
        original_encode = inference['encode_reasoning_events']
        def record_events(*, events, token_spec):
            received_events.extend(events)
            return original_encode(events=events, token_spec=token_spec)
        inference['encode_reasoning_events'] = record_events
    readouts = []
    hook = policy.register_forward_pre_hook(
        lambda _module, args: readouts.append(int(args[0]['head_token_ids'].numel()))
    )
    try:
        returns = inference['run_reasoning_eval' if kind == 'sequential' else 'run_autoregressive_eval'](num_episodes=1, seed=1000000)
    finally:
        hook.remove()
    assert len(returns) == 1 and np.isfinite(returns).all()
    assert readouts and all(count == 1 for count in readouts)
    assert all(parameter.grad is None for parameter in policy.parameters())
    if kind == 'sequential':
        resets = [event['payload']['repeat_episode_index'] for event in received_events
                  if 'repeat_episode_index' in event['payload']]
        assert resets == [0, 1]
        assert sum('_episode_start' in event['payload'] for event in received_events) == 1
        assert any(event['payload'].get('inner_terminated') or event['payload'].get('inner_truncated')
                   for event in received_events)
