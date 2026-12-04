from tensordict import TensorDict

from tests._prediction_layout import fixture_head_steps
from tests._event_fixtures import measurement_events
"""Exercise the actual notebook encoders, separate heads, and training loops."""
import ast
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.generation import ContinuousBatchingConfig
from torch import nn

from mouse_core import MouseOptimizer
from mouse_core.data import (
    DataLoader,
    EventLog,
    Tokenizer,
    compose,
    environment_decisions,
    latest_environment_decision,
)
from tests._sampling_policies import environment_episode_ranges

from mouse_gym import RepeatTaskTracker
from mouse_core.models import (
    Backbone, Embedding, MultiEmbedding, DecodeCache, LatentReasoner, MLP, Model,
    DiscretizedActionHead, prepare_decode, select_discrete_action, action_readouts,
    load_model, save_model, sample_reasoning_splits,
)
from mouse_core.models import LoRAConfig, named_backbone_parameters
from mouse_core.objectives import (
    DqnObjective, SupervisedObjective, PpoObjective, GrpoObjective,
    CosineObjective, best_action, boundary_discount, nstep_gate,
    value_gap_gate, general_gate,
)
from tests._token_batch_helpers import batch_to_token_batch, token_tokenizer

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NOTEBOOKS = [path for path in sorted(EXAMPLES.glob("*.ipynb"))
             if "class Encoder(Model):" in path.read_text()
             # Its velocity head is exercised in test_diffusion_dqn.py.
             and path.name != "24_train_offline_diffusion_dqn.ipynb"]


def _tokens(*actions):
    return batch_to_token_batch(token_tokenizer("action"), [[{"action": action} for action in actions]]).set_non_tensor("tokenizer_names", ("text",))


def _example(path, **overrides):
    """Use the notebook's construction code with small local backend factories."""
    notebook = json.loads(path.read_text())
    namespace: dict[str, Any] = {**globals(), "device": torch.get_default_device()}
    # Preserve symbolic settings; no network, environment, or publication calls.
    for node in ast.parse("".join(notebook["cells"][1]["source"])).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value
    namespace.update(
        PRETRAINED="local-test", TOKENIZER_SOURCES={"text": "local-test"}, MAX_ACTIONS=3, HIDDEN_DIM=8, BACKBONE_LAYERS=1,
        BACKBONE_HEADS=2, NUM_FREQUENCIES=2, NUM_THOUGHTS=2,
        vocabulary={str(i): i for i in range(32)},
        text_tokenizer=list(range(32)),
        action_vectors=torch.tensor([[-2.], [0.], [2.]]),
    )
    namespace.update(overrides)
    namespace["tokenizer"] = SimpleNamespace(tokenizer_sources=namespace["TOKENIZER_SOURCES"], numeric_field_names=())
    construction = []

    def embedding_factory(**kwargs):
        construction.append(("embedding", kwargs))
        return Embedding(hidden_dim=8, vocab_size=32,
                         num_frequencies=kwargs.get("num_frequencies"),
                         position_num_frequencies=kwargs.get("position_num_frequencies"))

    def backbone_factory(**kwargs):
        construction.append(("backbone", kwargs))
        return Backbone(architecture="qwen3", hidden_dim=8, num_layers=1, num_heads=2, head_dim=16,
                        dtype=torch.float32, lora=kwargs["lora"])

    namespace.update(Embedding=embedding_factory, Backbone=backbone_factory)
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "class Encoder(Model):" in "".join(cell["source"]))
    body = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            body.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in {"tokenizer", "compute_token_ids", "compute_text"} for t in node.targets):
                continue
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    table_count = 1 if path.stem.startswith(("19_", "20_")) else len(namespace["TOKENIZER_SOURCES"])
    assert [name for name, _ in construction] == ["embedding"] * table_count + ["backbone"]
    assert all(not p.requires_grad for _, p in named_backbone_parameters(namespace["encoder"].backbone, adapters=False))
    adapters = list(named_backbone_parameters(namespace["encoder"].backbone, adapters=True))
    assert adapters and all(p.requires_grad for _, p in adapters)
    if "modules" not in namespace:  # cosine example saves separate tracker dicts
        namespace["modules"] = nn.ModuleDict({
            name: namespace[name] for name in ("encoder", "q_head", "transition")
        })
    return notebook, namespace


def _heads(ns):
    if "q_heads" in ns:
        return list(ns["q_heads"].values())
    return [ns[name] for name in ("q_head", "policy_head", "value_head") if name in ns]


@pytest.mark.flex_training
def test_example_encoder_builds_and_trains_each_named_tokenizer_table():
    from tests._token_batch_helpers import IntIdTokenizer
    _, ns = _example(EXAMPLES / '02_train_offline_dqn.ipynb',
                     TOKENIZER_SOURCES={'text': 'text-model', 'actions': 'action-model'})
    encoder = ns['encoder']
    assert set(encoder.embedding.embeddings) == {'text', 'actions'}
    tokenizer = Tokenizer(tokenizers={'text': IntIdTokenizer(), 'actions': IntIdTokenizer()}, input_fields=[
        dict(descriptors={'role': "sensor"}, type='text', tokenizer='actions', input_field='action', format='{action}'),
        dict(descriptors={'role': "sensor"}, type='text', tokenizer='text', input_field='observation', format='{observation}', head_output="all"),
    ])
    inputs, inputs_objective_data = tokenizer.pack_rows(rows=[measurement_events([{'action': 2, 'observation': 3}])])
    ns['q_head'](encoder(inputs)['z']).square().sum().backward()
    for table in encoder.embedding.embeddings.values():
        assert table.embed_tokens.weight.grad is not None
        assert table.embed_tokens.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
@pytest.mark.flex_training
def test_encoders_and_heads_have_separate_gradients_and_cached_readouts(path):
    _, ns = _example(path)
    encoder = ns["encoder"]
    encoder.eval()
    assert set(dict(encoder.named_children())) == (
        {"embedding", "backbone", "reasoner"} if "reasoning" in path.stem
        else {"embedding", "backbone"}
    )
    assert not {id(p) for p in encoder.embedding.parameters()} & {id(p) for p in encoder.backbone.parameters()}
    tokens = _tokens(0, 1)
    features = []
    hook = encoder.backbone.register_forward_hook(lambda module, args, output: features.append(output))
    try:
        out = encoder(tokens)
    finally:
        hook.remove()
    assert set(out) == {"z", "cache"}
    torch.testing.assert_close(out["z"], features[-1][tokens["head_mask"].nonzero(as_tuple=True)[0]])
    heads = _heads(ns)
    torch.stack([head(out["z"]).square().mean() for head in heads]).sum().backward()
    for module in (encoder.embedding, encoder.backbone, *heads):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    with torch.no_grad():
        first = encoder(_tokens(0), use_cache=True)
        try:
            last = encoder(_tokens(1), cache=first["cache"], use_cache=True)
            full_z = torch.cat([first["z"], last["z"]], dim=1).squeeze(0)
            torch.testing.assert_close(full_z, out["z"], atol=2e-5, rtol=2e-5)
            for head in heads:
                torch.testing.assert_close(head(full_z), head(out["z"]), atol=2e-5, rtol=2e-5)
        finally:
            first["cache"].close()
    if "delayed_encoder" in ns:
        target = ns["delayed_encoder"]
        assert not {id(p) for p in target.parameters()} & {id(p) for p in encoder.parameters()}
        assert all(not p.requires_grad for p in target.parameters())
        assert not target(_tokens(0, 1))["z"].requires_grad


@pytest.mark.parametrize("path", [p for p in NOTEBOOKS if "15_inference" not in p.stem], ids=lambda p: p.stem)
@pytest.mark.flex_training
def test_notebook_training_uses_all_online_modules_and_updates_targets(path):
    notebook, ns = _example(path)
    tokens = _tokens(0, 1, 2)
    # Bellman backups use complete episodes and fail on unfinished groups.
    data = {
        "action": torch.tensor([0, 1, 2]), "reward": torch.tensor([0., 0.5, 1.]),
        "terminated": torch.tensor([False, False, True]),
        "truncated": torch.zeros(3, dtype=torch.bool),
        "episode_reset": torch.tensor([True, False, False]),
        "action_requested": torch.tensor([False, True, True]),
        "inner_terminated": torch.tensor([0, 0, 1]),
        "inner_truncated": torch.zeros(3, dtype=torch.int64),
        "episode_ended": torch.tensor([False, False, True]),
        "old_log_prob": torch.full((3,), -1.1), "advantage": torch.tensor([0., 1., -1.]),
        "q_star": torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        "environment_step": torch.ones(3, dtype=torch.bool),
    }
    sequence_ids = torch.zeros(3, dtype=torch.int64)

    class Loader:
        def __init__(self, **kwargs):
            pass
        def next_batch(self):
            return tokens, TensorDict(dict(data, step_ids=torch.arange(len(sequence_ids), device=sequence_ids.device), sequence_ids=sequence_ids), batch_size=[])
        def refresh(self):
            pass
        def close(self):
            pass
        def __len__(self):
            return 1
        def set_sample_objective_fields(self, name, values):
            data[name] = values[0]

    ns.update(loader=Loader(), DataLoader=Loader, EpochDataLoader=Loader,
              stores=[[1]], store=[1], MAX_STEPS_PER_EPISODE=30,
              train_transform=lambda row: row, tokenizer=SimpleNamespace(encode=lambda events: events), ACTION_COMPONENTS=2,
              branch_advantages=[data['advantage']])
    _notebook_functions(notebook, {"sample_ranges", "sample_eligible"}, ns)
    cell = next("".join(c["source"]) for c in notebook["cells"]
                if "def run_train(" in "".join(c["source"]))
    exec(compile(cell, str(path), "exec"), ns)
    optimizer = ns["optimizer"]
    optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = [id(p) for p in ns["modules"].parameters() if p.requires_grad]
    assert len(optimized) == len(set(optimized))
    assert set(optimized) == set(expected)
    before = {name: [p.detach().clone() for p in module.parameters()]
              for name, module in ns["modules"].items()}
    delayed_before = ([p.detach().clone() for p in ns["delayed_encoder"].parameters()]
                      if "delayed_encoder" in ns else None)
    kwargs = {"epochs": 1} if "grpo" in path.stem else {"num_steps": 1}
    if path.stem.startswith(("19", "20")):
        kwargs["cycle"] = 0
    if path.stem.startswith("09_"):
        supervised_objective = ns["objective"]

        def check_active_observations(**kwargs):
            # Generic repeat flags are integer columns. They must form a boolean
            # mask, including the reset observation and excluding the terminal.
            assert kwargs['predictions'].shape[0] == 2
            torch.testing.assert_close(kwargs['targets'], data['q_star'][:2])
            return supervised_objective(**kwargs)

        ns["objective"] = check_active_observations
    kwargs["training_step"] = 11
    if "grpo" in path.stem:
        kwargs.update(stores=ns["stores"], branch_advantages=ns["branch_advantages"])
    result = ns["run_train"](**kwargs)
    assert result[2] == 12
    assert isinstance(result[0], torch.Tensor)
    assert torch.isfinite(result[0]) and not result[0].requires_grad
    for name, module in ns["modules"].items():
        assert any(not torch.equal(old, new) for old, new in zip(before[name], module.parameters()))
    if delayed_before is not None:
        target = ns["delayed_encoder"]
        assert all(p.grad is None for p in target.parameters())
        assert any(not torch.equal(old, new) for old, new in zip(delayed_before, target.parameters()))
        # Only the value head has a delayed copy; actions use the online head.
        assert "backup_action_head" not in ns and "backup_action_heads" not in ns
        assert "POLYAK_TAU_ACTION" not in ns
        if "q_heads" in ns:
            pairs = [(ns["q_heads"][key], ns["backup_value_heads"][key])
                       for key in ns["head_keys"]]
            initial = before["q_heads"]
        else:
            pairs = [(ns["q_head"], ns["backup_value_head"])]
            initial = before["q_head"]
        offset = 0
        for source, value in pairs:
            for online, v in zip(source.parameters(), value.parameters()):
                old = initial[offset]
                torch.testing.assert_close(v, old.lerp(online.detach(), ns["POLYAK_TAU_VALUE"]))
                assert not v.requires_grad
                offset += 1


def test_training_checkpoint_loads_in_inference_example(tmp_path):
    _, train = _example(EXAMPLES / "02_train_offline_dqn.ipynb")
    _, inference = _example(EXAMPLES / "15_inference.ipynb")
    train["modules"].eval()
    inference["modules"].eval()
    tokens = _tokens(0, 1)
    with torch.no_grad():
        expected = train["q_head"](train["encoder"](tokens)["z"])
    save_model(model=train["modules"], path=tmp_path)
    loaded = load_model(model=inference["modules"], repo_id_or_path=tmp_path)
    assert loaded is inference["modules"]
    with torch.no_grad():
        actual = inference["q_head"](inference["encoder"](tokens)["z"])
    torch.testing.assert_close(actual, expected)


def test_embedding_requires_prepared_inputs_on_the_model_device():
    _, namespace = _example(NOTEBOOKS[0])
    model = namespace["encoder"]
    tokens = _tokens(0)
    tensors = tokens.to("cpu")
    kwargs: dict[str, Any] = {name: tensors[name] for name in ("numeric_mask", "numeric_values", "tokenizer_ids")}
    kwargs["tokenizer_names"] = tokens['tokenizer_names']
    with pytest.raises(TypeError, match="expects tensor"):
        model.embedding.embeddings["text"](tokens, numeric_values=tensors["numeric_values"], numeric_mask=tensors["numeric_mask"])
    model.to("meta")
    with pytest.raises(ValueError, match="same device"):
        model.embedding(tensors["token_ids"], **kwargs)


def test_embedding_and_backbone_are_independently_constructed():
    embedding = Embedding(hidden_dim=8, vocab_size=32, num_frequencies=2, numeric_field_names=("sensor.value",))
    backbone = Backbone(architecture="qwen3", hidden_dim=8, num_layers=1,
                        num_heads=2,
                        dtype=torch.float32)
    assert not hasattr(backbone, "embedding")
    assert getattr(backbone.model, "embed_tokens") is None
    assert len(embedding.features.numeric) == 1
    assert not {id(p) for p in embedding.parameters()} & {id(p) for p in backbone.parameters()}


@torch.no_grad()
def test_backbone_requires_explicit_packed_metadata():
    backbone = Backbone(architecture='qwen3', hidden_dim=8, num_layers=1, num_heads=2, dtype=torch.float32)
    embed = torch.randn(5, 8)
    with pytest.raises(ValueError, match="require sequence_ids"):
        backbone(embed)
    with pytest.raises(ValueError, match="sequence_ids"):
        backbone(embed, sequence_ids=torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="attention kwargs"):
        backbone(embed, sequence_ids=torch.zeros(5, dtype=torch.long), attention_mask=torch.ones(5, 5))
    features = backbone(embed, sequence_ids=torch.zeros(5, dtype=torch.long))
    assert isinstance(features, torch.Tensor) and features.shape == embed.shape


def _notebook_functions(notebook, names, namespace):
    """Load selected real example helpers without executing setup or publishing."""
    definitions: list[ast.stmt] = [node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                   for node in ast.parse(''.join(cell['source'])).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<notebook>', 'exec'), namespace)


@torch.no_grad()
def test_ppo_collection_restarts_replay_and_preserves_behavior_prefixes():
    from types import SimpleNamespace
    from functools import partial
    from mouse_core.data import Datastore, EnvironmentProtocol, environment_decisions
    protocol = EnvironmentProtocol(episode_start="_episode_start", terminated="_terminated", truncated="_truncated")
    environment_decisions = partial(environment_decisions, protocol=protocol)
    from mouse_core.objectives import sample_discrete_action

    notebook, ns = _example(EXAMPLES / '07_train_online_ppo.ipynb', MAX_CONTEXT=6,
                            REPEAT_COUNT=2, MAX_STEPS_PER_EPISODE=2)
    created = []

    class Env:
        def __init__(self, seed):
            self.seed = seed
            self.closed = False
            self.names = ['test']
            self.envs = [self]
            self.output_index = -1
            self.action_space = SimpleNamespace(sample=lambda: (0,))

        def step(self, action):
            self.output_index += 1
            step = self.output_index
            reset = step in (0, 3)
            return ({'observation': (self.seed + step) % 16,
                     'episode_terminated': step in (2, 4), 'episode_truncated': False},
                    0.0 if reset else float(action + 1), False, step == 4, {})

        def close(self):
            self.closed = True

    def make_env(*, seed_offset):
        env = Env(seed_offset)
        created.append(env)
        return env

    from tests._token_batch_helpers import IntIdTokenizer
    tokenizer = Tokenizer(tokenizers={"text": IntIdTokenizer()}, input_fields=[
            dict(type='text', descriptors={'role': 'observation'}, input_field='observation', format='{observation}'),
            dict(type='token', descriptors={'role': 'observation'}, input_field='observation', format='1', head_output="all")],
        objective_fields=[
            {'input_field': 'action', 'missing_value': None},
            {'input_field': 'reward', 'missing_value': 0.},
            {'input_field': '_terminated', 'output_field': 'terminated', 'missing_value': False},
            {'input_field': '_truncated', 'output_field': 'truncated', 'missing_value': False},
            {'input_field': '_old_log_prob', 'output_field': 'old_log_prob', 'missing_value': 0.},
        ])
    ns.update(env=None, logs=[], trackers=[], contexts=[[]], stores=[Datastore(name='test')],
              make_rollout_env=make_env, tokenizer=tokenizer,
              sample_discrete_action=sample_discrete_action, json=json)
    _notebook_functions(notebook, {'frozenlake_fields', 'behavior_fields', 'run_rollout'}, ns)
    for initial_step in (0, 5):
        assert ns['run_rollout'](stores=ns['stores'], contexts=ns['contexts'], env_steps=initial_step, num_episodes=1, max_cache=6) == initial_step + 5
        store = ns['stores'][0]
        rows = list(environment_decisions(store.to_dataset()))
        assert len(rows) == 5
        assert rows[-1].get('_terminated', False) or rows[-1].get('_truncated', False)
        assert ['action' not in row for row in rows] == [True, False, False, True, False]
        assert rows[0]['observation'] == initial_step
        # No optimizer update occurred: replaying the collection prefix must reproduce
        # every stored action probability, including after an environment-only reset.
        ns['modules'].eval()
        with torch.no_grad():
            tokens, tokens_objective_data = tokenizer.pack_rows(rows=[ns['contexts'][0]])
            logits = ns['policy_head'](ns['encoder'](tokens)['z'])
            for step, row in enumerate(rows[1:], 1):
                if 'action' in row:
                    actual = logits[step - 1].log_softmax(-1)[row['action']]
                    assert float(actual) == pytest.approx(row['_old_log_prob'], abs=1e-5)
        # Preprocessing supplies an ignored agent probability on reset outputs. The complete task trains under fault mode.
        loader = DataLoader(stores=[store], events_budget=len(store),
                            sample_ranges=partial(environment_episode_ranges, protocol=protocol), num_workers=0,
                            transform=tokenizer.encode)
        try:
            inputs, objective_data = loader.next_batch()
            sequence_ids = objective_data["sequence_ids"]
            out = ns['encoder'](inputs)
            definition = next(node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                              for node in ast.parse(''.join(cell['source'])).body
                              if isinstance(node, ast.Assign) and any(
                                  isinstance(target, ast.Name) and target.id == 'objective'
                                  for target in node.targets))
            exec(compile(ast.Module(body=[definition], type_ignores=[]), '<notebook>', 'exec'), ns)
            objective = ns['objective']

            losses, _ = objective(objective_data=objective_data, sequence_ids=sequence_ids, step_ids=objective_data["step_ids"],
                                  predictions=ns['policy_head'](out['z']),
                                  value_predictions=ns['value_head'](out['z']))
            assert torch.isfinite(losses['ppo'])
            assert objective_data['old_log_prob'][0].item() == 0.0
            assert objective_data['old_log_prob'][3].item() == 0.0
            with pytest.raises(ValueError, match='cross-group backup'):
                objective(objective_data={name: values[:2] for name, values in objective_data.items()},
                          sequence_ids=sequence_ids[:2], step_ids=fixture_head_steps({name: values[:2] for name, values in objective_data.items()}),  predictions=ns['policy_head'](out['z'][:2]),
                          value_predictions=ns['value_head'](out['z'][:2]))
        finally:
            loader.close()
    assert all(env.closed for env in created)
    with pytest.raises(ValueError, match='fit a complete outer task'):
        ns['run_rollout'](stores=ns['stores'], contexts=ns['contexts'], env_steps=10, num_episodes=1, max_cache=5)


def test_grpo_behavior_probability_uses_the_complete_training_prefix():
    from mouse_core.objectives import sample_discrete_action
    notebook, ns = _example(EXAMPLES / '08_train_online_grpo.ipynb')
    tokenizer = token_tokenizer('observation')
    seen = []

    def encoder(tokens, **kwargs):
        seen.append(int(torch.bincount(tokens["sequence_ids"][tokens["head_mask"]], minlength=tokens["num_sequences"]).max()) if tokens["num_sequences"] else 0)
        # Make the logits depend on the first observation, so dropping an old
        # prefix would silently change the action distribution.
        first = float(tokens['token_ids'][0])
        return {'z': torch.tensor([[first, 0., -first]]).expand(tokens["head_mask"].nonzero(as_tuple=True)[0].shape[0], -1)}

    ns.update(tokenizer=tokenizer, encoder=encoder, policy_head=lambda z: z,
              sample_discrete_action=sample_discrete_action)
    _notebook_functions(notebook, {'_truncate', 'act_once'}, ns)
    context = measurement_events([{'observation': 3}] + [{'observation': 1}] * 299)
    action, log_prob = ns['act_once'](context=context)
    assert seen == [300]
    expected = torch.tensor([3., 0., -3.]).log_softmax(-1)[int(action)]
    assert log_prob == pytest.approx(float(expected))


def test_cartpole_encoder_uses_configured_fourier_features_for_observations():
    notebook, ns = _example(EXAMPLES / '18_train_offline_cartpole_dqn.ipynb',
                            NUM_FREQUENCIES=3)
    encoder = ns['encoder'].eval()
    assert encoder.embedding.features.num_frequencies == 3
    assert encoder.embedding.features.num_frequencies is not None

    # Keep the actual notebook's numeric observation fields and scaling bounds.
    definition = next(node.value for cell in notebook['cells'] if cell['cell_type'] == 'code'
                      for node in ast.parse(''.join(cell['source'])).body
                      if isinstance(node, ast.Assign) and any(
                          isinstance(target, ast.Name) and target.id == 'tokenizer'
                          for target in node.targets))
    assert isinstance(definition, ast.Call)
    fields = next(keyword.value for keyword in definition.keywords
                  if keyword.arg == 'input_fields')
    assert isinstance(fields, ast.List)
    input_fields = []
    for field in fields.elts:
        assert isinstance(field, ast.Dict)
        kind = next(value for key, value in zip(field.keys, field.values)
                    if isinstance(key, ast.Constant) and key.value == 'type')
        if isinstance(kind, ast.Constant) and any(isinstance(key, ast.Constant) and key.value == 'numeric_field' for key in field.keys):
            input_fields.append({**ast.literal_eval(field), 'descriptors': {'role': "sensor"}})
    assert [(field["input_field"], field["embeddings"][0]["format"]) for field in input_fields] == [("cart_position", "x"), ("pole_angle", "t")]
    input_fields.append({'descriptors': {'role': "sensor"}, 'type': 'token', 'format': '\n', 'head_output': "all"})

    class FieldTokenizer:
        def __call__(self, text, **kwargs):
            return {'input_ids': torch.tensor([['xt\n'.index(text)]])}

    tokenizer = Tokenizer(tokenizers={"text": FieldTokenizer()}, input_fields=input_fields,
                          objective_fields=[])
    encoder.embedding = MultiEmbedding(embeddings={"text": Embedding(hidden_dim=8, vocab_size=32)},
        numeric_field_names=tokenizer.numeric_field_names, num_frequencies=3)
    first, first_objective_data = tokenizer.pack_rows(rows=[measurement_events(payloads) for payloads in [[{'cart_position': 0., 'pole_angle': 0.}]]])
    second, second_objective_data = tokenizer.pack_rows(rows=[measurement_events(payloads) for payloads in [[{'cart_position': 0.5, 'pole_angle': 0.1}]]])
    np.testing.assert_array_equal(first['token_ids'], second['token_ids'])
    with torch.no_grad():
        first_readout = encoder(first)['z']
        second_readout = encoder(second)['z']
    assert not torch.allclose(first_readout, second_readout)
    cached = encoder(first, use_cache=True)
    try:
        torch.testing.assert_close(cached['z'][0], first_readout)
    finally:
        cached['cache'].close()


@pytest.mark.flex_training(default_device=False)
def test_pendulum_notebook_logs_only_position_and_keeps_independent_episodes(monkeypatch, tmp_path):
    from tests._hub_example_fixture import capture_upload
    capture_upload(monkeypatch, tmp_path / "checkpoint")
    gym = pytest.importorskip('gymnasium')
    pytest.importorskip('mouse_gym')
    make = gym.make
    physical_observations = []

    def record_pendulum(*args, **kwargs):
        assert args == ('Pendulum-v1',)
        assert 'max_episode_steps' not in kwargs
        env = make(*args, **kwargs)
        reset, step = env.reset, env.step

        def record_reset(**reset_kwargs):
            output = reset(**reset_kwargs)
            physical_observations.append(output[0].copy())
            return output

        def record_step(action):
            output = step(action)
            physical_observations.append(output[0].copy())
            return output

        monkeypatch.setattr(env, 'reset', record_reset)
        monkeypatch.setattr(env, 'step', record_step)
        return env

    monkeypatch.setattr(gym, 'make', record_pendulum)
    path = EXAMPLES / '19_train_online_pendulum_dqn.ipynb'
    notebook = json.loads(path.read_text())
    namespace: dict[str, Any] = {}
    threads = torch.get_num_threads()
    try:
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if index == 1:
                source = source.replace('NUM_CYCLES = 2', 'NUM_CYCLES = 1')
                source = source.replace('TRAIN_STEPS = 2', 'TRAIN_STEPS = 1')
            exec(compile(source, f'{path}:cell {index}', 'exec'), namespace)
        assert namespace['env'].observation_space.shape == (2,)
        assert 'velocity' not in namespace['vocabulary']
        log = namespace['event_log']
        outputs = [json.loads(event['payload']) for event in namespace['store'][:]
                   if event['descriptors']['role'] == 'observation']
        episode_steps = gym.spec('Pendulum-v1').max_episode_steps
        assert episode_steps is not None
        assert len(outputs) == len(physical_observations) == 2 * (episode_steps + 1)
        for payload, physical in zip(outputs, physical_observations):
            assert physical.shape == (3,)
            assert 'observation' not in payload
            np.testing.assert_array_equal([payload['cos_theta'], payload['sin_theta']], physical[:2])
            assert not any(key.startswith('repeat_episode') for key in payload)
        starts = [event for event in log.events
                  if event['descriptors']['role'] == 'lifecycle' and event['payload'].get('episode_start', False)]
        assert [payload['episode_index'] for payload in starts] == [0, 1]
        assert all('step_index' in event and 'episode_index' not in event['payload'] for event in log)
        decisions = list(environment_decisions(log.to_dataset()))
        for row, encoded in zip(decisions, namespace['tokenizer'].encode(log), strict=True):
            assert encoded.numeric_mask.sum() == (2 + int('torque' in row) + int('reward' in row))
        assert list(environment_decisions(namespace['store'].to_dataset())) == decisions
    finally:
        if 'env' in namespace:
            namespace['env'].close()
        torch.set_num_threads(threads)


@torch.no_grad()
def test_inference_notebook_uses_hf_cache_with_existing_q_head():
    _, ns = _example(
        EXAMPLES / "15_inference.ipynb",
        DECODE_MAX_BATCH_TOKENS=1,
        DECODE_CACHE_CAPACITY_TOKENS=ContinuousBatchingConfig().page_size,
    )
    ns["modules"].eval()
    encoder, q_head = ns["encoder"], ns["q_head"]
    tokens = _tokens(0, 1)
    expected = q_head(encoder(tokens)["z"])
    cached = encoder(tokens, use_cache=True)
    cache = cached["cache"]
    try:
        from mouse_core.models.backbone import ContinuousDecodeSession
        assert isinstance(cache.sessions[0], ContinuousDecodeSession)
        torch.testing.assert_close(q_head(cached["z"])[0], expected)
        cache.reset_rows()
        repeated = encoder(tokens, use_cache=True, cache=cache)
        torch.testing.assert_close(q_head(repeated["z"])[0], expected)
    finally:
        cache.close()


@torch.no_grad()
def test_inference_notebook_keeps_outer_prefix_and_resets_rows(monkeypatch):
    import gymnasium as gym
    from tests._token_batch_helpers import IntIdTokenizer
    from mouse_core.models.backbone import ContinuousDecodeSession
    notebook, ns = _example(
        EXAMPLES / "15_inference.ipynb", NUM_ENVS=1,
        DECODE_MAX_BATCH_TOKENS=2, DECODE_CACHE_CAPACITY_TOKENS=ContinuousBatchingConfig().page_size,
    )
    ns["modules"].eval()

    class Env:
        names = ["test"]
        action_space = SimpleNamespace(spaces=[gym.spaces.Discrete(3)])

        def __init__(self):
            self.envs = [self]
            self.index = -1

        def step(self, actions):
            self.index += 1
            t = self.index % 6
            # Two inner episodes per outer episode, then the next outer reset.
            return [({"observation": t + 2, "episode_terminated": t in (2, 5),
                      "episode_truncated": False}, 0.0, t == 5, False, {})]

        def render(self):
            return None

    tokenizer = Tokenizer(
        tokenizers={"text": IntIdTokenizer()},
        input_fields=[
            dict(type="text", descriptors={'role': "lifecycle"}, input_field="_episode_start", format="15"),
            dict(type="text", descriptors={'role': "observation"}, input_field="observation", format='{observation}'),
            dict(type="token", descriptors={'role': 'request'}, input_field="action_requested", format="1", head_output="all"),
        ],
    )
    env = Env()
    ns.update(eval_env=env, logs=[EventLog(name="test")], trackers=[RepeatTaskTracker()],
              eval_contexts=[[]], tokenizer=tokenizer, gym=gym)
    _notebook_functions(notebook, {"run_eval"}, ns)
    original_forward = ContinuousDecodeSession.forward
    snapshots = []
    histories = [[]]
    original_reset = ContinuousDecodeSession.reset_rows

    def reset(session, rows=None):
        for row in range(session.B) if rows is None else rows:
            histories[row] = []
        return original_reset(session, rows)

    def forward(session, *, embeds, lengths, output_hidden_states=False):
        result = original_forward(session, embeds=embeds, lengths=lengths,
                                  output_hidden_states=output_hidden_states)
        assert isinstance(result, torch.Tensor)
        for row, count in enumerate(lengths):
            if count:
                histories[row].append(embeds[row, -count:])
                full = torch.cat(histories[row])
                expected = ns["encoder"].backbone(full, sequence_ids=torch.zeros(len(full), dtype=torch.long))
                torch.testing.assert_close(result[row, -count:], expected[-count:])
        snapshots.append(session.lengths)
        return result

    monkeypatch.setattr(ContinuousDecodeSession, "reset_rows", reset)
    monkeypatch.setattr(ContinuousDecodeSession, "forward", forward)
    ns["run_eval"](num_steps=9, temperature=0.0)
    # The inner reset retains the prefix/history; only the next outer episode shrinks KV.
    sizes = [item[0] for item in snapshots]
    assert sum(b < a for a, b in zip(sizes, sizes[1:])) == 1
    assert len(ns["eval_contexts"][0]) == 3
    assert len(ns["trackers"][0].tasks) == 1
