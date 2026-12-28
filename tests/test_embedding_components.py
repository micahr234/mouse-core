"""Shared context additions broadcast without changing sequence positions."""
from typing import Any
import numpy as np
from mouse_core.data.modality import EmbeddingComponentSpec
import pytest
import torch
from mouse_core.data import Tokenizer, EventLog, save_tokenizer, load_tokenizer, TokenCache
from mouse_core.models import Embedding, MultiEmbedding


def tokenizer():
    from tokenizers import Tokenizer as Backend
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    text = Backend(WordLevel({'[UNK]': 0, 'hello': 1, 'world': 2}, unk_token='[UNK]'))
    text.pre_tokenizer = Whitespace()
    return Tokenizer(tokenizers={
        'text': PreTrainedTokenizerFast(tokenizer_object=text, unk_token='[UNK]'),
        'owners': {'type': 'vocabulary', 'tokens': ['charger_0', 'charger_1']},
    }, numeric_encoders={'clock': {'min': 0., 'max': 100.}}, input_fields=[dict(
        type='text', tokenizer='text', input_field='message', format='{message}', head_output='last',
        embeddings=[dict(type='token', tokenizer='owners', source=['tags', 'owner'], format='charger_{value}'),
                    dict(type='numeric', encoder='clock', source=['tags', 'time'])])])


def event(owner=0) -> dict[str, Any]:
    return dict(step_index=0, tags={'owner': owner, 'time': 25., 'custom': ['unchanged']}, payload={'message': 'hello world'})


def arguments(tokens):
    return {k: tokens[k] for k in tokens.keys() if k in {
        'token_ids', 'tokenizer_ids', 'tokenizer_names', 'numeric_values', 'numeric_mask',
        'numeric_field_ids', 'numeric_field_names', 'position_values', 'position_mask',
        'embedding_token_ids', 'embedding_tokenizer_ids', 'embedding_numeric_values', 'embedding_numeric_ids', 'embedding_scales'}}


def test_broadcast_shared_lookup_gradients_and_numeric_encoder():
    tok = tokenizer()
    tokens, _ = tok.pack_rows(rows=[[event(), event(1)]])
    assert len(tokens['token_ids']) == 4
    assert tokens['head_token_ids'].tolist() == [1, 3]
    assert tokens['embedding_token_ids'].tolist() == [[0,-1],[0,-1],[1,-1],[1,-1]]
    assert tokens['embedding_numeric_values'][:,1].tolist() == [-.5] * 4
    embedding = MultiEmbedding(embeddings={name: Embedding(vocab_size=len(backend), hidden_dim=8)
                                          for name, backend in tok.tokenizers.items()},
                               numeric_field_names=tok.numeric_field_names, numeric_encoding="fourier")
    result = embedding(**arguments(tokens))
    expected = (embedding.embeddings['text'].embed_tokens(tokens['token_ids'])
                + embedding.embeddings['owners'].embed_tokens(torch.tensor([0,0,1,1]))
                + embedding.features.numeric[0](torch.tensor([-.5]*4,dtype=torch.float64)))
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    torch.testing.assert_close(embedding.embeddings['owners'].embed_tokens.weight.grad, torch.full((2,8),2.))
    assert embedding.features.numeric[0].proj.weight.grad is not None


def test_saved_spec_and_streaming_preserve_components(tmp_path):
    tok=tokenizer()
    save_tokenizer(tokenizer=tok,path=tmp_path)
    other=load_tokenizer(repo_id_or_path=str(tmp_path),tokenizers=tok.tokenizers)
    for name,value in tok(event()).items():
        np.testing.assert_array_equal(value,other(event())[name])
    log=EventLog();log.append(**event())
    a=tok.encode(log)[0];b=tok.encode(log.to_dataset())[0]
    np.testing.assert_array_equal(a.embedding_token_ids,b.embedding_token_ids)
    np.testing.assert_array_equal(a.embedding_numeric_values,b.embedding_numeric_values)


def test_custom_tags_and_empty_tags_roundtrip():
    log=EventLog()
    log.append(tags={},payload={'x':1})
    log.append(tags={'instrument':{'serial':3},'location':['roof',2]},payload={'x':2})
    assert EventLog.from_dataset(log.to_store().to_dataset()).events==log.events


def test_missing_unknown_and_out_of_bounds_are_not_silently_ignored():
    tok=tokenizer()
    for patch in ({'owner': 99}, {'time':100.}, {'time':float('nan')}):
        item=event();item['tags'].update(patch)
        with pytest.raises(ValueError):tok(item)
    item=event();del item['tags']['owner']
    with pytest.raises(ValueError,match='Missing embedding source'):tok(item)


def test_token_cache_preserves_broadcast_arrays(tmp_path):
    tok = tokenizer()
    steps = tok.encode([event()])
    with TokenCache(content_version='components', max_memory_bytes=0, directory=tmp_path) as cache:
        cache.put('one', steps)
        restored = cache.get('one')
        np.testing.assert_array_equal(restored[0].embedding_token_ids, steps[0].embedding_token_ids)
        np.testing.assert_array_equal(restored[0].embedding_numeric_values, steps[0].embedding_numeric_values)


def test_empty_rows_keep_component_width_when_batches_are_concatenated():
    from mouse_core.data.token_batch import concatenate_token_batches
    tok = tokenizer()
    empty = tok.pack_rows(rows=[[]])
    populated = tok.pack_rows(rows=[[event()]])
    tokens, _ = concatenate_token_batches([empty, populated])
    assert tokens['embedding_token_ids'].shape == (2, 2)
    assert tokens['sequence_ids'].tolist() == [1, 1]
    assert tokens['num_sequences'] == 2


def test_image_tokens_and_optional_missing_context_broadcast():
    class ImageTokenizer:
        def __call__(self, value):
            return list(value)

    tok = Tokenizer(tokenizers={
        'image': ImageTokenizer(),
        'owner': {'type': 'vocabulary', 'tokens': ['charger_0']},
    }, input_fields=[dict(type='image', tokenizer='image', input_field='image', embeddings=[
        dict(type='token', tokenizer='owner', source=['tags', 'owner'],
             format='charger_{value}', optional=True),
    ])])
    present = tok(dict(tags={'owner': 0}, payload={'image': [1, 2, 3]}))
    absent = tok(dict(tags={}, payload={'image': [1, 2, 3]}))
    assert present['token_ids'].tolist() == [1, 2, 3]
    assert present['embedding_token_ids'].tolist() == [[0], [0], [0]]
    assert absent['embedding_token_ids'].tolist() == [[-1], [-1], [-1]]


def test_additions_can_reuse_primary_tokenizer_embedding():
    tok = Tokenizer(tokenizers={'word': {'type': 'vocabulary', 'tokens': ['a', 'b']}}, input_fields=[
        dict(type='token', tokenizer='word', input_field='value', format='{value}',
             embeddings=[dict(type='token', tokenizer='word', format='a')])])
    tokens, _ = tok.pack_rows(rows=[[dict(step_index=0, tags={}, payload={'value': 'a'})]])
    embedding = Embedding(vocab_size=2, hidden_dim=4)
    result = embedding(**arguments(tokens))
    torch.testing.assert_close(result, 2 * embedding.embed_tokens(torch.tensor([0])))
    result.sum().backward()
    assert embedding.embed_tokens.weight.grad is not None
    torch.testing.assert_close(embedding.embed_tokens.weight.grad[0], torch.full((4,), 2.))


def test_environment_writer_preserves_dataset_tags_as_owned_snapshots():
    from mouse_core.data import record_environment_output
    context = {'time': 12.125, 'instrument': {'serial': 'A'}}
    log = EventLog()
    rows = record_environment_output(
        log, tags=context, episode_index=0, step_index=0,
        payload={'observation': 2, 'reward': 0., 'terminated': False, 'truncated': False})
    context['instrument']['serial'] = 'changed'
    assert [r['tags']['role'] for r in rows] == ['observation', 'reward', 'lifecycle']
    assert all(r['tags']['time'] == 12.125 for r in rows)
    assert all(r['tags']['instrument'] == {'serial': 'A'} for r in log.events)


@pytest.mark.parametrize("numeric_scale", [0., 2.])
def test_component_scales_apply_to_outputs_and_gradients(numeric_scale, tmp_path):
    tok = tokenizer()
    assert isinstance(tok.input_fields[0].embeddings[0], EmbeddingComponentSpec)
    assert isinstance(tok.input_fields[0].embeddings[1], EmbeddingComponentSpec)
    tok.input_fields[0].embeddings[0].scale = .25
    tok.input_fields[0].embeddings[1].scale = numeric_scale
    tokens, _ = tok.pack_rows(rows=[[event()]])
    assert tokens['embedding_scales'].tolist() == [[.25, numeric_scale]] * 2
    embedding = MultiEmbedding(embeddings={name: Embedding(vocab_size=len(backend), hidden_dim=8)
                                          for name, backend in tok.tokenizers.items()},
                               numeric_field_names=tok.numeric_field_names, numeric_encoding="fourier")
    expected = (embedding.embeddings['text'].embed_tokens(tokens['token_ids'])
                + .25 * embedding.embeddings['owners'].embed_tokens(torch.tensor([0, 0]))
                + numeric_scale * embedding.features.numeric[0](torch.tensor([-.5, -.5], dtype=torch.float64)))
    actual = embedding(**arguments(tokens))
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert embedding.embeddings['owners'].embed_tokens.weight.grad is not None
    torch.testing.assert_close(embedding.embeddings['owners'].embed_tokens.weight.grad[0], torch.full((8,), .5))
    if numeric_scale == 0:
        assert embedding.features.numeric[0].proj.weight.grad is not None
        assert embedding.features.numeric[0].proj.weight.grad.count_nonzero() == 0
    save_tokenizer(tokenizer=tok, path=tmp_path)
    restored = load_tokenizer(repo_id_or_path=str(tmp_path), tokenizers=tok.tokenizers)
    np.testing.assert_array_equal(restored(event())['embedding_scales'], tok(event())['embedding_scales'])
    with TokenCache(content_version='scaled-components', max_memory_bytes=0, directory=tmp_path) as cache:
        cache.put('one', tok.encode([event()]))
        np.testing.assert_array_equal(cache.get('one')[0].embedding_scales, tok(event())['embedding_scales'])


def test_field_type_is_explicit_and_broadcast_to_all_content_tokens():
    backend = tokenizer().tokenizers['text']
    tok = Tokenizer(tokenizers={'text': backend, 'types': {'type': 'vocabulary', 'tokens': ['message']}}, input_fields=[
        dict(type='text', tokenizer='text', input_field='typed', format='{typed}', embeddings=[
            dict(type='token', tokenizer='types', format='message', scale=.5)]),
        dict(type='text', tokenizer='text', input_field='plain', format='{plain}')])
    encoded = tok(dict(tags={}, payload={'typed': 'hello world', 'plain': 'hello world'}))
    assert encoded['token_ids'].tolist() == [1, 2, 1, 2]
    assert encoded['embedding_token_ids'].tolist() == [[0], [0], [-1], [-1]]
    assert encoded['embedding_scales'].tolist() == [[.5], [.5], [0.], [0.]]


def test_single_table_addition_scale_and_no_forward_normalization():
    tok = Tokenizer(tokenizers={'word': {'type': 'vocabulary', 'tokens': ['a']}}, input_fields=[
        dict(type='token', tokenizer='word', input_field='value', format='{value}', embeddings=[
            dict(type='token', tokenizer='word', format='a', scale=.25)])])
    tokens, _ = tok.pack_rows(rows=[[dict(step_index=0, tags={}, payload={'value':'a'})]])
    embedding = Embedding(vocab_size=1, hidden_dim=8, init_rms=.02)
    torch.testing.assert_close(embedding(**arguments(tokens)), 1.25 * embedding.embed_tokens(tokens['token_ids']))
    for scales in (torch.tensor([[float('nan')]]), torch.tensor([[-1.]]), torch.ones(1, 2)):
        bad = arguments(tokens) | {'embedding_scales': scales}
        with pytest.raises(ValueError, match='Embedding scales'):
            embedding(**bad)


@pytest.mark.parametrize('scale', [-1., float('nan'), float('inf'), True, '1.0'])
def test_component_scale_validation(scale):
    with pytest.raises(ValueError, match='scale'):
        Tokenizer(tokenizers={'word': {'type': 'vocabulary', 'tokens': ['a']}}, input_fields=[
            dict(type='token', tokenizer='word', format='a', embeddings=[
                dict(type='token', tokenizer='word', format='a', scale=scale)])])


@pytest.mark.parametrize('number,count', [('18', 2), ('19', 4)])
@pytest.mark.parametrize('multi', [False, True])
def test_numeric_notebook_identity_migration_preserves_values_and_gradients(number, count, multi):
    import ast
    import json
    from pathlib import Path
    from copy import deepcopy
    notebook = next((Path(__file__).resolve().parents[1] / 'examples').glob(number + '_*.ipynb'))
    fields = []
    for cell in json.loads(notebook.read_text())['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if not isinstance(node, ast.Dict):
                continue
            try:
                value = ast.literal_eval(node)
            except (TypeError, ValueError):
                continue
            if value.get('type') == 'numeric':
                fields.append(value)
    assert len(fields) == count
    previous = []
    labels = []
    for field in fields:
        old = deepcopy(field)
        identity, = old.pop('embeddings')
        assert identity['scale'] == 1.0
        labels.append(identity['format'])
        old.update(type='token', tokenizer=identity['tokenizer'], format=identity['format'])
        previous.append(old)
    backends = {'text': {'type': 'vocabulary', 'tokens': labels}}
    new_tok = Tokenizer(tokenizers=backends, input_fields=fields)
    old_tok = Tokenizer(tokenizers=backends, input_fields=previous)
    rows = []
    for i, field in enumerate(fields):
        low, high = field['fourier_min'], field['fourier_max']
        rows.append(dict(step_index=i, tags=field['tags'],
                         payload={field['input_field']: low + .37 * (high-low)}))
    new_tokens, _ = new_tok.pack_rows(rows=[rows])
    old_tokens, _ = old_tok.pack_rows(rows=[rows])
    assert (new_tokens['token_ids'] == -1).all()
    assert len(new_tokens['token_ids']) == len(old_tokens['token_ids']) == count
    assert new_tok.numeric_field_names == old_tok.numeric_field_names
    torch.manual_seed(42)
    kwargs: dict[str, Any] = dict(numeric_field_names=new_tok.numeric_field_names, numeric_encoding="fourier")
    if multi:
        model = MultiEmbedding(embeddings={'text': Embedding(vocab_size=len(labels), hidden_dim=16)}, **kwargs)
    else:
        model = Embedding(vocab_size=len(labels), hidden_dim=16, **kwargs)
    old_model = deepcopy(model)
    actual = model(**arguments(new_tokens))
    expected = old_model(**arguments(old_tokens))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for new, old in zip(model.parameters(), old_model.parameters()):
        torch.testing.assert_close(new.grad, old.grad, rtol=0, atol=0)


@pytest.mark.parametrize('multi', [False, True])
def test_numeric_input_without_identity_has_no_categorical_embedding(multi):
    tok = Tokenizer(tokenizers={'text': {'type':'vocabulary', 'tokens':['unused']}}, input_fields=[
        dict(type='numeric', input_field='value', numeric_field='value', fourier_min=-1., fourier_max=1.)])
    tokens, _ = tok.pack_rows(rows=[[dict(step_index=0, tags={}, payload={'value':0.})]])
    kwargs: dict[str, Any] = dict(numeric_field_names=tok.numeric_field_names, numeric_encoding="fourier")
    if multi:
        model = MultiEmbedding(embeddings={'text': Embedding(vocab_size=1, hidden_dim=8)}, **kwargs)
        table = model.embeddings['text'].embed_tokens
    else:
        model = Embedding(vocab_size=1, hidden_dim=8, **kwargs)
        table = model.embed_tokens
    expected = model.features.numeric[0](tokens['numeric_values'])
    torch.testing.assert_close(model(**arguments(tokens)), expected)
    with torch.no_grad():
        table.weight.fill_(999.)
    torch.testing.assert_close(model(**arguments(tokens)), expected)
    invalid = arguments(tokens) | {'numeric_mask': torch.tensor([False])}
    with pytest.raises(ValueError, match='requires a numeric input'):
        model(**invalid)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("encoding", ["linear", "fourier"])
@pytest.mark.parametrize("vocabulary", [4, 512])
def test_packed_routing_matches_literal_values_and_gradients(device, encoding, vocabulary):
    from mouse_core.data import make_token_batch

    # Text and tags reuse local IDs. Field zero also appears as an addition.
    model = MultiEmbedding(
        embeddings={name: Embedding(vocab_size=size, hidden_dim=8)
                    for name, size in (("tags", 3), ("text", vocabulary), ("unused", 2))},
        numeric_field_names=("distance", "time"), numeric_encoding=encoding,
        position_encoding="linear",
    ).to(device)
    tokens = make_token_batch(
        token_ids=[1, -1, 2, 1], tokenizer_ids=[1, 0, 0, 1], tokenizer_names=model.tokenizer_names,
        numeric_values=[0., .25, -.5, 0.], numeric_mask=[False, True, True, False],
        numeric_field_ids=[-1, 0, 1, -1], numeric_field_names=model.features.numeric_field_names,
        position_values=[0., 0., 0., .75], position_mask=[False, False, False, True],
        embedding_token_ids=[[1, -1], [-1, 2], [-1, -1], [1, -1]],
        embedding_tokenizer_ids=[[0, -1], [-1, 1], [-1, -1], [0, -1]],
        embedding_numeric_ids=[[-1, 1], [1, -1], [0, 1], [-1, 1]],
        embedding_numeric_values=[[0., .5], [.125, 0.], [.25, .5], [0., .5]],
        embedding_scales=[[.25, 1.], [2., 1.], [.5, 0.], [1., 1.]],
        sequence_ids=[0, 0, 1, 1], head_token_ids=[1, 3], num_sequences=2,
    )
    tags = model.embeddings["tags"].embed_tokens.weight
    text = model.embeddings["text"].embed_tokens.weight
    distance, time = model.features.numeric
    assert model.features.position is not None

    def scalar(value: float) -> torch.Tensor:
        return torch.tensor([value], dtype=torch.float64, device=device)

    expected = torch.stack([
        text[1] + .25 * tags[1] + time(scalar(.5))[0],
        text[2] + distance(scalar(.25))[0] + 2 * time(scalar(.125))[0],
        tags[2] + time(scalar(-.5))[0] + .5 * distance(scalar(.25))[0],
        text[1] + tags[1] + time(scalar(.5))[0] + model.features.position(scalar(.75))[0],
    ])
    actual = model.embed_packed(tokens)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    params = tuple(model.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params, upstream, allow_unused=True),
                               torch.autograd.grad(expected, params, upstream, allow_unused=True))
    assert tokens["token_ids"].device.type == "cpu"
    tokens["embedding_token_ids"][0, 0] = len(tags)
    with pytest.raises(ValueError, match="outside its tokenizer"):
        model.embed_packed(tokens)
