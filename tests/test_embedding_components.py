"""Shared context additions broadcast without changing sequence positions."""
import numpy as np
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
        embeddings=[dict(type='token', tokenizer='owners', source=['descriptors', 'owner'], format='charger_{value}'),
                    dict(type='numeric', encoder='clock', source=['descriptors', 'time'])])])


def event(owner=0):
    return dict(step_index=0, descriptors={'owner': owner, 'time': 25., 'custom': ['unchanged']}, payload={'message': 'hello world'})


def arguments(tokens):
    return {k: tokens[k] for k in tokens.keys() if k in {
        'token_ids', 'tokenizer_ids', 'tokenizer_names', 'numeric_values', 'numeric_mask',
        'numeric_field_ids', 'numeric_field_names', 'position_values', 'position_mask',
        'embedding_token_ids', 'embedding_tokenizer_ids', 'embedding_numeric_values', 'embedding_numeric_ids'}}


def test_broadcast_shared_lookup_gradients_and_numeric_encoder():
    tok = tokenizer()
    tokens, _ = tok.pack_rows(rows=[[event(), event(1)]])
    assert len(tokens['token_ids']) == 4
    assert tokens['head_mask'].tolist() == [False, True, False, True]
    assert tokens['embedding_token_ids'].tolist() == [[0,-1],[0,-1],[1,-1],[1,-1]]
    assert tokens['embedding_numeric_values'][:,1].tolist() == [-.5] * 4
    embedding = MultiEmbedding(embeddings={name: Embedding(vocab_size=len(backend), hidden_dim=8)
                                          for name, backend in tok.tokenizers.items()},
                               numeric_field_names=tok.numeric_field_names, num_frequencies=4)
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


def test_custom_descriptors_and_empty_descriptors_roundtrip():
    log=EventLog()
    log.append(descriptors={},payload={'x':1})
    log.append(descriptors={'instrument':{'serial':3},'location':['roof',2]},payload={'x':2})
    assert EventLog.from_dataset(log.to_store().to_dataset()).events==log.events


def test_missing_unknown_and_out_of_bounds_are_not_silently_ignored():
    tok=tokenizer()
    for patch in ({'owner': 99}, {'time':100.}, {'time':float('nan')}):
        item=event();item['descriptors'].update(patch)
        with pytest.raises(ValueError):tok(item)
    item=event();del item['descriptors']['owner']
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
        dict(type='token', tokenizer='owner', source=['descriptors', 'owner'],
             format='charger_{value}', optional=True),
    ])])
    present = tok(dict(descriptors={'owner': 0}, payload={'image': [1, 2, 3]}))
    absent = tok(dict(descriptors={}, payload={'image': [1, 2, 3]}))
    assert present['token_ids'].tolist() == [1, 2, 3]
    assert present['embedding_token_ids'].tolist() == [[0], [0], [0]]
    assert absent['embedding_token_ids'].tolist() == [[-1], [-1], [-1]]


def test_additions_can_reuse_primary_tokenizer_embedding():
    tok = Tokenizer(tokenizers={'word': {'type': 'vocabulary', 'tokens': ['a', 'b']}}, input_fields=[
        dict(type='token', tokenizer='word', input_field='value', format='{value}',
             embeddings=[dict(type='token', tokenizer='word', format='a')])])
    tokens, _ = tok.pack_rows(rows=[[dict(step_index=0, descriptors={}, payload={'value': 'a'})]])
    embedding = Embedding(vocab_size=2, hidden_dim=4)
    result = embedding(**arguments(tokens))
    torch.testing.assert_close(result, 2 * embedding.embed_tokens(torch.tensor([0])))
    result.sum().backward()
    torch.testing.assert_close(embedding.embed_tokens.weight.grad[0], torch.full((4,), 2.))


def test_environment_writer_preserves_dataset_descriptors_as_owned_snapshots():
    from mouse_core.data import record_environment_output
    context = {'time': 12.125, 'instrument': {'serial': 'A'}}
    log = EventLog()
    rows = record_environment_output(
        log, descriptors=context, episode_index=0, step_index=0,
        payload={'observation': 2, 'reward': 0., 'terminated': False, 'truncated': False})
    context['instrument']['serial'] = 'changed'
    assert [r['descriptors']['role'] for r in rows] == ['observation', 'reward', 'lifecycle']
    assert all(r['descriptors']['time'] == 12.125 for r in rows)
    assert all(r['descriptors']['instrument'] == {'serial': 'A'} for r in log.events)
