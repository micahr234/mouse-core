"""Width-derived banks and affine scalar features preserve scale and gradients."""
from typing import Any, cast
import pytest
import torch
from mouse_core.models import Embedding, MultiEmbedding
from mouse_core.models.embedding.fourier import FourierFeatures
from mouse_core.models.embedding.linear import LinearFeatures

@pytest.mark.parametrize('width', [1, 7, 8, 1024, 2048])
def test_fourier_width_sets_bank_and_stays_finite(width):
    feature = FourierFeatures(hidden_dim=width)
    assert feature.num_bands == (width + 1) // 2
    assert feature.bands[-1].item() == pytest.approx(torch.pi)
    values = torch.tensor([-1., -.125, 0., .125, 1.], requires_grad=True)
    result = feature(values)
    assert result.shape == (5, width)
    assert torch.isfinite(result).all()
    assert not torch.allclose(result[0], result[-1])
    result.square().sum().backward()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()

@pytest.mark.parametrize('encoder', ['linear', 'fourier'])
@pytest.mark.parametrize('rms', [.02, 1.])
def test_numeric_and_context_scales_match_tables_at_initialization(encoder, rms):
    torch.manual_seed(4)
    embedding = MultiEmbedding(embeddings={'a':Embedding(vocab_size=32,hidden_dim=512,init_rms=rms)},
        numeric_field_names=('energy',),numeric_encoding=encoder,position_encoding=encoder)
    values = torch.linspace(-1,1,1001)
    for feature in [embedding.features.numeric[0], embedding.features.position]:
        result=feature(values)
        assert result.square().mean().sqrt().item() == pytest.approx(rms,rel=.12)
        result.sum().backward()
        assert torch.isfinite(feature.proj.weight.grad).all()

def test_linear_is_affine_extrapolates_and_keeps_zero_visible():
    feature=LinearFeatures(hidden_dim=128)
    values=torch.tensor([-2.,-1.,0.,1.,2.],requires_grad=True)
    result=feature(values)
    torch.testing.assert_close(result[1:]-result[:-1], (result[3]-result[2]).expand(4,-1))
    assert result[2].square().sum()>0
    result[-1].sum().backward()
    assert values.grad is not None
    assert values.grad[-1] != 0
    assert feature.proj.weight.grad is not None

@pytest.mark.parametrize('constructor', [FourierFeatures,LinearFeatures])
@pytest.mark.parametrize('width', [0,-1,True,1.5])
def test_invalid_width(constructor,width):
    with pytest.raises(ValueError,match='hidden_dim'):constructor(hidden_dim=width)

@pytest.mark.parametrize('setting', ['num_frequencies','position_num_frequencies'])
def test_removed_counts_are_rejected(setting):
    with pytest.raises(TypeError,match=setting):cast(Any, Embedding)(vocab_size=4,hidden_dim=8,**{setting:4})

@pytest.mark.parametrize('mode', ['invalid',None,3])
def test_invalid_numeric_mode(mode):
    with pytest.raises(ValueError,match='numeric_encoding'):
        Embedding(vocab_size=4,hidden_dim=8,numeric_field_names=('x',),numeric_encoding=mode)


@pytest.mark.parametrize("mode", ["linear", "fourier"])
def test_each_named_numeric_encoder_has_its_own_learned_projection(mode):
    embedding=Embedding(vocab_size=8,hidden_dim=32,numeric_field_names=("energy", "time"),
                        numeric_encoding=mode,position_encoding=mode)
    energy,time=embedding.features.numeric
    assert energy.proj.weight.data_ptr() != time.proj.weight.data_ptr()
    assert embedding.features.position is not None
    assert time.proj.weight.data_ptr() != embedding.features.position.proj.weight.data_ptr()
    before=time.proj.weight.detach().clone()
    energy(torch.tensor([-.5, .5])).sum().backward()
    assert energy.proj.weight.grad is not None
    assert time.proj.weight.grad is None
    with torch.no_grad():energy.proj.weight.add_(energy.proj.weight.grad,alpha=-.01)
    torch.testing.assert_close(time.proj.weight,before,rtol=0,atol=0)
