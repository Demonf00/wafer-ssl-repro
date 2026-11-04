import numpy as np
import torch
import pytest
from wafer_ssl.augment import augment_map,to_tensor
from wafer_ssl.constants import N_CLASSES
from wafer_ssl.data import make_controlled_unlabeled,labeled_budget
from wafer_ssl.models import Supervised,DualHead,SimCLR
from wafer_ssl.engine import nt_xent


def test_wafer_augmentation_preserves_categories():
    x=np.random.default_rng(1).integers(0,3,size=(32,32),dtype=np.uint8)
    y=augment_map(x,np.random.default_rng(2),True)
    assert set(np.unique(y))<=set([0,1,2])
    assert to_tensor(y).shape==(3,32,32)
    assert torch.all(to_tensor(y).sum(0)==1)


def test_hidden_unlabeled_from_train_only():
    labels=np.tile(np.arange(9),30)
    train=np.arange(250)
    L,U=labeled_budget(train,labels,0.2,seed=42)
    assert set(L).isdisjoint(set(U))
    ids,info=make_controlled_unlabeled(U,labels,L,'uniform',72,seed=42)
    assert set(ids).issubset(set(U))
    assert info['n_selected']==72
    assert len(info['realized_prior'])==9


@pytest.mark.parametrize('model', [Supervised('resnet10'),DualHead('resnet10'),SimCLR('resnet10')])
def test_model_output_shape(model):
    model.eval()
    with torch.inference_mode():
        out=model(torch.rand(2,3,32,32))
    assert out.shape[0]==2
    assert out.ndim==2


def test_contrastive():
    z=torch.randn(4,128,requires_grad=True)
    z2=torch.randn(4,128,requires_grad=True)
    loss=nt_xent(z,z2)
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad is not None
