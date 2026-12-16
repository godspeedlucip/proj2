import pytest
import torch
from torch import tensor

from repro.evidence import paper
from repro.li_vq import nearest, vq_terms


def test_codebooks_and_gradients():
    z = tensor([[1.]], requires_grad=True)
    b = tensor([[0.], [4.]], requires_grad=True)
    idx, q = nearest(z, b)
    assert idx.item() == 0 and nearest(z, b.flip(0))[0].item() == 1
    rec, cb, com = vq_terms(z, z, z, q)
    assert rec.item() == 0 and cb.item() == com.item() == 1
    cb.backward()
    assert z.grad is None and b.grad[0].item() == -2 and b.grad[1].item() == 0
    b.grad = None
    com.backward()
    assert b.grad is None and z.grad.item() == 2
    unspecified = paper("li")["unspecified_or_ambiguous"]
    assert unspecified["projection_codebook_size"] is None
    assert unspecified["commitment_weight"] is None


def test_explicit_books_and_squared_norms_over_multiple_vectors():
    z = tensor([[0., 0.], [5., 2.]])
    projection_book = tensor([[3., 0.], [2., 2.]])
    field_book = tensor([[0., 0.], [2., 2.], [5., 2.]])
    idx, q = nearest(z, projection_book)
    assert idx.tolist() == [1, 0]
    torch.testing.assert_close(q, tensor([[2., 2.], [3., 0.]]))
    assert nearest(z, field_book)[0].tolist() == [0, 2]
    rec, cb, com = vq_terms(tensor([1., 3.]), tensor([2., 1.]), z, q)
    assert rec.item() == 5 and cb.item() == com.item() == 16


def test_incompatible_vectors_are_not_broadcast():
    with pytest.raises(ValueError):
        nearest(tensor([[1., 2.]]), tensor([[1.]]))
    with pytest.raises(ValueError):
        vq_terms(tensor([1.]), tensor([1., 2.]), tensor([[1.]]), tensor([[1.]]))
