"""Tests for the corrected norm levers (sq_l2_norm) and two-axis OOD ops.

The point of the sq_l2 lever is GEOMETRIC, so the tests assert the geometry:

  * ``feature_sq_l2``'s per-sample gradient is exactly radial (parallel to the
    feature), whereas ``feature_l1``'s is not -- L1 soft-thresholds and rotates.
  * The two-axis ops decompose exactly into ``lam * norm + mu * (-H)``.
  * The new ops wire through the adapter: BN-affine-only steps, valid loss terms.
"""

import torch

from models.backbone import load_backbone
from methods.base import feature_l1, feature_sq_l2, softmax_entropy
from methods.factorized import FactorizedAdapter, NOVA


def _per_sample_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)


# ----------------------------------------------------------- penalty geometry
def test_sq_l2_pull_is_radial_l1_is_not():
    torch.manual_seed(0)
    g = torch.rand(8, 32).clamp(min=1e-3)  # nonneg, like post-ReLU pooled feats

    g2 = g.clone().requires_grad_(True)
    feature_sq_l2(g2).sum().backward()
    # d||g||_2^2/dg = 2g exactly: the pull is parallel to the feature.
    assert torch.allclose(g2.grad, 2 * g, atol=1e-6)
    assert torch.all(_per_sample_cos(g2.grad, g) > 1.0 - 1e-6)

    g1 = g.clone().requires_grad_(True)
    feature_l1(g1).sum().backward()
    # d||g||_1/dg = sign(g) = all-ones on the active support: NOT parallel to g.
    assert torch.allclose(g1.grad, torch.ones_like(g), atol=1e-6)
    assert torch.all(_per_sample_cos(g1.grad, g) < 1.0 - 1e-3)


def test_sq_l2_value():
    g = torch.randn(4, 16)
    assert torch.allclose(feature_sq_l2(g), (g ** 2).sum(-1))


# ------------------------------------------------------- two-axis decomposition
def test_two_axis_ood_ops_decompose():
    torch.manual_seed(1)
    bb = load_backbone("cpu")
    features, logits = torch.rand(6, 128), torch.randn(6, 10)

    ad = FactorizedAdapter(bb, **{**NOVA, "ood_op": "l1_entmax"}, lam=0.5, mu=0.25)
    expected = 0.5 * feature_l1(features) + 0.25 * (-softmax_entropy(logits))
    assert torch.allclose(ad._ood_term(logits, features), expected, atol=1e-6)

    ad.ood_op = "sq_l2_entmax"
    expected = 0.5 * feature_sq_l2(features) + 0.25 * (-softmax_entropy(logits))
    assert torch.allclose(ad._ood_term(logits, features), expected, atol=1e-6)

    # mu=0 degenerates the two-axis op to its pure norm penalty.
    ad.mu = 0.0
    assert torch.allclose(ad._ood_term(logits, features), 0.5 * feature_sq_l2(features))


# ----------------------------------------------------------- adapter wiring
def test_sq_l2_adapter_steps_bn_only():
    bb = load_backbone("cpu")
    before = [p.clone() for p in bb.model.parameters()]
    ad = FactorizedAdapter(bb, **{**NOVA, "ood_op": "sq_l2_norm"}, lr=1e-3, lam=1.0)
    terms = ad.loss_terms(torch.randn(16, 3, 32, 32))
    assert terms["ood_norm"] >= 0  # squared norm contribution is nonnegative
    ad.step(torch.randn(16, 3, 32, 32))
    changed = [not torch.equal(a, b) for a, b in zip(before, bb.model.parameters())]
    bn = set(id(p) for p in bb.bn_affine_params())
    assert all((id(p) in bn) for p, c in zip(bb.model.parameters(), changed) if c)
    assert any(changed)


def test_combo_adapter_steps():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **{**NOVA, "ood_op": "l1_entmax"}, lr=1e-3, lam=0.03, mu=0.2)
    ad.step(torch.randn(16, 3, 32, 32))
    assert ad.t == 1


def test_unknown_ood_op_still_rejected():
    bb = load_backbone("cpu")
    try:
        FactorizedAdapter(bb, **{**NOVA, "ood_op": "l3_norm"})
    except ValueError:
        return
    raise AssertionError("invalid ood_op must raise")
