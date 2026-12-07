"""Tests for the faithful UniEnt / UniEnt+ objective.

UniEnt (Gao et al., CVPR 2024) adds two pieces on top of the maxcos + per-batch
GMM filter (already covered by ``test_scoring`` / ``test_methods``):

  * a *marginal-entropy* anti-collapse term ``H(f-bar)`` -- the entropy of the
    batch-mean softmax, a single scalar (``softmax_mean_entropy``).
  * faithful hard/soft normalization of the two entropy terms: ``hard`` averages
    each entropy term over its OWN pseudo-subset (csID / csOOD), ``soft`` weights
    per-sample and averages over the FULL batch.

These tests pin those two pieces -- ``softmax_mean_entropy`` and the pure
aggregation helper -- on synthetic tensors (no backbone), plus the corrected
presets and the behavioural effect of the marginal term.
"""

import math

import torch

from methods.base import softmax_mean_entropy
from methods.factorized import (
    FactorizedAdapter,
    aggregate_loss,
    UNIENT,
    UNIENT_PLUS,
)
from models.backbone import load_backbone


# -------------------------------------------------------- softmax_mean_entropy
def test_softmax_mean_entropy_uniform_mean_is_log_c():
    # Rows that individually are one-hot on DIFFERENT classes average to a uniform
    # mean softmax, whose entropy is log(C). Use large logits so each row's
    # softmax is ~one-hot; with one row per class the mean is ~uniform.
    c = 5
    logits = torch.eye(c) * 30.0          # row k ~ one-hot on class k
    out = softmax_mean_entropy(logits)
    assert out.shape == ()                 # a single scalar over the batch
    assert torch.allclose(out, torch.tensor(math.log(c)), atol=1e-4)


def test_softmax_mean_entropy_peaked_mean_is_zero():
    # Every row peaks on the SAME class -> the mean softmax is peaked -> entropy ~0.
    logits = torch.zeros(8, 5)
    logits[:, 2] = 30.0
    out = softmax_mean_entropy(logits)
    assert float(out) < 1e-4


def test_softmax_mean_entropy_is_finite_on_extreme_logits():
    # log-stability: a degenerate class (mean prob ~0) must not produce -inf/nan.
    logits = torch.tensor([[40.0, -40.0, -40.0]])
    out = softmax_mean_entropy(logits)
    assert math.isfinite(float(out))


# ----------------------------------------------------------- aggregation helper
def test_aggregate_soft_is_full_batch_mean():
    # soft: mean over the FULL batch of (id_contrib + ood_contrib), no per-subset.
    id_contrib = torch.tensor([0.4, 0.0, 0.9, 0.0])
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])  # unused by soft, present for parity
    expected = (id_contrib + ood_contrib).mean()
    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft")
    assert torch.allclose(out, expected)


def test_aggregate_hard_is_per_subset_mean():
    # hard: each term averaged over its OWN subset:
    #   sum(id_contrib)/max(sum(pi_id),1) + sum(ood_contrib)/max(sum(pi_ood),1).
    # pi_ood is a hard {0,1} mask here (2 csID, 2 csOOD).
    id_contrib = torch.tensor([0.4, 0.0, 0.9, 0.0])   # nonzero only on csID rows
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])  # nonzero only on csOOD rows
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])
    n_id = 2.0
    n_ood = 2.0
    expected = id_contrib.sum() / n_id + ood_contrib.sum() / n_ood
    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard")
    assert torch.allclose(out, expected)


def test_aggregate_hard_differs_from_soft_on_imbalanced_subsets():
    # With imbalanced subset sizes the two normalizations must disagree, proving
    # `label` genuinely changes the aggregation (not just the weighting).
    id_contrib = torch.tensor([0.5, 0.5, 0.5, 0.0])   # 3 csID rows
    ood_contrib = torch.tensor([0.0, 0.0, 0.0, -0.8])  # 1 csOOD row
    pi_ood = torch.tensor([0.0, 0.0, 0.0, 1.0])
    soft = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft")
    hard = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard")
    assert not torch.allclose(soft, hard)


def test_aggregate_hard_empty_subset_does_not_divide_by_zero():
    # An all-ID batch (no csOOD) must clamp the OOD denominator to 1, not nan/inf.
    id_contrib = torch.tensor([0.4, 0.6])
    ood_contrib = torch.tensor([0.0, 0.0])
    pi_ood = torch.tensor([0.0, 0.0])
    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard")
    assert math.isfinite(float(out))


# ------------------------------------------------------------------- presets
def test_unient_preset_is_faithful_maxcos_hard():
    assert UNIENT["score"] == "maxcos"
    assert UNIENT["gmm_fit"] == "perbatch"
    assert UNIENT["ood_op"] == "entropy_max"
    assert UNIENT["label"] == "hard"
    assert UNIENT["lam"] == 0.2
    assert UNIENT["marginal_lambda"] == 0.2


def test_unient_plus_preset_is_faithful_maxcos_soft():
    assert UNIENT_PLUS["score"] == "maxcos"
    assert UNIENT_PLUS["gmm_fit"] == "perbatch"
    assert UNIENT_PLUS["ood_op"] == "entropy_max"
    assert UNIENT_PLUS["label"] == "soft"
    assert UNIENT_PLUS["lam"] == 0.2
    assert UNIENT_PLUS["marginal_lambda"] == 0.2


# ----------------------------------------------------------- marginal term wiring
def test_unient_plus_exposes_marginal_lambda():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT_PLUS)
    assert ad.marginal_lambda == 0.2


def test_loss_terms_has_finite_marginal_entropy():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT_PLUS)
    terms = ad.loss_terms(torch.randn(16, 3, 32, 32))
    # The marginal term is reported alongside the existing id/ood keys.
    assert "marginal_entropy" in terms
    assert math.isfinite(terms["marginal_entropy"])
    # Existing keys are preserved (other tests depend on them).
    assert "id_entropy" in terms and "ood_norm" in terms


def test_marginal_lambda_changes_the_step():
    # Behavioural: a positive marginal weight must move the BN params to a
    # different place than the same config with marginal_lambda=0.
    x = torch.randn(16, 3, 32, 32)

    cfg = dict(UNIENT_PLUS)
    cfg_off = dict(cfg)
    cfg_off["marginal_lambda"] = 0.0

    bb_on = load_backbone("cpu")
    torch.manual_seed(0)
    ad_on = FactorizedAdapter(bb_on, **cfg)
    ad_on.step(x.clone())
    after_on = [p.clone() for p in bb_on.bn_affine_params()]

    bb_off = load_backbone("cpu")
    torch.manual_seed(0)
    ad_off = FactorizedAdapter(bb_off, **cfg_off)
    ad_off.step(x.clone())
    after_off = [p.clone() for p in bb_off.bn_affine_params()]

    # At least one BN affine param must land in a different place.
    assert any(not torch.allclose(a, b) for a, b in zip(after_on, after_off))


def test_marginal_lambda_defaults_to_zero():
    # Tent/NOVA rely on the default leaving the loss unchanged.
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, score=None, gmm_fit="none", ood_op="none")
    assert ad.marginal_lambda == 0.0
