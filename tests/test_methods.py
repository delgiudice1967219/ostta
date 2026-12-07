"""Behavioural tests for the factorized TTA adapter.

The adapter ties together the backbone, the scoring primitives and a frozen
theta_0 scorer into a single BN-affine gradient step. These tests assert
*behaviour*, not exact numbers:

  * Tent (``gmm_fit='none'``) updates ONLY the BN affine params on ``.step``.
  * NOVA exposes a two-term loss with a non-negative OOD norm component.
  * The frozen scorer's parameters never move across a NOVA ``.step``.
  * NOVA's ``.step`` also touches only the BN affine params.
  * The linear LR warm-up scales the effective LR to ``base_lr/K`` at ``t=1``.
"""

import copy
import math

import torch

from models.backbone import load_backbone
from methods.factorized import FactorizedAdapter, TENT, NOVA, UNIENT, UNIENT_PLUS


# -------------------------------------------------------------------- Tent step
def test_tent_updates_only_bn_affine():
    bb = load_backbone("cpu")
    before = [p.clone() for p in bb.model.parameters()]
    ad = FactorizedAdapter(bb, **TENT, lr=1e-3)
    ad.step(torch.randn(8, 3, 32, 32))
    changed = [not torch.equal(a, b) for a, b in zip(before, bb.model.parameters())]
    bn = set(id(p) for p in bb.bn_affine_params())
    # Every parameter that moved must be a BN affine parameter.
    assert all((id(p) in bn) for p, c in zip(bb.model.parameters(), changed) if c)
    # And at least one BN affine param actually moved (the step did something).
    assert any(changed)


# ---------------------------------------------------------------- NOVA loss form
def test_nova_loss_has_norm_term():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **NOVA, lr=1e-3, lam=1.0)
    terms = ad.loss_terms(torch.randn(16, 3, 32, 32))
    assert "id_entropy" in terms and "ood_norm" in terms
    assert terms["ood_norm"] >= 0


# ------------------------------------------------------------ frozen scorer stays put
def test_nova_scorer_is_frozen():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **NOVA, lr=1e-3, lam=1.0)
    # The adapter must hold a separate frozen scorer for the maxcos GMM.
    assert ad.scorer is not None
    scorer_before = [p.clone() for p in ad.scorer.model.parameters()]
    ad.step(torch.randn(16, 3, 32, 32))
    for a, b in zip(scorer_before, ad.scorer.model.parameters()):
        assert torch.equal(a, b)  # scorer is never updated
    # No scorer parameter should ever require grad.
    assert all(not p.requires_grad for p in ad.scorer.model.parameters())


# ------------------------------------------------------------ NOVA step is BN-only too
def test_nova_step_updates_only_bn_affine():
    bb = load_backbone("cpu")
    before = [p.clone() for p in bb.model.parameters()]
    ad = FactorizedAdapter(bb, **NOVA, lr=1e-3, lam=1.0)
    ad.step(torch.randn(16, 3, 32, 32))
    changed = [not torch.equal(a, b) for a, b in zip(before, bb.model.parameters())]
    bn = set(id(p) for p in bb.bn_affine_params())
    assert all((id(p) in bn) for p, c in zip(bb.model.parameters(), changed) if c)


# ---------------------------------------------------------------------- warm-up LR
def test_warmup_scales_lr_linearly():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **TENT, lr=1e-3, warmup_K=10)
    ad.step(torch.randn(8, 3, 32, 32))  # first step -> t = 1
    # Linear ramp: effective lr at t=1 is base_lr * (1/K).
    eff = ad.optimizer.param_groups[0]["lr"]
    assert abs(eff - 1e-3 * (1.0 / 10)) < 1e-12


# ----------------------------------------------------- energy/entropy score orientation
def test_energy_entropy_scores_oriented_id_high():
    # The OOD GMM labels its HIGHER-mean component as ID, so every score fed to it
    # must be oriented higher = more ID. energy (= -logsumexp) and predictive
    # entropy are both natively LOWER for confident/ID samples, so the adapter must
    # negate them: a confident (sharp-logit) sample must score HIGHER than a flat
    # (uniform-logit) one for both score axes.
    bb = load_backbone("cpu")
    sharp = torch.tensor([[10.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])  # confident -> ID-like
    flat = torch.zeros(1, 10)                                   # uniform   -> OOD-like
    feats = torch.zeros(1, 128)
    for score in ("energy", "entropy"):
        ad = FactorizedAdapter(
            bb, score=score, gmm_fit="perbatch", ood_op="entropy_max", label="soft"
        )
        # Inject the logits as the scorer's output so the score is exact and fast.
        ad.scorer._forward = lambda x, _f=feats: (_f, x)
        s_sharp = ad._frozen_score(sharp)
        s_flat = ad._frozen_score(flat)
        assert float(s_sharp) > float(s_flat), f"{score} not oriented higher=ID"


# ----------------------------------------------------------------- UniEnt presets
def test_unient_preset_wiring():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT)
    # UniEnt: maxcos-scored per-batch GMM, hard ID/OOD labels, entropy-max OOD op.
    assert ad.score == "maxcos"
    assert ad.posterior is not None and ad.posterior.mode == "perbatch"
    assert ad.ood_op == "entropy_max"
    assert ad.label == "hard"


def test_unient_forward_finite_loss_terms():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT)
    terms = ad.loss_terms(torch.randn(16, 3, 32, 32))
    # The loss-term API: id_entropy + the OOD-term slot (ood_norm) + marginal.
    assert "id_entropy" in terms and "ood_norm" in terms
    assert math.isfinite(terms["id_entropy"])
    assert math.isfinite(terms["ood_norm"])


def test_unient_plus_preset_is_soft():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT_PLUS)
    # UniEnt+ matches UniEnt on every axis except the labelling, which is soft.
    assert ad.score == "maxcos"
    assert ad.posterior is not None and ad.posterior.mode == "perbatch"
    assert ad.ood_op == "entropy_max"
    assert ad.label == "soft"
