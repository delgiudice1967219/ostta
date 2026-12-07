"""Tests for the continual-runner / ablation building blocks (Task 3B.1).

Three small, independent additions:

* ``OODPosterior.reset()`` + ``FactorizedAdapter.reset_detector()`` -- clear the
  pooled GMM history at each corruption boundary (the frozen score is only
  stationary *within* a corruption, so the runner re-pools per corruption).
* ``FactorizedAdapter(..., scorer_frozen=False)`` -- score from the *adapting*
  backbone instead of the frozen theta_0 copy (the frozen-vs-adapting ablation).
  Default ``True`` preserves NOVA / UniEnt behaviour exactly.
* ``fpr_at_tpr95`` + ``oscr`` in ``eval.metrics`` -- the open-set metrics the
  paper table reports alongside AUROC / accuracy.

Orientation conventions pinned by the assertions below:

* ``fpr_at_tpr95(scores, is_ood)``: HIGHER score = more OOD; csOOD is the
  positive class. Lower FPR is better.
* ``oscr(score_id, score_ood, pred, y_id)``: HIGHER score = more ID-like
  ("above threshold" = the admitted-as-ID region). Perfectly separated +
  perfectly classified csID -> OSCR ~ 1.0.
"""

import numpy as np
import torch

from scoring.gmm import OODPosterior
from models.backbone import load_backbone
from methods.factorized import FactorizedAdapter, NOVA
from eval.metrics import fpr_at_tpr95, oscr


# ---------------------------------------------------- reset (per-corruption pool)
def test_reset_detector_clears_pool():
    p = OODPosterior(mode="pooled")
    p.update(np.concatenate([np.random.default_rng(0).normal(0.6, 0.03, 200),
                             np.random.default_rng(1).normal(0.4, 0.03, 200)]))
    assert p.gmm is not None
    p.reset()
    assert p.gmm is None and p._history == [] and p._ood_idx is None


def test_reset_detector_on_adapter_is_safe_for_none_fit():
    # gmm_fit='none' -> posterior is None -> reset_detector() must be a harmless no-op.
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, score=None, gmm_fit="none", ood_op="none")
    assert ad.posterior is None
    ad.reset_detector()  # must not raise


def test_reset_detector_on_adapter_clears_pooled_posterior():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **NOVA)
    assert ad.posterior is not None
    ad.posterior.update(np.concatenate([np.random.default_rng(0).normal(0.6, 0.03, 200),
                                        np.random.default_rng(1).normal(0.4, 0.03, 200)]))
    assert ad.posterior.gmm is not None
    ad.reset_detector()
    assert ad.posterior.gmm is None and ad.posterior._history == []


# ---------------------------------------------- scorer_frozen (frozen vs adapting)
def test_scorer_frozen_false_tracks_adapting_model():
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **NOVA, scorer_frozen=False)
    assert ad.scorer is ad.backbone            # same object = adapting model
    ad2 = FactorizedAdapter(load_backbone("cpu"), **NOVA)  # default frozen
    assert ad2.scorer is not ad2.backbone      # separate frozen copy


# ------------------------------------------------------------------ fpr_at_tpr95
def test_fpr_at_tpr95_perfect_separation():
    scores = torch.tensor([0.1, 0.2, 0.3, 0.9, 1.0, 1.1])  # higher = more OOD
    is_ood = torch.tensor([0, 0, 0, 1, 1, 1]).bool()
    assert fpr_at_tpr95(scores, is_ood) == 0.0             # perfectly separable


def test_fpr_at_tpr95_complete_overlap_is_one():
    # csOOD scores all BELOW csID -> to recall 95% of csOOD the threshold must
    # drop below every csID score too, so every csID is a false positive: FPR = 1.
    scores = torch.tensor([0.9, 1.0, 1.1, 0.1, 0.2, 0.3])
    is_ood = torch.tensor([0, 0, 0, 1, 1, 1]).bool()
    assert fpr_at_tpr95(scores, is_ood) == 1.0


# -------------------------------------------------------------------------- oscr
def test_oscr_known_case():
    # Orientation pin: higher score = more ID; csID scored ABOVE csOOD, all csID
    # classified correctly. With only 3 points per side the discretised CCR-FPR
    # area is exactly 17/18 (= 0.9444..); the value rises to ~1.0 as n grows
    # (see test_oscr_large_n_perfect_separation). This exact value matches the
    # reference get_oscr (spec 4c) bit-for-bit, pinning the convention.
    score_id = np.array([1.0, 1.1, 1.2])
    score_ood = np.array([0.0, 0.1, 0.2])
    pred = np.array([0, 1, 2])
    y_id = np.array([0, 1, 2])
    assert oscr(score_id, score_ood, pred, y_id) == 17.0 / 18.0


def test_oscr_large_n_perfect_separation():
    # As the populations grow, a perfectly separated + perfectly classified csID
    # set drives OSCR to ~1.0 (the discretisation gap shrinks).
    rng = np.random.default_rng(0)
    n = 200
    score_id = rng.normal(5.0, 0.5, n)     # higher = more ID
    score_ood = rng.normal(0.0, 0.5, n)    # well below csID
    pred = rng.integers(0, 10, n)
    y_id = pred.copy()                      # all correct
    assert oscr(score_id, score_ood, pred, y_id) > 0.99


def test_oscr_all_misclassified_is_zero():
    # csID perfectly separated above csOOD but EVERY csID misclassified -> CCR is
    # 0 at every threshold (no correct-and-admitted csID) -> OSCR = 0.
    score_id = np.array([1.0, 1.1, 1.2])
    score_ood = np.array([0.0, 0.1, 0.2])
    pred = np.array([1, 2, 0])   # all wrong
    y_id = np.array([0, 1, 2])
    assert oscr(score_id, score_ood, pred, y_id) == 0.0
