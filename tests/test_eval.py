"""Tests for the eval metrics + time-tracking pipeline.

Two layers:

* Fast synthetic unit tests for the metric primitives
  (:func:`auroc`, :func:`accuracy`, :func:`geometry_diagnostics`) -- these assert
  the *behaviour* the trajectories depend on (perfect-separation AUROC = 1, the
  energy-AUROC sign convention, positive csID-minus-csOOD norm gaps, correct
  keys/shapes).
* An integration *smoke* for :func:`run_timetrack`: a real cached backbone + a
  TINY synthetic diagnostic set + a SHORT NOVA stream (T=2). It checks the
  pipeline returns ``T+1`` dicts with all expected keys and values in sane
  ranges -- NOT specific numbers (those are checked by the full GPU evaluation).

The ``auroc`` convention is: labels are 1 for ID and 0 for OOD, so a HIGHER score
means more ID-like. The energy-AUROC eval feeds ``scores = -energy_score(logits)``
(i.e. ``+logsumexp``), which is higher for sharper / more-ID logits -- hence the
perfect-separation test puts the csID scores ABOVE the csOOD scores.
"""

import math

import numpy as np
import pytest
import torch

from eval.metrics import auroc, accuracy, geometry_diagnostics
from eval.timetrack import run_timetrack


# ----------------------------------------------------------------------- auroc
def test_auroc_perfect_separation():
    # Reference convention: higher score = more ID (label 1). csID scores strictly
    # above csOOD scores => perfect ranking => AUROC 1.0.
    scores_id = torch.tensor([0.8, 0.9, 1.0])
    scores_ood = torch.tensor([0.0, 0.1, 0.2])
    assert auroc(scores_id, scores_ood) == 1.0


def test_auroc_inverted_separation_is_zero():
    # If csID scores sit strictly BELOW csOOD, the ranking is perfectly wrong.
    scores_id = torch.tensor([0.0, 0.1, 0.2])
    scores_ood = torch.tensor([0.8, 0.9, 1.0])
    assert auroc(scores_id, scores_ood) == 0.0


def test_auroc_energy_sign_convention():
    # End-to-end sign check: with the eval's score = -energy_score(logits)
    # (= +logsumexp), sharp/ID-like logits must out-rank flat/OOD-like logits.
    from scoring.energy import energy_score

    logits_id = torch.tensor([[10.0, 0.0, 0.0, 0.0], [8.0, 0.0, 0.0, 0.0]])
    logits_ood = torch.zeros(2, 4)  # flat -> low confidence
    scores_id = -energy_score(logits_id)
    scores_ood = -energy_score(logits_ood)
    assert auroc(scores_id, scores_ood) == 1.0


# -------------------------------------------------------------------- accuracy
def test_accuracy_trivial():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    y = torch.tensor([0, 1])
    assert accuracy(logits, y) == 1.0


def test_accuracy_half():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    y = torch.tensor([0, 0])  # second prediction is wrong
    assert accuracy(logits, y) == 0.5


# --------------------------------------------------------- geometry_diagnostics
def test_geometry_diagnostics_keys_and_norm_gap_sign():
    # csID features given LARGER norm than csOOD => both norm gaps positive.
    d, K = 8, 4
    feat_id = torch.ones(16, d) * 3.0      # big norm
    feat_ood = torch.ones(16, d) * 0.5     # small norm
    logits_id = torch.randn(16, K)
    logits_ood = torch.randn(16, K)
    W = torch.randn(K, d)

    out = geometry_diagnostics(feat_id, feat_ood, logits_id, logits_ood, W)

    expected_keys = {
        "norm_gap_l2", "norm_gap_l1", "maxcos_id", "maxcos_ood", "conf_ood",
        "srccos_ood", "cdist_id", "cdist_ood",
    }
    assert expected_keys.issubset(out.keys())
    # csID norms exceed csOOD norms => positive gaps (E[||g||]_id - E[||g||]_ood).
    assert out["norm_gap_l2"] > 0
    assert out["norm_gap_l1"] > 0
    # Every reported value is a plain Python float.
    for k in expected_keys:
        assert isinstance(out[k], float)
    # max-cosine is a similarity in [-1, 1]; confidence (max-softmax) in [0, 1].
    assert -1.0 <= out["maxcos_id"] <= 1.0
    assert -1.0 <= out["maxcos_ood"] <= 1.0
    assert 0.0 <= out["conf_ood"] <= 1.0
    # Without frozen theta_0 references the absorption keys are NaN placeholders.
    assert math.isnan(out["srccos_ood"])
    assert math.isnan(out["cdist_id"]) and math.isnan(out["cdist_ood"])


def test_geometry_diagnostics_absorption_with_references():
    # With the theta_0 references provided, the absorption diagnostics are finite
    # and behave sensibly: cosine in [-1, 1]; features placed exactly at the
    # centroids give zero distance.
    d, K = 8, 4
    feat_ood = torch.randn(16, d)
    logits = torch.randn(16, K)
    W = torch.randn(K, d)
    centroids = torch.randn(K, d)
    src = torch.randint(0, K, (16,))

    out = geometry_diagnostics(
        centroids.clone(), feat_ood, logits[:K], logits, W,
        src_class_ood=src, centroids=centroids,
    )
    assert -1.0 <= out["srccos_ood"] <= 1.0
    assert out["cdist_id"] == pytest.approx(0.0, abs=1e-5)
    assert out["cdist_ood"] >= 0.0

    # srccos of a feature aligned with its source class weight is ~1.
    aligned = W[src]
    out2 = geometry_diagnostics(
        centroids.clone(), aligned, logits[:K], logits, W,
        src_class_ood=src, centroids=centroids,
    )
    assert out2["srccos_ood"] == pytest.approx(1.0, abs=1e-5)


# -------------------------------------------------------- run_timetrack (smoke)
class _TinyD:
    """Minimal diagnostic-set carrier: (x_csid, y_csid, x_csood)."""

    def __init__(self, x_csid, y_csid, x_csood):
        self.x_csid = x_csid
        self.y_csid = y_csid
        self.x_csood = x_csood


def test_run_timetrack_integration_smoke():
    from models.backbone import load_backbone
    from methods.factorized import FactorizedAdapter, NOVA
    from data.stream import build_stream

    torch.manual_seed(0)
    backbone = load_backbone("cpu")
    adapter = FactorizedAdapter(backbone, **NOVA, lr=1e-3)

    # TINY diagnostic set: 8 csID + 8 csOOD random images (+ random labels).
    D = _TinyD(
        x_csid=torch.rand(8, 3, 32, 32),
        y_csid=torch.randint(0, 10, (8,)),
        x_csood=torch.rand(8, 3, 32, 32),
    )

    # SHORT stream: T=2 small mixed batches.
    x_csid_stream = torch.rand(40, 3, 32, 32)
    y_csid_stream = torch.randint(0, 10, (40,))
    x_csood_stream = torch.rand(40, 3, 32, 32)
    T = 2
    stream = build_stream(
        x_csid=x_csid_stream,
        y_csid=y_csid_stream,
        x_csood=x_csood_stream,
        adapt_csid_indices=list(range(40)),
        adapt_csood_indices=list(range(40)),
        N=8,
        T=T,
        open_set=True,
        seed=0,
    )

    traj = run_timetrack(backbone, adapter, stream, D, T)

    # T+1 records: t = 0, 1, 2.
    assert len(traj) == T + 1
    assert [m["t"] for m in traj] == [0, 1, 2]

    expected_keys = {
        "t", "auroc", "acc", "norm_gap_l2", "norm_gap_l1",
        "maxcos_id", "maxcos_ood", "conf_ood",
    }
    for m in traj:
        assert expected_keys.issubset(m.keys())
        assert 0.0 <= m["auroc"] <= 1.0
        assert 0.0 <= m["acc"] <= 1.0
        assert 0.0 <= m["conf_ood"] <= 1.0
        assert -1.0 <= m["maxcos_id"] <= 1.0
        assert -1.0 <= m["maxcos_ood"] <= 1.0


def test_run_timetrack_does_not_corrupt_adapter_or_params():
    """Eval must be read-only: it may not advance the adapter step counter or
    move any model parameter beyond what the T adaptation steps themselves do."""
    from models.backbone import load_backbone
    from methods.factorized import FactorizedAdapter, NOVA
    from data.stream import build_stream

    torch.manual_seed(0)
    backbone = load_backbone("cpu")
    adapter = FactorizedAdapter(backbone, **NOVA, lr=1e-3)

    D = _TinyD(
        x_csid=torch.rand(8, 3, 32, 32),
        y_csid=torch.randint(0, 10, (8,)),
        x_csood=torch.rand(8, 3, 32, 32),
    )
    T = 2
    stream = build_stream(
        x_csid=torch.rand(40, 3, 32, 32),
        y_csid=torch.randint(0, 10, (40,)),
        x_csood=torch.rand(40, 3, 32, 32),
        adapt_csid_indices=list(range(40)),
        adapt_csood_indices=list(range(40)),
        N=8, T=T, open_set=True, seed=0,
    )

    # Frozen scorer must NEVER move (eval must not touch it).
    scorer_before = [p.clone() for p in adapter.scorer.model.parameters()]

    run_timetrack(backbone, adapter, stream, D, T)

    # Adapter advanced exactly T steps (eval added none).
    assert adapter.t == T
    # The frozen GMM scorer is untouched.
    for a, b in zip(scorer_before, adapter.scorer.model.parameters()):
        assert torch.equal(a, b)
