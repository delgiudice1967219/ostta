"""Tests for the OSTTA reliability gate (faithful UniEnt csID entropy gating).

The paper's UniEnt restricts the csID entropy-minimisation term to samples whose
ADAPTED softmax probability (read at the FROZEN-source argmax class) stayed >= the
frozen-source max probability -- i.e. samples whose confidence did not drop under
adaptation. The OOD term and the marginal anti-collapse term are NOT gated.

This is exposed as an opt-in ``reliability_gate`` flag on ``FactorizedAdapter``
(default ``False`` so NOVA / Tent / BN-adapt are untouched). These tests pin:

  * ``aggregate_loss(..., gate=None)`` reproduces the pre-gate behaviour exactly
    (regression pin for both labels).
  * the gated soft / hard aggregations, hand-computed, including empty-subset
    clamp guards.
  * the preset wiring (``UNIENT`` / ``UNIENT_PLUS`` gate on, ``NOVA`` off).
  * constructor validation (the gate needs the frozen scorer).
  * an end-to-end UNIENT ``.step`` that exercises the gate path on a real
    backbone and updates only the BN affine params.
"""

import math

import torch

from methods.factorized import (
    FactorizedAdapter,
    aggregate_loss,
    NOVA,
    UNIENT,
    UNIENT_PLUS,
)
from models.backbone import load_backbone


# --------------------------------------------------------- gate=None regression
def test_aggregate_soft_gate_none_matches_current_behaviour():
    # gate=None (and the gate-less call) must both equal the pre-gate full-batch mean.
    id_contrib = torch.tensor([0.4, 0.0, 0.9, 0.0])
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])
    expected = (id_contrib + ood_contrib).mean()
    assert torch.allclose(
        aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft"), expected
    )
    assert torch.allclose(
        aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft", gate=None),
        expected,
    )


def test_aggregate_hard_gate_none_matches_current_behaviour():
    # gate=None (and the gate-less call) must both equal the pre-gate per-subset mean.
    id_contrib = torch.tensor([0.4, 0.0, 0.9, 0.0])
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])
    expected = id_contrib.sum() / 2.0 + ood_contrib.sum() / 2.0
    assert torch.allclose(
        aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard"), expected
    )
    assert torch.allclose(
        aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard", gate=None),
        expected,
    )


# ------------------------------------------------------------- gated soft term
def test_aggregate_soft_gate_renormalizes_csid_over_mask():
    # soft + gate: csID term is the mean over the gated samples, OOD term stays a
    # full-batch mean. Hand-computed, with two of four samples gated out.
    id_contrib = torch.tensor([0.4, 0.2, 0.9, 0.1])
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])
    gate = torch.tensor([1.0, 0.0, 1.0, 0.0])  # keep samples 0 and 2

    id_term = (id_contrib * gate).sum() / gate.sum()      # (0.4 + 0.9) / 2
    ood_term = ood_contrib.mean()                         # full batch
    expected = id_term + ood_term

    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft", gate=gate)
    assert torch.allclose(out, expected)


def test_aggregate_soft_gate_differs_from_ungated():
    # The gate must actually change the soft result (otherwise it is a no-op).
    id_contrib = torch.tensor([0.4, 0.2, 0.9, 0.1])
    ood_contrib = torch.tensor([0.0, -0.2, 0.0, -0.6])
    pi_ood = torch.tensor([0.0, 1.0, 0.0, 1.0])
    gate = torch.tensor([1.0, 0.0, 1.0, 0.0])
    gated = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft", gate=gate)
    ungated = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft")
    assert not torch.allclose(gated, ungated)


# ------------------------------------------------------------- gated hard term
def test_aggregate_hard_gate_renormalizes_csid_over_pseudo_id_and_gate():
    # hard + gate: csID term averaged over {pseudo-csID AND gated}; OOD unchanged.
    # 3 pseudo-csID (rows 0,1,2), 1 pseudo-csOOD (row 3); gate drops csID row 1.
    id_contrib = torch.tensor([0.4, 0.6, 0.9, 0.0])   # nonzero only on csID rows
    ood_contrib = torch.tensor([0.0, 0.0, 0.0, -0.8])  # nonzero only on csOOD row
    pi_ood = torch.tensor([0.0, 0.0, 0.0, 1.0])
    gate = torch.tensor([1.0, 0.0, 1.0, 1.0])          # row 1 gated out

    n_id_gated = ((1.0 - pi_ood) * gate).sum()          # rows 0 and 2 -> 2.0
    id_term = (id_contrib * gate).sum() / n_id_gated    # (0.4 + 0.9) / 2
    ood_term = ood_contrib.sum() / pi_ood.sum()         # -0.8 / 1
    expected = id_term + ood_term

    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard", gate=gate)
    assert torch.allclose(out, expected)


def test_aggregate_hard_gate_differs_from_ungated():
    id_contrib = torch.tensor([0.4, 0.6, 0.9, 0.0])
    ood_contrib = torch.tensor([0.0, 0.0, 0.0, -0.8])
    pi_ood = torch.tensor([0.0, 0.0, 0.0, 1.0])
    gate = torch.tensor([1.0, 0.0, 1.0, 1.0])
    gated = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard", gate=gate)
    ungated = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard")
    assert not torch.allclose(gated, ungated)


def test_aggregate_hard_gate_empty_gated_subset_does_not_divide_by_zero():
    # No csID sample survives the gate -> the csID denominator clamps to 1 (no nan).
    id_contrib = torch.tensor([0.4, 0.6, 0.0])
    ood_contrib = torch.tensor([0.0, 0.0, -0.8])
    pi_ood = torch.tensor([0.0, 0.0, 1.0])
    gate = torch.tensor([0.0, 0.0, 1.0])  # both csID rows gated out
    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="hard", gate=gate)
    assert math.isfinite(float(out))


def test_aggregate_soft_gate_all_zero_does_not_divide_by_zero():
    # Empty gate in the soft case must clamp the denominator to 1, not nan.
    id_contrib = torch.tensor([0.4, 0.6])
    ood_contrib = torch.tensor([0.0, -0.2])
    pi_ood = torch.tensor([0.0, 1.0])
    gate = torch.tensor([0.0, 0.0])
    out = aggregate_loss(id_contrib, ood_contrib, pi_ood, label="soft", gate=gate)
    assert math.isfinite(float(out))


# ------------------------------------------------------------------- presets
def test_unient_presets_enable_reliability_gate():
    assert UNIENT["reliability_gate"] is True
    assert UNIENT_PLUS["reliability_gate"] is True


def test_nova_preset_has_no_reliability_gate():
    assert not NOVA.get("reliability_gate")


# --------------------------------------------------------------- ctor validation
def test_reliability_gate_requires_frozen_scorer():
    # The gate reads the frozen-source confidence, so gmm_fit='none' (no scorer)
    # is invalid.
    bb = load_backbone("cpu")
    try:
        FactorizedAdapter(
            bb,
            score=None,
            gmm_fit="none",
            ood_op="none",
            reliability_gate=True,
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError when reliability_gate and gmm_fit='none'")


def test_reliability_gate_defaults_off():
    # NOVA / Tent rely on the gate defaulting off.
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **NOVA)
    assert ad.reliability_gate is False


# --------------------------------------------------------------- end-to-end step
def test_unient_step_runs_and_updates_only_bn_affine():
    # A full UNIENT step (gate enabled) must run on a real backbone and move only
    # the BN affine params -- the gate path executes end to end.
    bb = load_backbone("cpu")
    ad = FactorizedAdapter(bb, **UNIENT)
    assert ad.reliability_gate is True

    bn_before = [p.clone() for p in bb.bn_affine_params()]
    non_bn_before = [
        p.clone() for p in bb.model.parameters() if not p.requires_grad
    ]

    ad.step(torch.randn(16, 3, 32, 32))

    bn_after = list(bb.bn_affine_params())
    non_bn_after = [p for p in bb.model.parameters() if not p.requires_grad]

    # Some BN affine param moved.
    assert any(not torch.allclose(a, b) for a, b in zip(bn_before, bn_after))
    # No frozen (non-BN-affine) param moved.
    for a, b in zip(non_bn_before, non_bn_after):
        assert torch.allclose(a, b)
