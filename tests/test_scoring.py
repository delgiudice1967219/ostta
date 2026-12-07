"""Tests for the scoring primitives.

Behavioral tests for:
  * energy_score        -- sharper logits -> lower energy (monotone in confidence)
  * predictive_entropy  -- flat logits -> max entropy, sharp logits -> ~0
  * max_cosine          -- a feature aligned with a class weight -> cosine 1
  * OODPosterior (GMM)  -- separates a high-mean (ID) and low-mean (OOD) mode,
                           assigning low P(OOD) to high scores and vice versa,
                           in both 'pooled' and 'perbatch' modes.
"""

import numpy as np
import torch

from scoring.energy import energy_score, predictive_entropy
from scoring.alignment import max_cosine
from scoring.gmm import OODPosterior


# ---------------------------------------------------------------- energy / entropy
def test_energy_monotone():
    sharp = torch.tensor([[10.0, 0, 0, 0]])
    flat = torch.zeros(1, 4)
    assert energy_score(sharp) < energy_score(flat)  # sharper logits -> lower energy


def test_predictive_entropy_flat_is_max():
    flat = torch.zeros(1, 4)
    sharp = torch.tensor([[20.0, 0, 0, 0]])
    # Flat 4-way distribution -> entropy = ln(4); near-one-hot -> ~0.
    assert torch.allclose(predictive_entropy(flat), torch.tensor([float(np.log(4.0))]), atol=1e-5)
    assert predictive_entropy(sharp) < predictive_entropy(flat)
    assert predictive_entropy(sharp).item() < 1e-4


# ----------------------------------------------------------------------- alignment
def test_max_cosine_aligned_is_one():
    W = torch.eye(3)
    f = torch.tensor([[5.0, 0, 0]])
    assert torch.allclose(max_cosine(f, W), torch.tensor([1.0]), atol=1e-5)


def test_max_cosine_batch_and_range():
    W = torch.eye(3)
    f = torch.tensor([[5.0, 0, 0], [0, 0, 2.0], [1.0, 1.0, 0]])
    out = max_cosine(f, W)
    assert out.shape == (3,)
    # First two are axis-aligned -> 1; the third (45 deg to nearest axis) -> 1/sqrt(2).
    assert torch.allclose(out[:2], torch.ones(2), atol=1e-5)
    assert torch.allclose(out[2], torch.tensor(float(1.0 / np.sqrt(2.0))), atol=1e-5)


# ----------------------------------------------------------------------------- GMM
def test_gmm_separates_two_modes():
    rng = np.random.default_rng(0)
    s = np.concatenate(
        [rng.normal(0.55, 0.03, 500), rng.normal(0.40, 0.03, 500)]
    )  # ID hi, OOD lo
    post = OODPosterior(mode="pooled")
    post.update(s)
    p_hi = post.posterior(np.array([0.55]))
    p_lo = post.posterior(np.array([0.40]))
    assert p_hi < 0.5 < p_lo  # high score -> low P(OOD)


def test_gmm_perbatch_and_pooled_valid_posteriors():
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.normal(0.55, 0.03, 500), rng.normal(0.40, 0.03, 500)])
    for mode in ("pooled", "perbatch"):
        post = OODPosterior(mode=mode)
        post.update(s)
        p = post.posterior(s)
        # Valid probabilities, one per input score.
        assert p.shape == (s.shape[0],)
        assert np.all(p >= 0.0) and np.all(p <= 1.0)
        # Output is plain numpy floats (detached / CPU), never a torch tensor.
        assert isinstance(p, np.ndarray)
        # The high-mean (ID) mode must get lower mean P(OOD) than the low-mean mode.
        hi_mask = s > 0.475
        assert p[hi_mask].mean() < p[~hi_mask].mean()


def test_gmm_pooled_accumulates_history():
    rng = np.random.default_rng(2)
    batch_lo = rng.normal(0.40, 0.03, 500)
    batch_hi = rng.normal(0.55, 0.03, 500)
    post = OODPosterior(mode="pooled")
    post.update(batch_lo)
    post.update(batch_hi)  # pooled: fit must now see BOTH modes
    # With both modes pooled, the GMM resolves them: 0.55 -> ID (low OOD), 0.40 -> OOD.
    assert post.posterior(np.array([0.55]))[0] < 0.5 < post.posterior(np.array([0.40]))[0]
