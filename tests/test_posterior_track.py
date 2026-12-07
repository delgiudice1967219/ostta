"""Synthetic unit tests for the posterior-quality-over-time tracker.

These tests drive :func:`track_posterior_quality` on PURE synthetic frozen-scorer
scores -- no backbone -- so they isolate the detector dynamics claim: a *pooled*
GMM (refit on accumulated history) yields a tighter, earlier-converging csID/csOOD
posterior than *per-batch* refits, because the frozen score is stationary.

The synthetic stream is *overlapping* (not trivially separable): csID scores ~
N(0.58, 0.10), csOOD ~ N(0.42, 0.10), drawn in SMALL batches (20 csID + 20 csOOD).
The overlap + small batch is deliberate -- it is the regime where the dynamics
claim bites: a per-batch GMM refit on 40 noisy points fluctuates step-to-step,
while the pooled GMM (refit on the growing pool) is far more stable. A trivially
separable stream would saturate AUROC at ~1.0 for both modes and the test would
not discriminate the two fits.

Higher score = more ID-like, matching the maxcos convention the runner feeds the
GMM (the GMM labels its higher-mean component ID, so low scores get a high
P(OOD)). The held-out eval set is drawn from the same two distributions with a
known ``is_ood`` mask, and the reported quality is the AUROC of P(OOD) as an OOD
detector on that fixed set.
"""

import numpy as np

from eval.posterior_track import track_fit_quality, track_posterior_quality

# Overlapping regime: close means + wide std + small batch => per-batch refits are
# noticeably noisier than pooled (which keeps accumulating valid stationary data).
_MU_ID, _MU_OOD, _SD = 0.58, 0.42, 0.10


def _make_stream(rng, n_batches=40, n=40):
    """A list of ``n_batches`` mixed csID+csOOD score batches (each length ``n``)."""
    def batch():
        id_ = rng.normal(_MU_ID, _SD, n // 2)
        ood = rng.normal(_MU_OOD, _SD, n // 2)
        return np.concatenate([id_, ood])

    return [batch() for _ in range(n_batches)]


def _make_eval(rng, n_per=1000):
    """Held-out eval scores + aligned is_ood mask (csID=0 then csOOD=1)."""
    ev = np.concatenate([
        rng.normal(_MU_ID, _SD, n_per),
        rng.normal(_MU_OOD, _SD, n_per),
    ])
    is_ood = np.concatenate([np.zeros(n_per), np.ones(n_per)]).astype(bool)
    return ev, is_ood


def test_pooled_beats_or_matches_perbatch_at_T():
    rng = np.random.default_rng(0)
    stream = _make_stream(rng, n_batches=40)
    ev, is_ood = _make_eval(rng)

    pooled = track_posterior_quality(stream, ev, is_ood, "pooled")
    perb = track_posterior_quality(stream, ev, is_ood, "perbatch")

    assert len(pooled) == 40 and len(perb) == 40
    assert all(0.0 <= a <= 1.0 for a in pooled)
    assert all(0.0 <= a <= 1.0 for a in perb)
    # Pooling accumulates valid (stationary) data, so the final posterior is at
    # least as good a detector as the per-batch refit (within a small tolerance).
    assert pooled[-1] >= perb[-1] - 0.02
    # Averaged over the whole stream, the pooled detector dominates per-batch.
    assert np.mean(pooled) >= np.mean(perb)


def test_pooled_improves_over_t():
    rng = np.random.default_rng(0)
    stream = _make_stream(rng, n_batches=40)
    ev, is_ood = _make_eval(rng)

    pooled = track_posterior_quality(stream, ev, is_ood, "pooled")

    # Accumulation => roughly non-decreasing quality: the late window mean is at
    # least the early window mean (within tolerance).
    assert np.mean(pooled[-10:]) >= np.mean(pooled[:10]) - 0.02


def test_perbatch_fluctuates_at_least_as_much_as_pooled():
    rng = np.random.default_rng(0)
    stream = _make_stream(rng, n_batches=40)
    ev, is_ood = _make_eval(rng)

    pooled = track_posterior_quality(stream, ev, is_ood, "pooled")
    perb = track_posterior_quality(stream, ev, is_ood, "perbatch")

    # Refitting on a single noisy 40-point batch each step is strictly less stable
    # than refitting on the growing pool, so per-batch quality fluctuates more.
    # (In this overlapping regime pooled std ~0 while per-batch std ~0.01-0.04.)
    assert np.std(perb) > np.std(pooled)


# --------------------------------------------------------------------------- fit-quality
#
# ``track_fit_quality`` measures the GMM FIT (held-out NLL + hard-split balanced
# accuracy), not just its (fit-invariant) rank-AUROC. To make the pooling effect
# visible we use a STARVED-per-batch regime: tiny batches (12 csID + 12 csOOD)
# of mildly-overlapping gaussians so a per-batch refit on 24 points is noisy,
# while the pooled fit (refit on the growing pool) converges and stabilises.
# csID N(0.6, 0.08), csOOD N(0.4, 0.08): higher score = more ID-like.
_FQ_MU_ID, _FQ_MU_OOD, _FQ_SD = 0.6, 0.4, 0.08


def _make_small_stream(rng, n_batches=40, n=24):
    """``n_batches`` STARVED mixed batches (each ``n`` = n//2 csID + n//2 csOOD)."""
    def batch():
        id_ = rng.normal(_FQ_MU_ID, _FQ_SD, n // 2)
        ood = rng.normal(_FQ_MU_OOD, _FQ_SD, n // 2)
        return np.concatenate([id_, ood])

    return [batch() for _ in range(n_batches)]


def _make_fq_eval(rng, n_per=1000):
    """Held-out eval scores + aligned is_ood mask (csID=0 then csOOD=1)."""
    ev = np.concatenate([
        rng.normal(_FQ_MU_ID, _FQ_SD, n_per),
        rng.normal(_FQ_MU_OOD, _FQ_SD, n_per),
    ])
    is_ood = np.concatenate([np.zeros(n_per), np.ones(n_per)]).astype(bool)
    return ev, is_ood


def test_track_fit_quality_returns_all_metrics_per_step():
    rng = np.random.default_rng(0)
    stream = _make_small_stream(rng, n_batches=40)
    ev, is_ood = _make_fq_eval(rng)

    out = track_fit_quality(stream, ev, is_ood, "pooled")

    assert set(out) == {"auroc", "nll", "split_acc"}
    for key in ("auroc", "nll", "split_acc"):
        assert len(out[key]) == 40, key
    # AUROC and balanced accuracy are bounded in [0, 1]; NLL is a finite real.
    assert all(0.0 <= a <= 1.0 for a in out["auroc"])
    assert all(0.0 <= a <= 1.0 for a in out["split_acc"])
    assert all(np.isfinite(v) for v in out["nll"])


def test_pooled_fit_improves_and_beats_perbatch_nll():
    rng = np.random.default_rng(0)
    stream = _make_small_stream(rng, n_batches=40)
    ev, is_ood = _make_fq_eval(rng)

    pooled = track_fit_quality(stream, ev, is_ood, "pooled")
    perb = track_fit_quality(stream, ev, is_ood, "perbatch")
    pn, qn = np.array(pooled["nll"]), np.array(perb["nll"])

    # Pooled fit IMPROVES: held-out NLL at T is no worse than at t0.
    assert pn[-1] <= pn[0] + 1e-9
    # Pooled fits BETTER than per-batch at T (lower held-out NLL).
    assert np.mean(pn[-10:]) <= np.mean(qn[-10:])
    # Pooled is MORE STABLE (less jitter) than per-batch over the late window.
    assert np.std(pn[-15:]) < np.std(qn[-15:])


def test_fit_quality_auroc_is_flat_baseline():
    rng = np.random.default_rng(0)
    stream = _make_small_stream(rng, n_batches=40)
    ev, is_ood = _make_fq_eval(rng)

    pooled = track_fit_quality(stream, ev, is_ood, "pooled")
    perb = track_fit_quality(stream, ev, is_ood, "perbatch")
    pa, qa = np.array(pooled["auroc"]), np.array(perb["auroc"])

    # AUROC of a 2-comp 1-D GMM posterior is rank-based, so for the CONVERGED
    # pooled fit it is invariant to the fit: it tracks the (frozen) score ranking
    # and is essentially constant across t. This is the fit-INVARIANT baseline that
    # motivated switching to NLL -- the pooled curve stays ~flat (tight range).
    assert pa.max() - pa.min() < 0.02
    # On AVERAGE per-batch matches it (no systematic gain over t -- the mean AUROC
    # is ~the same), so AUROC fails to reveal the pooling effect that NLL exposes.
    # (Note per-batch is NOT individually invariant: a starved refit can degenerate
    # and momentarily collapse AUROC, which is exactly why NLL/split_acc are the
    # right lens -- the rare dips here are tiny in the mean.)
    assert abs(pa.mean() - qa.mean()) < 0.05
