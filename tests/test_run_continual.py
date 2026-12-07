"""CPU mechanics smoke + continual invariants for the continual/online runner.

The full continual benchmark needs a GPU and the full data; here we drive the
Hydra-independent core ``run_continual`` end-to-end on CPU with a TINY config
(2 corruptions, 120 csID + 120 csOOD each, batch 40, ``svhnc_cache=False`` so only
120 SVHN images are corrupted per corruption) for ``method=nova`` -- which
exercises the pooled GMM, ``reset_detector()`` at the corruption boundary, and
the frozen scorer.

Two checks:

* **CPU smoke (mechanics):** ``run_continual`` writes a ``summary.json`` with a
  ``mean`` block (keys acc/auroc/fpr/oscr, all finite) and a ``per_corruption``
  block with exactly the 2 requested corruptions; a ``continual.npz`` is saved
  alongside.
* **Pool-per-corruption invariant:** after the 2-corruption NOVA run the pooled
  ``OODPosterior._history`` holds only the LAST corruption's batches (length ==
  the per-corruption batch count), proving ``reset_detector()`` fired at the
  boundary rather than pooling across both corruptions.

The headline benchmark numbers are produced by the full GPU run, not here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from omegaconf import OmegaConf

from run_continual import run_continual

# The two-corruption tiny config shared by both tests.
_CORRUPTIONS = ["gaussian_noise", "shot_noise"]
_N_EXAMPLES = 120
_BATCH_CSID = 40


def _tiny_cfg() -> OmegaConf:
    """A standalone (Hydra-independent) NOVA config for the CPU smoke."""
    return OmegaConf.create(
        {
            "method": {
                "name": "nova",
                "score": "maxcos",
                "gmm_fit": "pooled",
                "ood_op": "l1_norm",
                "label": "soft",
                "lr": 1.0e-3,
                "lam": 0.03,
                "warmup_K": 10,
                "frozen": False,
            },
            "severity": 5,
            "ood_source": "svhn_c",
            "n_examples": _N_EXAMPLES,
            "batch_csid": _BATCH_CSID,
            "seed": 0,
            "svhnc_cache": False,
            "device": "cpu",
            "out_dir": None,
            "corruptions": _CORRUPTIONS,
        }
    )


def test_run_continual_cpu_smoke(tmp_path):
    """End-to-end CPU run for nova on 2 corruptions -> valid summary.json."""
    cfg = _tiny_cfg()

    summary, _adapter = run_continual(cfg, tmp_path)

    # summary.json was written and round-trips to the returned object.
    summary_path = tmp_path / "summary.json"
    assert summary_path.exists(), "run_continual did not write summary.json"
    on_disk = json.loads(summary_path.read_text())
    assert on_disk == summary

    # the per-corruption arrays were saved alongside it.
    assert (tmp_path / "continual.npz").exists(), "missing continual.npz"

    # exactly the 2 requested corruptions, in order.
    assert summary["n_corruptions"] == 2
    assert list(summary["per_corruption"].keys()) == _CORRUPTIONS

    # the mean block carries every metric, all finite.
    assert set(summary["mean"].keys()) == {"acc", "auroc", "fpr", "oscr"}
    for key, value in summary["mean"].items():
        assert math.isfinite(value), f"mean[{key}]={value} is not finite"

    # each per-corruption entry carries the same metric keys, all finite, and the
    # probability-like metrics sit in [0, 1].
    for name in _CORRUPTIONS:
        entry = summary["per_corruption"][name]
        assert set(entry.keys()) == {"acc", "auroc", "fpr", "oscr"}
        for key, value in entry.items():
            assert math.isfinite(value), f"{name}[{key}]={value} not finite"
        for key in ("acc", "auroc", "fpr", "oscr"):
            assert 0.0 <= entry[key] <= 1.0, f"{name}[{key}]={entry[key]} out of [0,1]"


def test_run_continual_pools_per_corruption(tmp_path):
    """reset_detector() fires at the corruption boundary: the pooled GMM history
    reflects only the LAST corruption (not both pooled together)."""
    cfg = _tiny_cfg()

    _summary, adapter = run_continual(cfg, tmp_path)

    # NOVA uses a pooled GMM, so the posterior accumulates one history block per
    # batch WITHIN a corruption. Because run_continual calls reset_detector() at
    # each corruption start, after the run the history holds only the last
    # corruption's batches -- not both corruptions' (which would be 2x as many).
    nb_per_corruption = math.ceil(_N_EXAMPLES / _BATCH_CSID)
    assert adapter.posterior is not None
    assert len(adapter.posterior._history) == nb_per_corruption
