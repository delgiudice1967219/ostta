"""CPU mechanics smoke for the Hydra runner.

This is a *mechanics* check: it drives the real ``run`` pipeline end-to-end on
CPU with a TINY override (a few-hundred-image subset of the already-cached
CIFAR-10-C + SVHN-C, ``T=2``, ``n_diag=8``) for one method (nova) and asserts it
writes a ``summary.json`` with all metric keys and a ``T+1 = 3``-point
trajectory. The headline numbers (Tent 0.79->0.65, NOVA 0.79->0.93, ...) are
verified by the full GPU evaluation, not here.

The config is composed from the real ``experiments/configs`` tree via Hydra's
compose API and the pipeline core ``run_pipeline`` is called directly, so the
test exercises the same composition + wiring the CLI uses.
"""

from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir

from run import _METRIC_KEYS, run_pipeline

# Absolute path to the structured-config tree (tests run from anywhere).
_CONFIG_DIR = str(
    (Path(__file__).resolve().parents[1] / "experiments" / "configs")
)


def test_run_pipeline_cpu_smoke(tmp_path):
    """End-to-end CPU run for nova on a tiny subset -> valid summary.json."""
    with initialize_config_dir(version_base=None, config_dir=_CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "method=nova",
                "device=cpu",
                "corruption=gaussian_noise",
                "T=2",
                "N=8",          # open-set => 4 csID + 4 csOOD per batch
                "n_diag=8",
                "batch_size=8",
                "n_examples=300",  # tiny subset of the cached data -> fast
            ],
        )

    summary = run_pipeline(cfg, tmp_path)

    # summary.json was written and round-trips.
    summary_path = tmp_path / "summary.json"
    assert summary_path.exists(), "run_pipeline did not write summary.json"
    on_disk = json.loads(summary_path.read_text())
    assert on_disk == summary

    # timetrack.npz was written alongside it.
    assert (tmp_path / "timetrack.npz").exists(), "missing timetrack.npz"

    # T+1 = 3 trajectory points, endpoints t=0 and t=T=2.
    assert summary["n_points"] == 3
    assert summary["t0"] == 0
    assert summary["tT"] == 2

    # Every metric carries a start (t0) and end (tT) value in a sane range.
    for key in _METRIC_KEYS:
        assert key in summary, f"missing metric {key} in summary"
        assert {"t0", "tT"} == set(summary[key].keys())
    # AUROC / accuracy / OOD confidence / FPR95 / OSCR are all in [0, 1].
    for key in ("auroc", "acc", "conf_ood", "fpr", "oscr"):
        for endpoint in ("t0", "tT"):
            v = summary[key][endpoint]
            assert 0.0 <= v <= 1.0, f"{key}.{endpoint}={v} out of [0,1]"


def test_alpha_maps_to_n_ood_fraction():
    """run.py derives the per-batch csOOD count as round(alpha*N); the stream honors it."""
    import torch

    from data.stream import build_stream

    N, T = 200, 3
    x_id = torch.zeros(400, 3, 4, 4)
    y_id = torch.zeros(400, dtype=torch.long)
    x_ood = torch.zeros(400, 3, 4, 4)
    idx = list(range(400))

    for alpha, expected_ood in [(0.25, 50), (0.5, 100), (0.75, 150)]:
        n_ood = round(alpha * N)  # the exact expression run_pipeline uses
        assert n_ood == expected_ood
        stream = build_stream(
            x_id, y_id, x_ood, idx, idx,
            N=N, T=T, open_set=True, seed=0, n_ood=n_ood,
        )
        for b in stream.batches:
            assert len(b.csood_indices) == expected_ood
            assert len(b.csid_indices) == N - expected_ood


def test_dump_per_sample_writes_npz(tmp_path):
    """dump_per_sample=true writes a loadable dump.npz with the 8 t0/tT arrays."""
    import numpy as np

    with initialize_config_dir(version_base=None, config_dir=_CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "method=nova",
                "device=cpu",
                "corruption=gaussian_noise",
                "T=2",
                "N=8",
                "n_diag=8",
                "batch_size=8",
                "n_examples=300",
                "dump_per_sample=true",
            ],
        )

    run_pipeline(cfg, tmp_path)

    dump_path = tmp_path / "dump.npz"
    assert dump_path.exists(), "dump_per_sample did not write dump.npz"
    d = np.load(dump_path)
    for key in (
        "energy_id_t0", "energy_ood_t0", "norm_id_t0", "norm_ood_t0",
        "energy_id_tT", "energy_ood_tT", "norm_id_tT", "norm_ood_tT",
    ):
        assert key in d, f"dump.npz missing {key}"
        assert d[key].ndim == 1 and len(d[key]) > 0
