import csv
import json
from pathlib import Path

import yaml

from aggregate import aggregate, aggregate_by_seed


def _make_run(base: Path, name, corruption, auroc_tT, seed=0, **method_over):
    d = base / f"{name}_{corruption}_s{seed}"
    (d / ".hydra").mkdir(parents=True)
    method = {
        "name": name,
        "score": "maxcos",
        "gmm_fit": "pooled",
        "ood_op": "l1_norm",
        "label": "soft",
        "lam": 0.03,
        "marginal_lambda": 0.0,
        "warmup_K": 10,
        **method_over,
    }
    (d / ".hydra" / "config.yaml").write_text(
        yaml.safe_dump(
            {"method": method, "corruption": corruption, "seed": seed, "alpha": 0.5}
        )
    )
    summ = {"n_points": 81, "t0": 0, "tT": 80}
    for k in [
        "auroc",
        "acc",
        "fpr",
        "oscr",
        "norm_gap_l2",
        "norm_gap_l1",
        "maxcos_id",
        "maxcos_ood",
        "conf_ood",
    ]:
        summ[k] = {"t0": 0.5, "tT": auroc_tT if k == "auroc" else 0.6}
    (d / "summary.json").write_text(json.dumps(summ))
    return d


def test_aggregate_two_runs(tmp_path):
    base = tmp_path / "mr" / "d" / "t"
    base.mkdir(parents=True)
    _make_run(base, "nova", "gaussian_noise", 0.93)
    _make_run(
        base,
        "unient",
        "gaussian_noise",
        0.90,
        gmm_fit="perbatch",
        ood_op="entropy_max",
        lam=0.2,
        marginal_lambda=0.2,
        warmup_K=0,
    )
    out = tmp_path / "out.csv"
    n = aggregate(str(tmp_path / "mr"), str(out))
    assert n == 2
    rows = list(csv.DictReader(out.open()))
    assert [r["method"] for r in rows] == ["nova", "unient"]  # sorted by (corruption, method)
    assert float(rows[0]["auroc_tT"]) == 0.93 and rows[0]["ood_op"] == "l1_norm"
    assert rows[1]["gmm_fit"] == "perbatch" and float(rows[1]["marginal_lambda"]) == 0.2


def test_aggregate_skips_incomplete(tmp_path):
    # a dir with .hydra but no summary.json is skipped
    base = tmp_path / "mr"
    (base / "broken" / ".hydra").mkdir(parents=True)
    (base / "broken" / ".hydra" / "config.yaml").write_text(
        yaml.safe_dump({"method": {"name": "x"}, "corruption": "c", "seed": 0})
    )
    out = tmp_path / "out.csv"
    assert aggregate(str(base), str(out)) == 0


def test_aggregate_by_seed_groups_and_reduces(tmp_path):
    # Three seeds of ONE config (nova/gaussian_noise) + one of another config.
    base = tmp_path / "mr" / "d" / "t"
    base.mkdir(parents=True)
    _make_run(base, "nova", "gaussian_noise", 0.90, seed=0)
    _make_run(base, "nova", "gaussian_noise", 0.92, seed=1)
    _make_run(base, "nova", "gaussian_noise", 0.94, seed=2)
    _make_run(base, "unient", "gaussian_noise", 0.87, seed=0,
              gmm_fit="perbatch", ood_op="entropy_max", lam=0.2)

    out = tmp_path / "byseed.csv"
    n = aggregate_by_seed(str(tmp_path / "mr"), str(out))
    assert n == 2  # two distinct configurations

    rows = {r["method"]: r for r in csv.DictReader(out.open())}
    nova = rows["nova"]
    assert int(nova["n_seeds"]) == 3
    # mean of {0.90, 0.92, 0.94} = 0.92, with a positive (nonzero) spread.
    assert abs(float(nova["auroc_tT_mean"]) - 0.92) < 1e-9
    assert float(nova["auroc_tT_std"]) > 0.0
    # single-seed config -> n_seeds=1, std collapses to 0.
    assert int(rows["unient"]["n_seeds"]) == 1
    assert float(rows["unient"]["auroc_tT_std"]) == 0.0
