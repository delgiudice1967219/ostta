import yaml
from pathlib import Path

CFG = Path("experiments/configs/method")

EXPECTED = {
    "cell_det_only":           dict(name="det_only",           score="maxcos",  gmm_fit="pooled",   ood_op="none",        label="soft", lam=0.0,  marginal_lambda=0.0, warmup_K=10),
    "cell_novadet_entmax":     dict(name="novadet_entmax",     score="maxcos",  gmm_fit="pooled",   ood_op="entropy_max", label="soft", lam=0.2,  marginal_lambda=0.0, warmup_K=10),
    "cell_energy_l1":          dict(name="energy_l1",          score="energy",  gmm_fit="pooled",   ood_op="l1_norm",     label="soft", lam=0.03, marginal_lambda=0.0, warmup_K=10),
    "cell_entropy_l1":         dict(name="entropy_l1",         score="entropy", gmm_fit="pooled",   ood_op="l1_norm",     label="soft", lam=0.03, marginal_lambda=0.0, warmup_K=10),
    "cell_maxcos_perbatch_l1": dict(name="maxcos_perbatch_l1", score="maxcos",  gmm_fit="perbatch", ood_op="l1_norm",     label="soft", lam=0.03, marginal_lambda=0.0, warmup_K=10),
    "cell_unient_energy":      dict(name="unient_energy",      score="energy",  gmm_fit="perbatch", ood_op="entropy_max", label="hard", lam=0.2,  marginal_lambda=0.2, warmup_K=0),
}


def test_cells_match_intended_axes():
    for stem, exp in EXPECTED.items():
        cfg = yaml.safe_load((CFG / f"{stem}.yaml").read_text())
        for k, v in exp.items():
            assert cfg[k] == v, f"{stem}.{k}: {cfg.get(k)} != {v}"
        assert cfg["frozen"] is False and float(cfg["lr"]) == 1e-3
