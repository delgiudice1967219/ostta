import torch
from data.stream import build_stream
from data.pools import DataPools


def test_stream_zero_repeat_and_sizes():
    x_id = torch.zeros(8000, 3, 32, 32); y_id = torch.arange(8000) % 10
    x_ood = torch.ones(8000, 3, 32, 32)
    s = build_stream(x_id, y_id, x_ood, list(range(8000)), list(range(8000)),
                     N=200, T=80, open_set=True, seed=0)
    assert len(s.batches) == 80
    ids = [i for b in s.batches for i in b.csid_indices]
    assert len(ids) == 80 * 100 and len(set(ids)) == 8000      # zero-repeat over the 8000 pool
    t, xb = next(iter(s)); assert t == 1 and xb.shape == (200, 3, 32, 32)


def test_pools_disjoint_and_sizes():
    p = DataPools(n_csid=10000, n_csood=8000, n_diag_csid=2000, n_diag_csood=2000, seed=0)
    assert len(p.csid_diag) == 2000 and len(p.csood_diag) == 2000
    assert len(p.csid_adapt) == 8000 and set(p.csid_adapt).isdisjoint(p.csid_diag)
