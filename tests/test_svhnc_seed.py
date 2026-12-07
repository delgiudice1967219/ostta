import numpy as np
import torch

from data.svhnc import load_svhn_c


def test_seed_determinism():
    # cache=False, small subset, real corruption (SVHN already in ./data)
    x1, _ = load_svhn_c("gaussian_noise", 5, indices=list(range(8)), seed=0, cache=False)
    x2, _ = load_svhn_c("gaussian_noise", 5, indices=list(range(8)), seed=0, cache=False)
    assert torch.equal(x1, x2)  # same seed -> identical
    x3, _ = load_svhn_c("gaussian_noise", 5, indices=list(range(8)), seed=1, cache=False)
    assert not torch.equal(x1, x3)  # different seed -> different (stochastic corruption)


def test_cache_load(tmp_path):
    # pre-write a fake full-set cache; assert it loads+slices, no SVHN/download
    cdir = tmp_path / "svhnc_cache"
    cdir.mkdir()
    xf = (np.arange(10 * 3 * 32 * 32).reshape(10, 3, 32, 32) % 256).astype(np.uint8)
    yf = np.arange(10, dtype=np.int64)
    np.savez(cdir / "gaussian_noise_s5_seed0.npz", x=xf, y=yf)
    x, y = load_svhn_c(
        "gaussian_noise", 5, data_dir=str(tmp_path), indices=[0, 2], seed=0, cache=True
    )
    assert x.shape == (2, 3, 32, 32)
    assert torch.equal(y, torch.tensor([0, 2]))
    assert torch.allclose(x[0], torch.from_numpy(xf[0]).float() / 255.0)
