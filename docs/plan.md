# Open-Set TTA (DLAI) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean, fresh implementation of open-set TTA that benchmarks NOVA against UniEnt/UniEnt+, runs a factorized `split × lever` ablation and a training-dynamics experiment, and produces a 2-page DLAI report — all reproducing the original NOVA-TTA numbers as a correctness anchor.

**Architecture:** A small Python package `ostta` with focused modules: data (CIFAR-10-C, SVHN-C, open-set stream), backbone (RobustBench WRN-40-2/AugMix exposing features + classifier weights), scoring (energy, frozen max-cosine alignment, GMM posterior), methods (a single `FactorizedAdapter` parameterised by `split × ood_op`, with Tent/UniEnt/UniEnt+/NOVA as configs), eval (metrics + a time-tracking pipeline). Experiments are driven by configs; results aggregate to tables/figures; the paper is LaTeX in the official DLAI template.

**Tech Stack:** Python (uv-managed), PyTorch, RobustBench, scikit-learn (GMM), NumPy, Matplotlib, LaTeX (ICML/DLAI template).

## Global Constraints

- **Submission:** solo → **2-page** main text, **official ICML-style DLAI template** (download from course page). AI-use statement + references + appendix excluded from the page limit.
- **csOOD source:** **SVHN-C only.** Rome-5 is out of scope — do not implement it.
- **Protocol (unchanged from original, so numbers stay valid):** CIFAR-10-C; backbone `Hendrycks2020AugMix_WRN` (WRN-40-2, AugMix) from the RobustBench corruptions zoo; open-set batches `N=200`, `α=0.5`; `T=80` adaptation steps; shared `t=0` start = BN-adapt (BN stats updated, no gradient step); adapt **BN affine `(γ,β)` only**.
- **Primary metrics:** energy-score **AUROC** (csID vs csOOD) and **csID accuracy**. Secondary (geometry): L2/L1 norm gap, adapted & frozen max-cosine, distance-to-frozen-centroid, confidence.
- **Reproduction anchors** (gaussian_noise / SVHN-C, T=80): Tent AUROC `0.79→0.65`, acc `0.77→0.81`; NOVA AUROC `0.79→0.93`, acc `~0.80–0.82`; BN-adapt `t=0` AUROC `~0.79`.
- **GIT IS OWNED BY THE USER — agents NEVER run git.** Do not run `git init`, `git add`, `git commit`, `git push`, branch, or create the GitHub repo. The user creates the repo and makes every commit/push. Wherever a task lists a **"Commit"** step, that is a *controller checkpoint*: STOP, report the files changed and a suggested conventional-commit message, and let the user commit. (Read-only inspection like `git status`/`git diff` is acceptable only if a git repo already exists; never assume one does.)
- **Reference repo:** the original code is **`github.com/LeonardoSani/ProtoAbsorb`** (public), consumed **read-only as reference**. Take only what this project needs and **re-implement/refactor** it — no copy-paste of its structure. It must **NEVER appear in the new repo**: no clone inside the project tree, no submodule, no vendored copy. Read it via GitHub (WebFetch) or a clone kept **outside** the project dir.
- **Config & experiments use Hydra.** `hydra-core` + `omegaconf`; `run.py` is a `@hydra.main` app over a structured config tree under `experiments/configs/` (config *groups* for method, corruption, ood-source, etc.); experiments are launched with Hydra overrides and `--multirun`, not argparse/plain-YAML loading. Python deps managed with **uv**.
- **Repo discipline:** fresh repo (created by the user); keep only what this project needs; clean, well-organized modules (the original is not well-organized — improve it).
- **Confirmed reference hyperparameters** (from `docs/CODEMAP.md`, verified against the clone): optimizer **Adam, lr=1e-3**; **warm-up K=10** steps, **linear ramp on the LR** (not the loss — the ID/OOD loss split is active from t=1); NOVA **L1 weight λ=0.03**; GMM **2 components, reg_covar=1e-6, warm_start=false**, ID = **higher-mean** component; one gradient step per batch.
- **Eval protocol** (from CODEMAP): fixed held-out **D = 2000 csID + 2000 csOOD** (pool seed = stream seed), evaluated in **20 batches of 100+100**; trajectory over **t=0..T** using **θ_t post-update**; primary metric **AUROC of the energy score** (`-energy`, higher=ID); maxcos is a GMM input + geometry diagnostic, **never** the AUROC score.
- **Method definitions** — a method is a point in `(score, gmm_fit, ood_op, label)`:
  - **score** ∈ {`maxcos` (frozen θ₀ alignment), `energy`, `entropy`} — the statistic the split-GMM is fit on (ignored when `gmm_fit=none`). **Orientation (REQUIRED, Phase 2 fix):** all scores must be oriented **higher = more ID** before the GMM, because `OODPosterior` labels the higher-mean component ID. `maxcos` already is; **`energy` and `entropy` must be negated** (both are lower-=-more-ID). NOVA (maxcos) is correct in Phase 1. (Faithful UniEnt also uses maxcos — see the method definitions — so this negation is NOT needed for the headline baselines, but it remains REQUIRED for the Phase-3 energy/entropy score-axis cross-cells; it was fixed + tested in Task 2.1.)
  - **gmm_fit** ∈ {`none`, `perbatch`, `pooled`} — `pooled` = fit on all past scores, **posterior on the current batch** (NOVA); `perbatch` = fit + posterior on the current batch.
  - **ood_op** ∈ {`none`, `entropy_max` (−H), `l1_norm` (λ·‖g(x)‖₁)}; **label** ∈ {`hard`, `soft`}.
  - **Tent** = `(score=—, gmm_fit=none, ood_op=none)` · **NOVA** = `(maxcos, pooled, l1_norm, soft)` · **UniEnt** = `(maxcos, perbatch, entropy_max, hard, λ1=0.2, marginal λ2=0.2)` · **UniEnt+** = `(maxcos, perbatch, entropy_max, soft, λ1=0.2, marginal λ2=0.2)`. **[CORRECTED in Phase 2 from the paper (arXiv 2404.06065) + code (cifar/tent.py): UniEnt's distribution-aware filter is maxcos-to-classifier-weights (T3A prototypes), NOT energy; the loss adds a marginal-entropy anti-collapse term −λ2·H(f̄), and the csID/csOOD entropy terms use λ1 on csOOD. Energy/entropy presets from Task 2.1 are retained as Phase-3 score-axis cross-cells.]**
  - The score is read off a **frozen θ₀ scorer** (separate model instance, BN in train-mode so batch stats are recomputed, `requires_grad=False`, no graph) — uncorrupted by adaptation.
- **Reference usage** (read-only, never vendor into the new repo): canonical source = **`origin/main`** of the user's private repo (clone at `/leonardo_work/IscrC_AIM/ProtoAbsorb`, HEAD `f6df213`, Jun 21). Read reference files via **`git show origin/main:<path>`** — NOT the dirty `fresh-start` working tree. NOVA-TTA = module **`src/tta/nova_tta.py`** / config **`configs/nova-tta.yaml`** on main (were `cassano.*`). Trust `origin/main` `configs/*` + `src/*`. **UniEnt is NOT in the reference** — port it from upstream `github.com/gaozhengqing/UniEnt` (CVPR 2024) in Phase 2.

---

## Phase 0 — Repo setup, environment, and correctness reference

### Task 0.1: Fresh repo skeleton + uv environment

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/ostta/__init__.py`, `tests/__init__.py`
- Exists: `README.md`, `docs/DESIGN.md`, `docs/plan.md`, `docs/reference/*`

- [ ] **Step 1: Create structure** (NO git — see Global Constraints)

```bash
cd /leonardo_work/IscrC_AIM/open-set-tta-dlai
mkdir -p src/ostta/{data,models,scoring,methods,eval} tests experiments/configs experiments/scripts results paper
touch src/ostta/__init__.py tests/__init__.py
```

- [ ] **Step 2: Write `pyproject.toml`** (uv-managed)

```toml
[project]
name = "ostta"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
  "torch", "torchvision", "robustbench @ git+https://github.com/RobustBench/robustbench.git",
  "scikit-learn", "numpy", "matplotlib", "scipy", "tqdm",
  "hydra-core", "omegaconf",
]
[project.optional-dependencies]
dev = ["pytest"]
[tool.setuptools.packages.find]
where = ["src"]
```

- [ ] **Step 3: Write `.gitignore`** (ignore data/checkpoints/results blobs + scratch; keep summaries)

```gitignore
__pycache__/
*.pyc
.venv/
data/
results/**/*.pt
results/**/*.npz
!results/**/summary*.csv
!results/**/summary*.json
# Hydra run outputs
outputs/
multirun/
# SDD scratch (briefs/reports/ledger)
.sdd/
```

- [ ] **Step 4: Create env and verify imports**

Run:
```bash
uv sync
uv run python -c "import torch, robustbench, sklearn, numpy, matplotlib, hydra, omegaconf; print('ok', torch.cuda.is_available())"
```
Expected: prints `ok False` on the login node (no GPU there — acceptable; GPU appears only on a `boost_usr_prod` compute node). A clean import of all packages is the pass condition.

- [ ] **Step 5: Checkpoint (user commits)**

Do NOT run git. Report to the controller: files created + suggested commit message `chore: fresh repo skeleton + uv env (torch, robustbench, hydra)`.

### Task 0.2: Extract exact config from the reference repo → `docs/CODEMAP.md`

Reference: **`github.com/LeonardoSani/ProtoAbsorb`** (public, read-only). Do **not** clone it into the project tree (Global Constraints). Read it via GitHub WebFetch (raw file URLs / the API tree listing), or from a clone kept **outside** the project dir.

**Files:**
- Create: `docs/CODEMAP.md`

- [ ] **Step 1: Survey the reference** — list its tree, locate the files that define: the backbone/model loading, the Tent/adaptation loop, the OOD scoring (energy + alignment), the GMM/posterior, the NOVA loss, the open-set stream construction, the eval/time-tracking pipeline, and any config/hyperparameter files.

- [ ] **Step 2: Record exact values into `docs/CODEMAP.md`**, verbatim with source file:line — the RobustBench model id; SVHN-C corruption construction; NOVA hyperparameters (learning rate + schedule, optimizer, warm-up steps `K`, L1 weight `λ`, GMM settings, feature dim `d`); the open-set stream construction (`N`, `α`, seeding, zero-repeat); the held-out eval set `D` and batch sizes; the UniEnt details if present. Flag every value this plan's Global Constraints currently *assumes* vs. *confirms*. This file is the single source of truth Phase 1 copies from.

- [ ] **Step 3: Checkpoint (user commits)** — report `docs/CODEMAP.md` ready; suggested message `docs: codemap of reference config (hyperparams, protocol)`.

> **Plan refinement gate:** after 0.2, reconcile every value in this plan's Global Constraints with `CODEMAP.md`. If the reference disagrees (e.g. a different `λ`, `K`, or LR), update the constraints here before Phase 1 coding.

---

## Phase 1 — Port the minimal pipeline (clean, TDD)

### Task 1.1: Backbone wrapper (features + logits + classifier weights)

**Files:**
- Create: `src/ostta/models/backbone.py`, `tests/test_backbone.py`

**Interfaces:**
- Produces: `load_backbone(device) -> Backbone`; `Backbone.features(x)->Tensor[N,d]`, `Backbone.logits(x)->Tensor[N,K]`, `Backbone.W->Tensor[K,d]`, `Backbone.b->Tensor[K]`, `Backbone.bn_affine_params()->list[Parameter]`, `Backbone.set_bn_trainable_only()`.

- [ ] **Step 1: Write failing test**

```python
# tests/test_backbone.py
import torch
from ostta.models.backbone import load_backbone

def test_backbone_shapes_and_bn_only():
    bb = load_backbone(device="cpu")
    x = torch.randn(4, 3, 32, 32)
    f = bb.features(x); l = bb.logits(x)
    assert f.shape == (4, 128) and l.shape == (4, 10)
    assert bb.W.shape == (10, 128)
    trainable = [p for p in bb.model.parameters() if p.requires_grad]
    bn = bb.bn_affine_params()
    assert trainable and all(any(p is q for q in bn) for p in trainable)  # only BN affine trainable
```

- [ ] **Step 2: Run → expect FAIL** `uv run pytest tests/test_backbone.py -v`
- [ ] **Step 3: Implement** — load `Hendrycks2020AugMix_WRN` via `robustbench.utils.load_model(model_name=..., dataset="cifar10", threat_model="corruptions", model_dir=...)`. Per `CODEMAP.md` (reference `src/model.py:14-51`, reimplement cleanly — do NOT copy): expose features as the **input to the last `nn.Linear`** via a forward hook (`d=128`); `W,b` = that linear's `weight`/`bias` (`W:[10,128]`); BN layers run in **train mode with `track_running_stats=False`** (BN uses current-batch stats — this is the BN-adapt default the whole project relies on); `set_bn_trainable_only()` sets `requires_grad=False` everywhere then `True` on each `BatchNorm2d` `weight`/`bias`. `bn_affine_params()` returns those params. Model download hits the RobustBench zoo (network OK on login node); use a local `model_dir` (e.g. `./data/models`).
- [ ] **Step 4: Run → expect PASS**
- [ ] **Step 5: Checkpoint (user commits)** — report files + suggested message `feat(models): RobustBench WRN-40-2 backbone wrapper (features/logits/BN-affine)`. (NO git — see Global Constraints.)

### Task 1.2: Data — CIFAR-10-C, SVHN-C, pools, and the open-set stream

Mirror the canonical data layer (read read-only via `git show origin/main:src/data/<f>.py` — reimplement cleanly in `ostta`, do NOT copy): `cifar10c.py`, `svhnc.py`, `pools.py`, `stream.py`. Mirror the RNG logic exactly so the reproduction gate (1.6) matches.

**Dependency:** add `imagecorruptions>=1.1.2` to `pyproject.toml` (SVHN has no prebuilt corrupted set; SVHN-C is generated by applying the 15 CIFAR-10-C corruptions to SVHN). Then `env -u VIRTUAL_ENV uv sync --extra dev`.

**Files:**
- Create: `src/ostta/data/__init__.py`, `src/ostta/data/cifar10c.py`, `src/ostta/data/svhnc.py`, `src/ostta/data/pools.py`, `src/ostta/data/stream.py`, `tests/test_stream.py`
- Modify: `pyproject.toml` (add imagecorruptions)

**Interfaces (mirror origin/main exactly):**
- `cifar10c.py`: `load_cifar10c_data(corruption, severity=5, n_examples=10000, data_dir="./data") -> (x[N,3,32,32]∈[0,1], y[N])` via robustbench `load_cifar10c`; module-level `CORRUPTIONS` = the 15 names (gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression).
- `svhnc.py`: `load_svhn_c(corruption, severity=5, data_dir="./data", indices=None) -> (x[N,3,32,32]∈[0,1], y[N])`: torchvision `SVHN(split="test", download=True)` → ToTensor → per-image `imagecorruptions.corrupt(uint8 HWC, corruption_name, severity)` → [0,1] CHW. **Include the NumPy2/skimage compat shims** (replicate from origin/main:svhnc.py): set `np.float_=np.float64` if missing; wrap `skimage.filters.gaussian` to map `multichannel`→`channel_axis`, patch it in BOTH `skimage.filters` and `imagecorruptions.corruptions`, BEFORE `from imagecorruptions import corrupt`.
- `pools.py`: reproduce reference `DataPools(n_csid, n_csood, n_diag_csid, n_diag_csood, seed=0)` EXACTLY: `rng=np.random.default_rng(seed)`; `perm=rng.permutation(n_*)`; `*_diag=perm[:n_diag].tolist()`, `*_adapt=perm[n_diag:].tolist()`; assert adapt/diag disjoint. Exposes `.csid_adapt/.csid_diag/.csood_adapt/.csood_diag`. (Diagnostic = held-out D for Task 1.5; n_diag=2000 each, seed=0.)
- `stream.py`: reproduce reference `build_stream(x_csid, y_csid, x_csood, adapt_csid_indices, adapt_csood_indices, N, T, open_set, seed=0, n_ood=None) -> AdaptationStream` — dataclass holding `batches: list[BatchMeta(t, csid_indices, csood_indices)]`, `x_csid`, `y_csid`, `x_csood`; `__iter__` yields `(t, cat([x_csid[ids], x_csood[oods]]))`. `n_ood=N//2` for open_set (⇒ α=0.5), else 0. Zero-repeat via `_sequential_samples(rng, pool, total)` = concat `rng.permutation(pool)` until `total`; `rng=np.random.default_rng(seed)`. Methods never see is_ood; OOD identity is implicit (separate csID/csOOD tensors at eval).

- [ ] **Step 1: Write failing tests** (TDD; pure-logic on synthetic tensors — no downloads):

```python
# tests/test_stream.py
import torch
from ostta.data.stream import build_stream
from ostta.data.pools import DataPools

def test_stream_zero_repeat_and_sizes():
    x_id = torch.zeros(8000,3,32,32); y_id = torch.arange(8000)%10
    x_ood = torch.ones(8000,3,32,32)
    s = build_stream(x_id, y_id, x_ood, list(range(8000)), list(range(8000)),
                     N=200, T=80, open_set=True, seed=0)
    assert len(s.batches) == 80
    ids = [i for b in s.batches for i in b.csid_indices]
    assert len(ids) == 80*100 and len(set(ids)) == 8000      # zero-repeat over the 8000 pool
    t, xb = next(iter(s)); assert t == 1 and xb.shape == (200,3,32,32)

def test_pools_disjoint_and_sizes():
    p = DataPools(n_csid=10000, n_csood=8000, n_diag_csid=2000, n_diag_csood=2000, seed=0)
    assert len(p.csid_diag) == 2000 and len(p.csood_diag) == 2000
    assert len(p.csid_adapt) == 8000 and set(p.csid_adapt).isdisjoint(p.csid_diag)
```

- [ ] **Step 2: Run → FAIL** ; **Step 3: Implement** the four modules + add the dep + shims. **Step 4: Run → PASS** the stream/pools tests; then a **tiny loader smoke check** (report output): `load_cifar10c_data('gaussian_noise',5,n_examples=16)` and `load_svhn_c('gaussian_noise',5,indices=list(range(16)))` each return `x[16,3,32,32]` in `[0,1]` (these download CIFAR-10-C + SVHN — network OK; set a high Bash timeout).
- [ ] **Step 5: Checkpoint (user commits)** — report files + suggested message `feat(data): CIFAR-10-C + SVHN-C loaders, pools, open-set stream`. (NO git — see Global Constraints.)

### Task 1.3: Scoring — energy, frozen alignment, GMM posterior

**Files:**
- Create: `src/ostta/scoring/energy.py`, `src/ostta/scoring/alignment.py`, `src/ostta/scoring/gmm.py`, `tests/test_scoring.py`

**Interfaces:**
- Produces: `energy_score(logits)->Tensor[N]` (`= -logsumexp(logits)`); `predictive_entropy(logits)->Tensor[N]`; `max_cosine(features, W)->Tensor[N]`; `class OODPosterior(mode={"perbatch","pooled"})` with `.update(scores)` and `.posterior(scores)->p_ood` (2-component 1D `sklearn` GMM, `reg_covar=1e-6`, higher-mean component = ID).
- **Pooled semantics (NOVA, per CODEMAP):** `pooled` `.update(s)` appends `s` to an internal history and **refits** the GMM on the full pooled history; `perbatch` refits on the current scores only. `.posterior(scores)` always runs `predict_proba` on the **given** scores (so NOVA = pooled-fit + current-batch posterior). Scores are detached/numpy; `posterior` returns `P(OOD)`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_scoring.py
import torch, numpy as np
from ostta.scoring.energy import energy_score
from ostta.scoring.alignment import max_cosine
from ostta.scoring.gmm import OODPosterior

def test_energy_monotone():
    sharp = torch.tensor([[10.,0,0,0]]); flat = torch.zeros(1,4)
    assert energy_score(sharp) < energy_score(flat)  # sharper logits -> lower energy

def test_max_cosine_aligned_is_one():
    W = torch.eye(3); f = torch.tensor([[5.,0,0]])
    assert torch.allclose(max_cosine(f, W), torch.tensor([1.0]), atol=1e-5)

def test_gmm_separates_two_modes():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.normal(0.55,0.03,500), rng.normal(0.40,0.03,500)])  # ID hi, OOD lo
    post = OODPosterior(mode="pooled"); post.update(s)
    p_hi = post.posterior(np.array([0.55])); p_lo = post.posterior(np.array([0.40]))
    assert p_hi < 0.5 < p_lo  # high score -> low P(OOD)
```

- [ ] **Step 2: Run → FAIL** ; **Step 3: Implement** (`energy_score = -logsumexp`; `predictive_entropy = -Σ p·log p` on `softmax(logits)`; `max_cosine` = max cosine of L2-normalized features to L2-normalized class weights; `gmm` wraps `sklearn.mixture.GaussianMixture(n_components=2, reg_covar=1e-6)`; `pooled` accumulates all scores and refits on `update`, `perbatch` refits on the current batch only; identify the higher-mean component as ID; `posterior` returns detached `P(OOD)`). **Step 4: Run → PASS.**
- [ ] **Step 5: Checkpoint (user commits)** — report files + suggested message `feat(scoring): energy, entropy, frozen max-cosine, 2-component GMM posterior`. (NO git — see Global Constraints.)

### Task 1.4: The factorized adapter (Tent + NOVA first)

**Files:**
- Create: `src/ostta/methods/base.py`, `src/ostta/methods/factorized.py`, `tests/test_methods.py`

**Interfaces:**
- Produces: `FactorizedAdapter(backbone, score, gmm_fit, ood_op, label='soft', lr=1e-3, lam=0.03, warmup_K=10)` with `.step(batch_x)->None` (one BN-affine gradient step, linear LR warm-up over `warmup_K`) and `.loss_terms(batch_x)->dict`. Axes per Global Constraints: `score∈{maxcos,energy,entropy}` (computed by a frozen θ₀ scorer; ignored when `gmm_fit=none`), `gmm_fit∈{none,perbatch,pooled}`, `ood_op∈{none,entropy_max,l1_norm}`, `label∈{hard,soft}`. Config dicts `TENT`, `NOVA` here; `UNIENT`/`UNIENT_PLUS` added in Phase 2.

- [ ] **Step 1: Write failing tests** (behavioural, not numeric)

```python
# tests/test_methods.py
import torch
from ostta.models.backbone import load_backbone
from ostta.methods.factorized import FactorizedAdapter, TENT, NOVA

def test_tent_updates_only_bn_affine():
    bb = load_backbone("cpu"); before = [p.clone() for p in bb.model.parameters()]
    ad = FactorizedAdapter(bb, **TENT, lr=1e-3)
    ad.step(torch.randn(8,3,32,32))
    changed = [not torch.equal(a,b) for a,b in zip(before, bb.model.parameters())]
    bn = set(id(p) for p in bb.bn_affine_params())
    assert all((id(p) in bn) for p,c in zip(bb.model.parameters(), changed) if c)

def test_nova_loss_has_norm_term():
    bb = load_backbone("cpu"); ad = FactorizedAdapter(bb, **NOVA, lr=1e-3, lam=1.0)
    terms = ad.loss_terms(torch.randn(16,3,32,32))
    assert "id_entropy" in terms and "ood_norm" in terms and terms["ood_norm"] >= 0
```

- [ ] **Step 2: Run → FAIL** ; **Step 3: Implement** the unified loss `L = mean( π_ID·H(p) + π_OOD·ood_op )`, where `π` is the GMM posterior over the chosen **frozen score** (`gmm_fit=none ⇒ π_ID=1, π_OOD=0`, i.e. Tent); `ood_op∈{0, −H(p) (entropy_max), λ·‖g(x)‖₁ (l1_norm)}`; `label` toggles hard threshold vs soft weight; linear LR warm-up over `warmup_K`. The frozen scorer is a **separate θ₀ backbone instance** (train-mode BN batch-stats, `requires_grad=False`, no graph). `loss_terms` returns `{'id_entropy':…, 'ood_norm':…}`. Define `TENT=dict(score=None, gmm_fit='none', ood_op='none')` and `NOVA=dict(score='maxcos', gmm_fit='pooled', ood_op='l1_norm', label='soft')`. **Step 4: Run → PASS.**
- [ ] **Step 5: Checkpoint (user commits)** — report files + suggested message `feat(methods): factorized (score×gmm_fit×ood_op×label) adapter; Tent + NOVA`. (NO git — see Global Constraints.)

### Task 1.5: Eval metrics + time-tracking pipeline

**Files:**
- Create: `src/ostta/eval/metrics.py`, `src/ostta/eval/timetrack.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces: `auroc(scores, is_ood)->float`, `accuracy(logits, y)->float`, `geometry_diagnostics(features, logits, is_ood, W, frozen_centroids)->dict`; `run_timetrack(backbone, adapter, stream, eval_set, T)->list[dict]` returning per-step `m(t)` = {auroc, acc, norm_gap_l2, norm_gap_l1, maxcos_adapted, maxcos_frozen, centroid_dist, confidence}.

- [ ] **Step 1: Write failing test**

```python
# tests/test_metrics.py
import torch
from ostta.eval.metrics import auroc, accuracy
def test_auroc_perfect():
    scores = torch.tensor([0.1,0.2,0.8,0.9]); is_ood = torch.tensor([0,0,1,1]).bool()
    assert auroc(scores, is_ood) == 1.0   # higher score = OOD here
def test_accuracy():
    logits = torch.tensor([[2.,0],[0,2.]]); y = torch.tensor([0,1])
    assert accuracy(logits, y) == 1.0
```

- [ ] **Step 2: Run → FAIL** ; **Step 3: Implement** (`auroc` via `sklearn.metrics.roc_auc_score` with the energy sign that makes csOOD the positive class; `run_timetrack` adapts on the stream, snapshots `(γ,β)` each step, evaluates a frozen copy on the fixed held-out `D`, records `m(t)`). **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `git commit -am "feat(eval): metrics + time-tracking pipeline"`

### Task 1.6: Reproduce the original numbers (the correctness gate)

Wire the Phase-1 modules into a **Hydra** runner + a SLURM sbatch, then reproduce the reference headline on a GPU node. **Split:** the *implementer* builds the runner + Hydra configs + sbatch + a CPU mechanics smoke (Steps 1–2); the *controller* runs the GPU job + verifies the anchors (Steps 3–5 — async SLURM + the CUDA-driver check).

**Files:**
- Create: `src/ostta/run.py` (`@hydra.main` app), `experiments/configs/config.yaml` (+ group `method/{bnadapt,tent,nova}.yaml`), `experiments/scripts/repro.sbatch`, `tests/test_run.py`

**Design:**
- `run.py` = `@hydra.main(config_path="../../experiments/configs", config_name="config")`. Config groups: `method` (bnadapt/tent/nova); top-level keys `corruption, severity=5, ood_source=svhn_c, N=200, T=80, seed=0, n_diag=2000, out_dir, device`. It loads csID (CIFAR-10-C) + csOOD (SVHN-C) for `corruption@severity`, builds `DataPools` (n_diag each, seed), `build_stream` (adapt pools, N, T, open_set=True, seed), builds the adapter from the `method` config, runs `run_timetrack`, and saves `results/<run>/timetrack.npz` + `summary.json` (start/end of each metric). Hydra run dirs go under `outputs/` (gitignored).
- **bnadapt** = the shared t=0 baseline: an adapter whose `.step()` is a no-op (θ stays θ₀), so its trajectory is flat at θ₀ (BN batch-stat eval). `tent`/`nova` use the Task-1.4 configs.
- `repro.sbatch`: `#SBATCH --account=iscrc_aim`, `--partition=boost_usr_prod`, `--gres=gpu:1`, `--time=01:00:00`, `--cpus-per-task=8`; body = `env -u VIRTUAL_ENV uv run python -m ostta.run -m method=bnadapt,tent,nova corruption=gaussian_noise device=cuda`.

- [ ] **Step 1 (implementer):** build `run.py` + Hydra config tree + `repro.sbatch`.
- [ ] **Step 2 (implementer): CPU mechanics smoke** (`tests/test_run.py` or a script): run `run.py` with a TINY override (`T=2`, small `n_diag`, a subset) on CPU end-to-end for one method; assert it writes `summary.json` with the metric keys and T+1 trajectory points. Uses the already-cached CIFAR-10-C/SVHN. **Then STOP — report; the controller runs the GPU steps.**
- [ ] **Step 3 (controller): GPU readiness** — sbatch/srun a tiny `torch.cuda.is_available()` + matmul check on `boost_usr_prod`. **If CUDA fails** (torch 2.12 CUDA-13 wheels vs Leonardo driver) **pin torch to a cu12x build** + re-sync, re-check. Python API unchanged ⇒ Phase-1 code unaffected.
- [ ] **Step 4 (controller): full repro run** — submit `repro.sbatch` (gaussian_noise/SVHN-C, T=80, bnadapt+tent+nova); poll to completion.
- [ ] **Step 5 (controller): verify anchors** — Tent AUROC `0.79→~0.65`, NOVA `0.79→~0.93`, acc `~0.80–0.82`; bnadapt t=0 `~0.79`. Tolerance ±0.02. If off, debug vs CODEMAP (model id, λ, K, stream seed, auroc convention). **This gate blocks Phase 2.**
- [ ] **Step 6: Checkpoint (user commits)** — suggested `feat(run): hydra runner + sbatch; reproduces Tent/NOVA on gaussian_noise/SVHN-C`. (NO git.)

---

## Phase 2 — UniEnt / UniEnt+

### Task 2.1: UniEnt & UniEnt+ as factorization configs

**Files:**
- Modify: `src/ostta/methods/factorized.py` (add `UNIENT`, `UNIENT_PLUS` configs); `tests/test_methods.py`
- Reference: `github.com/gaozhengqing/UniEnt`

**Interfaces:**
- Produces (SUPERSEDED by the faithful definition — see Global Constraints / Task 2.3): the Phase-2 energy presets were an unverified guess. The faithful UniEnt is `dict(score="maxcos", gmm_fit="perbatch", ood_op="entropy_max", label="hard"/"soft", lam=0.2, marginal_lambda=0.2)` and requires a marginal-entropy term in the adapter.

- [ ] **Step 1: Test** — `FactorizedAdapter(bb, **UNIENT)` produces a loss with an `ood_entropy_max` term and uses a per-batch GMM (assert `adapter.posterior.mode == "perbatch"`).
- [ ] **Step 2: Run → FAIL ; Step 3: Implement** the two configs (entropy-max term `= -H(p)`; hard vs soft labelling). Cross-check the loss/threshold conventions against the official UniEnt repo. **Step 4: PASS.**
- [ ] **Step 5: Commit** `git commit -am "feat(methods): UniEnt and UniEnt+ as split×lever configs"`

### Task 2.2: UniEnt sanity run

**Files:** Create: `experiments/configs/unient_gaussian_svhn.yaml`

- [ ] **Step 1: Run** UniEnt + UniEnt+ on `gaussian_noise`/SVHN-C, T=80. **Step 2: Verify** they run end-to-end and produce plausible AUROC/acc trajectories (no NaNs; entropy-max actually moves csOOD). Cross-check direction against UniEnt's paper behaviour. **Step 3: Commit** the config + summary.

---

## Phase 3 — Detector × lever ablation + benchmark sweep (the headline)

> **Framing (updated after the Phase-2 faithfulness work + lit review):** NOVA and UniEnt share the **same detector** — frozen max-cosine-to-classifier-weights → 2-component GMM. ROSETTA (2026, arXiv 2604.01589) independently uses NOVA's **feature-norm-suppression lever**. So the contribution must isolate **both** axes: (a) the **lever** — the csOOD objective (`ood_op`) under a *fixed* detector; and (b) the **detector** — `score × gmm_fit × label` under a *fixed* lever. Two distinct comparisons live here: the **controlled ablation** (hold all but one factor; isolates causation) and the **as-published benchmark** (each method at its faithful config; the sweep).

> **Phase-3 Global Constraints** (in addition to the top-level ones):
> - **Seeded, disk-cached SVHN-C for every run** (Task 3.0): csOOD seed = the run's `seed`, so all cells/methods see identical csOOD and sub-0.02 differences become meaningful (today's unseeded SVHN-C put ablation deltas at the noise floor).
> - **Faithful method definitions** (from the corrected Global Constraints): **NOVA** = `(maxcos, pooled, l1_norm, soft, lam=0.03, marginal_lambda=0, warmup_K=10)`; **UniEnt/UniEnt+** = `(maxcos, perbatch, entropy_max, hard/soft, lam=0.2, marginal_lambda=0.2, warmup_K=0)`; **Tent** = `(—, none, none, warmup_K=10)`; **BN-adapt** = `frozen`.
> - **Controlled cells** vary exactly ONE factor from a fixed base `(maxcos, pooled, soft, marginal_lambda=0, warmup_K=10)`; only the studied axis changes (do not let `lam`/`marginal_lambda`/`warmup_K` drift unless they ARE the studied axis).
> - **Compute:** every sbatch uses `env -u VIRTUAL_ENV uv run --no-sync` (compute nodes have no network). Account `iscrc_aim`, partition `boost_usr_prod`.
> - **NO git by agents** (controller checkpoints only).

### Task 3.0: Seeded + disk-cached SVHN-C (reproducibility prerequisite)

**Files:**
- Modify: `src/data/svhnc.py`, `src/run.py` (pass `seed` to the csOOD loader), `.gitignore` (ignore the cache dir)
- Test: `tests/test_svhnc_seed.py`

**Interfaces:**
- Produces: `load_svhn_c(corruption, severity=5, data_dir="./data", indices=None, seed=0, cache=True) -> (x[N,3,32,32]∈[0,1], y[N])`. With `cache=True` the **full** corrupted SVHN test set for `(corruption, severity, seed)` is generated once **deterministically** (`np.random.seed(seed)` before the per-image `corrupt` loop, canonical SVHN-test order) and saved to `data/svhnc_cache/{corruption}_s{severity}_seed{seed}.npz` (store **uint8** to save disk; `/255.` to `[0,1]` on load); `indices` slices the cached full set. The NumPy2/skimage shims stay BEFORE `from imagecorruptions import corrupt`.

- [ ] **Step 1: Write the failing test** (`tests/test_svhnc_seed.py`): corrupt the same 8 SVHN images twice with `seed=0, cache=False` for a *stochastic* corruption (`gaussian_noise`) → identical tensors; `seed=0` vs `seed=1` → differ; then a cache round-trip (generate → load-from-cache) → identical. (Downloads SVHN once; set a high Bash timeout.)
- [ ] **Step 2: Run → FAIL** (`load_svhn_c` has no `seed`/`cache` params yet).
- [ ] **Step 3: Implement** — factor out `_generate_svhn_c(corruption, severity, data_dir, seed)` that does `np.random.seed(seed)` then corrupts **all** test images in order; wrap with the npz cache (uint8 store, `/255.` on load); slice by `indices`. Add `seed=cfg.seed` at the `load_svhn_c` call in `run.py`. Add `data/svhnc_cache/` to `.gitignore`.
- [ ] **Step 4: Run → PASS** + a tiny real smoke (16 images, twice, identical).
- [ ] **Step 5: Checkpoint (user commits)** — suggested `feat(data): seeded + disk-cached SVHN-C (reproducible csOOD)`. (NO git.)

### Task 3.1: The aggregator (runs → summary CSV)

**Files:**
- Create: `src/aggregate.py`, `tests/test_aggregate.py`

**Interfaces:**
- Produces: `aggregate(multirun_dir: str, out_csv: str) -> None` — walks each run subdir, reads `summary.json` + the Hydra-resolved config `.hydra/config.yaml` (for `method.name, score, gmm_fit, ood_op, label, lam, marginal_lambda, warmup_K, corruption`), and writes one CSV row per run with those config fields + `{auroc,acc,norm_gap_l2,norm_gap_l1,maxcos_id,maxcos_ood,conf_ood}` at `t0` and `tT`. Deterministic column order; sorted rows.

- [ ] **Step 1: Write the failing test** — build a temp dir with 2 fake run subdirs (each a hand-written `summary.json` + `.hydra/config.yaml`), call `aggregate(tmp, out.csv)`, assert the CSV has 2 rows with the right method names and `auroc_tT` values.
- [ ] **Step 2: Run → FAIL ; Step 3: Implement** (`pathlib` walk + `json`/`OmegaConf.load` + `csv.DictWriter`). **Step 4: Run → PASS.**
- [ ] **Step 5: Checkpoint (user commits)** — `feat(eval): multirun → summary.csv aggregator`. (NO git.)

### Task 3.2: Ablation-grid cell configs + run

**Files:**
- Create method configs under `experiments/configs/method/`:
  - `cell_det_only.yaml` = `(maxcos, pooled, none, soft)` — detector-only (csID entropy-min, no csOOD op)
  - `cell_novadet_entmax.yaml` = `(maxcos, pooled, entropy_max, soft, lam=0.2, marginal_lambda=0)` — NOVA-detector + UniEnt-lever
  - `cell_energy_l1.yaml` = `(energy, pooled, l1_norm, soft, lam=0.03)` — score-axis swap (energy detector)
  - `cell_entropy_l1.yaml` = `(entropy, pooled, l1_norm, soft, lam=0.03)` — score-axis swap (entropy detector)
  - `cell_maxcos_perbatch_l1.yaml` = `(maxcos, perbatch, l1_norm, soft, lam=0.03)` — gmm_fit swap
  - `cell_unient_energy.yaml` = `(energy, perbatch, entropy_max, hard, lam=0.2, marginal_lambda=0.2, warmup_K=0)` — the energy-filter finding (report WITH the metric-coupling caveat)
- Create: `experiments/scripts/ablation_grid.sbatch`

- [ ] **Step 1 (implementer):** write the 6 cell YAMLs above (mirror `nova.yaml`'s key set; every key forwarded to `FactorizedAdapter` by `run.py`). The **lever ablation** = `{nova, cell_novadet_entmax, cell_det_only}` (identical `(maxcos, pooled, soft, marginal=0, warmup_K=10)` base, only `ood_op` differs). The **detector ablation** = `{nova, cell_energy_l1, cell_entropy_l1, cell_maxcos_perbatch_l1}` (NOVA's lever fixed, one detector axis differs each).
- [ ] **Step 2 (implementer):** `ablation_grid.sbatch` = `env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m method=nova,unient,unient_plus,tent,bnadapt,cell_det_only,cell_novadet_entmax,cell_energy_l1,cell_entropy_l1,cell_maxcos_perbatch_l1,cell_unient_energy corruption=gaussian_noise device=cuda` (seeded SVHN-C, T=80). **STOP — report; controller runs GPU.**
- [ ] **Step 3 (controller): run** the grid (sbatch), poll; **aggregate** to `results/ablation_grid/summary.csv`.
- [ ] **Step 4 (controller): verify** the lever cells share an identical detector (so the AUROC/acc difference is attributable to `ood_op`) and the detector cells share NOVA's lever; sanity-check no NaNs. **Checkpoint (user commits):** `feat(experiments): detector×lever ablation grid + summary`. (NO git.)

### Task 3.3: Full benchmark sweep (15 corruptions × SVHN-C)

**Files:** Create: `experiments/scripts/sweep.sbatch`; output `results/sweep/summary.csv` (+ `results/sweep/mean.csv`).

- [ ] **Step 1 (implementer):** `sweep.sbatch` = SLURM array `--array=0-14`; map `$SLURM_ARRAY_TASK_ID` → the 15 `CORRUPTIONS` names; each task runs `… uv run --no-sync python src/run.py -m method=bnadapt,tent,nova,unient,unient_plus corruption=<that> device=cuda` (seeded SVHN-C, T=80, full SVHN csOOD). **STOP — report; controller runs GPU.**
- [ ] **Step 2 (controller): submit** the array; poll all 15 to completion.
- [ ] **Step 3 (controller): aggregate** with `src/aggregate.py` → `results/sweep/summary.csv` (per corruption × method, AUROC/acc t0→tT) + a **mean row** per method across the 15. 
- [ ] **Step 4 (controller): paper comparison** — put our **CIFAR-10-C mean** for `tent`, `nova`, `unient`, `unient_plus` next to the paper (TENT+UniEnt 84.3/92.3, TENT+UniEnt+ 84.0/93.2), **with the explicit caveat**: our protocol = per-corruption reset + T=80 + held-out D eval; theirs = continual + 1-step/batch online single-pass + stream eval. The number to read is the **gap NOVA→UniEnt**, not the absolute match. **Checkpoint (user commits):** `feat(experiments): 15-corruption benchmark sweep + paper-comparison table`. (NO git.)

### Task 3.4: ROSETTA — read, assess, baseline-if-tractable (stretch / gated)

**Files:** Create: `docs/rosetta_assessment.md` (+ `experiments/configs/method/rosetta.yaml` only if the gate passes).

- [ ] **Step 1:** Read ROSETTA (arXiv 2604.01589) full paper + code if released — extract its exact loss (the **angular loss** + the **feature-norm loss**), detector, protocol, hyperparams (mirror the UniEnt verification: read, don't guess). Write `docs/rosetta_assessment.md`.
- [ ] **Step 2:** Assess the mapping to our factorization — does its feature-norm loss reduce to our `l1_norm`/an `l2_norm` lever? Is the angular loss representable, or a genuinely new op?
- [ ] **Step 3: GATE (controller → user):** present the assessment. If ROSETTA maps cleanly (a config or one small new `ood_op`), add it as a method + include it in the sweep. If it needs substantial new machinery, **stop** — cite it as related work (noting the lever overlap) and do not over-build for a 2-page report. Do NOT add a new lever without user sign-off.

---

## Phase 3B — Continual/online benchmark in the paper's protocol (fair, 1:1 reproduction)

> **Why:** the Phase-3 sweep ran every method in OUR protocol (per-corruption reset, T=80, held-out-D), so baseline numbers don't match their papers and our protocol *changes* them (spares Tent error-accumulation; denies UniEnt its continual accumulation). To report baselines **1:1 with the paper** AND get a **fair head-to-head**, run ALL methods in the **paper's continual/online protocol**. Full faithful spec (verbatim code citations): **`docs/unient_protocol_spec.md`**.
>
> **Decisions (user):** (1) **NOVA pools per-corruption** — reset the GMM history at each of the 15 corruption boundaries (the frozen-score is stationary only within a corruption; BN-affine still carries over continually). (2) **UniEnt at λ₁=λ₂=0.2** (paper operating point; no grid search).
>
> **Protocol (from spec):** continual (build adapter+optimizer ONCE, **no reset** across the 15 corruptions in fixed order, severity 5); per corruption load 10000 csID (CIFAR-10-C) + 10000 csOOD (SVHN-C, **seeded**, unshuffled); stream **100 batches of 100 csID + 100 csOOD** (concat ID-then-OOD), **1 Adam step/batch** (lr 1e-3, BN-affine only), **predict-with-current-θ then step**; **evaluate on the adapted stream itself**, accumulated **per corruption** then averaged over 15. **Acc = csID-only**; **AUROC = energy (logsumexp), csID-positive** (≡ our `auroc(-energy, is_ood)` — same value). **Baselines use ONLY their declared design** (UniEnt = per-batch GMM, warmup_K=0; Tent/BN = no warm-up); **NOVA uses all its contributions** (pooled-per-corruption, frozen scorer, soft, warm-up) and we ablate each.
>
> **Targets to reproduce (paper CIFAR-10-C, continual):** BN-adapt 84.2/80.4 · Tent 79.4/65.4 · UniEnt 84.3/92.3 · UniEnt+ 84.0/93.2 (acc/AUROC). Our per-corruption results stay as NOVA's *reference-protocol* reproduction (appendix).

### Task 3B.1: Adapter detector-reset + scorer-source flag + continual eval metrics

**Files:** Modify `src/methods/factorized.py`, `src/eval/metrics.py`; Test `tests/test_continual_bits.py`.

**Interfaces:**
- `FactorizedAdapter.reset_detector() -> None` — clears the pooled `OODPosterior` history (no-op when `gmm_fit in {none, perbatch}`). Lets the continual runner reset NOVA's pool per corruption.
- `FactorizedAdapter(..., scorer_frozen: bool = True)` — when `False`, score from the **adapting** model instead of the frozen θ₀ copy (for the frozen-vs-adapting ablation). Default `True` = current behavior.
- `fpr_at_tpr95(scores, is_ood) -> float` and `oscr(score_id, score_ood, pred, y_id) -> float` in `eval/metrics.py` (formulas verbatim from spec §4b/§4c).

- [ ] **Step 1: failing tests** — `reset_detector` empties pooled history (posterior after reset matches a fresh fit); `scorer_frozen=False` makes the scorer track the adapting model (its params move after a step); `fpr_at_tpr95` on a perfectly-separated set = 0.0; `oscr` on a trivial case = known value.
- [ ] **Step 2: FAIL → Step 3: implement → Step 4: PASS** + full suite no regression.
- [ ] **Step 5: Checkpoint** — suggested `feat(methods,eval): detector reset + scorer-source flag + FPR@TPR95/OSCR`.

### Task 3B.2: Continual runner (`src/run_continual.py`)

**Files:** Create `src/run_continual.py`, `experiments/configs/continual.yaml`, `experiments/scripts/continual.sbatch`, `tests/test_run_continual.py`.

**Design (per spec §7–8):** `@hydra.main`; build backbone+adapter ONCE; loop the 15 corruptions (sev 5, fixed order), NO reset of θ/optimizer between them; at each corruption boundary call `adapter.reset_detector()` (pool-per-corruption); load csID(10000)+csOOD(10000, `seed=cfg.seed`); for `c in range(100)`: `xb = cat(x_id[100c:100c+100], x_ood[...])`; record pre-step logits via the adapter's forward, then `adapter.step(xb)`; accumulate per-corruption `energy=-energy_score`→ feed `auroc` with `is_ood`, csID argmax-acc, FPR, OSCR; after 100 batches store per-corruption metrics; average over 15. Save `results/continual/<method>/summary.json` (mean + per-corruption) + `.npz`.
- **Predict-then-step:** must record the logits BEFORE the gradient step (spec: returned logits are pre-update). Use a no-grad forward for the recorded prediction, then `adapter.step`.
- [ ] **Step 1–2 (implementer):** build the runner + config + sbatch (`uv run --no-sync`); **CPU smoke** (2 corruptions, 3 batches, tiny n) asserting a valid `summary.json` with the metric keys + 15-or-fewer per-corruption entries. **STOP — controller runs GPU.**
- [ ] **Step 3: Checkpoint** — `feat(run): continual/online benchmark runner (paper protocol)`.

### Task 3B.3 (controller, GPU): reproduce baselines 1:1 — THE GATE

- [ ] Run BN-adapt, Tent, UniEnt, UniEnt+ continual (warmup_K=0 for all; UniEnt λ₁=λ₂=0.2). Verify vs paper: **BN ~80.4 AUROC, Tent ~65.4, UniEnt ~92.3, UniEnt+ ~93.2** (acc 84.2/79.4/84.3/84.0). Tolerance ±~1–2 (GMM nondeterminism + minor protocol detail). **If UniEnt is well off 92.3, debug** (candidate: the OSTTA reliability gate `values ≥ values0` on csID, present in their `forward_and_adapt` but NOT yet in our adapter — spec §3a; add it if needed). This gate blocks 3B.4.

### Task 3B.4 (controller, GPU): NOVA + contribution ablation, continual

- [ ] Run **NOVA** continual (pool-per-corruption, frozen, soft, warmup_K=10, L1 λ=0.03) → fair head-to-head vs the reproduced baselines.
- [ ] **Ablate NOVA's contributions** (one factor off at a time, continual): pooled→perbatch; soft→hard; warm-up→0; frozen→adapting (`scorer_frozen=False`); lever L1→entropy-max→none. Aggregate to `results/continual/ablation.csv`; report which contributions earn their place (Δ AUROC/acc). **Checkpoint.**
- [ ] **Phase-4 hook:** the pooled-vs-perbatch row here + Phase-4 dynamics jointly back the pooling claim.

---

## Phase 4 — Training-dynamics experiment

### Task 4.1: Posterior-quality-over-time (pooled vs per-batch)

**Files:** Create: `src/ostta/eval/posterior_track.py`, `experiments/configs/dynamics.yaml`, `tests/test_posterior_track.py`

**Interfaces:**
- Produces: `track_posterior_quality(stream, scorer, mode, T)->list[float]` = AUROC of `π(OOD|x)` against true `is_ood`, per step `t`, for `mode∈{perbatch,pooled}`.

- [ ] **Step 1: Test** — on a synthetic separable stream, `pooled` quality at the final step ≥ `perbatch`, and pooled is non-decreasing in `t` (within tolerance).
- [ ] **Step 2: FAIL ; Step 3: Implement ; Step 4: PASS.**
- [ ] **Step 5: Run** on `gaussian_noise`/SVHN-C; save the two curves. **Step 6: Commit.**

---

## Phase 5 — Geometry diagnostics on UniEnt/UniEnt+

### Task 5.1: Run the existing diagnostics on UniEnt/+

**Files:** Create: `experiments/configs/geometry_all_methods.yaml`

- [ ] **Step 1:** Run `run_timetrack` (already records geometry) for {Tent, UniEnt, UniEnt+, NOVA} on `gaussian_noise`/SVHN-C, capturing norm gap, adapted max-cosine, absorption, confidence over `t`.
- [ ] **Step 2: Verify** the diagnostics show *which lever each method moves* (e.g. NOVA opens the norm gap; UniEnt acts on the angular/confidence side). **Step 3: Commit** summaries.

---

## Phase 6 — Figures and tables

### Task 6.1: Generate all paper assets from saved results

**Files:** Create: `src/ostta/figures.py`, `experiments/scripts/make_assets.py`

- [ ] **Step 1:** Implement plotting from `results/**`: (a) AUROC/acc over `t` for the methods; (b) the `split × lever` ablation bar/table; (c) posterior-quality-over-time (pooled vs per-batch); (d) geometry diagnostics; (e) the 15-corruption summary table (LaTeX). Each reads only saved `.npz`/`.csv` — no re-running.
- [ ] **Step 2: Run** `make_assets.py`; output to `paper/figures/` and `paper/tables/`. **Step 3: Verify** the headline figure matches Phase 1.6 numbers. **Step 4: Commit** the asset scripts (and committed summary CSVs).

---

## Phase 7 — Report and finalisation

### Task 7.1: Write the 2-page report in the official template

**Files:** Create: `paper/main.tex` (+ official DLAI `.sty`), `paper/refs.bib`

- [ ] **Step 1:** Download the official DLAI/ICML template into `paper/`. **Step 2:** Write the main text per `DESIGN.md` structure (Abstract; Intro + 4 contribution bullets; compressed Setup; compressed Diagnosis + 1 fig; NOVA & method space + the table; Experiments — benchmark, ablation, dynamics; Conclusion). **Step 3:** Appendix: full geometry/trajectories, full tables, the energy/logit derivation + one small proposition, implementation details, limitations. **Step 4: Verify** `pdflatex` compiles and main text is ≤ 2 pages. **Step 5: Commit.**

### Task 7.2: AI-use statement + repo polish

**Files:** Create: `paper/ai_statement.tex` (or section), finalize `README.md`

- [ ] **Step 1:** Write the AI-use statement as a per-task table (honest account of Claude Code's role: planning, code scaffolding, debugging, plot styling, writing assistance — and what was the author's own: the idea, the thesis, the design decisions). **Step 2:** Ensure repo is shareable: clean README, runnable instructions, results summaries committed. **Step 3:** Make repo public or share with `rodola`, `strano`, `solombrino`. **Step 4: Commit + push.**

### Task 7.3: Submit

- [ ] **Step 1:** Register on Infostud for the chosen session. **Step 2:** Email repo link + 2-page PDF + AI statement to `{rodola,strano,solombrino}@di.uniroma1.it`, subject `[DLAI 2026] Project delivery`.

---

## Suggested ~1-month schedule

- **Week 1:** Phase 0 + Phase 1 (port + reproduce the anchor numbers — the critical gate).
- **Week 2:** Phase 2 + Phase 3 (UniEnt/+ and the full sweep + ablation grid).
- **Week 3:** Phase 4 + Phase 5 + Phase 6 (dynamics, geometry diagnostics, all assets).
- **Week 4:** Phase 7 (write, polish, AI statement, submit) — leave a buffer.

## Self-review notes

- **Spec coverage:** all 4 claims have tasks — diagnosis (1.5/5.1), lever-causal headline (3.1), benchmark (3.2), dynamics (4.1); report structure (7.1); verification anchors (1.6). Rome-5 correctly absent.
- **Open dependency:** exact hyperparameters (`λ`, `K`, model id, SVHN-C construction) are confirmed in Task 0.2 (`CODEMAP.md`) and the Global Constraints are reconciled at the refinement gate before coding.
- **Risk:** if NOVA doesn't beat UniEnt+ on every corruption, that's acceptable — the ablation (3.1) carries the headline regardless.
