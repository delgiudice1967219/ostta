# CODEMAP — Reference config extracted from ProtoAbsorb (NOVA-TTA / GOSTTA)

Single source of truth for the exact hyperparameters and protocol of the reference
re-implementation. Phase 1 of our re-implementation copies values from this file.

> **Source of the facts.** The public repo `github.com/LeonardoSani/ProtoAbsorb` was
> **not reachable** over the web at extraction time (see "Access note" at the bottom).
> All values below were extracted **read-only** from the project's permitted external
> clone at `/leonardo_work/IscrC_AIM/ProtoAbsorb` (outside our project tree). No git
> commands were run; files were read verbatim. Line numbers are from that clone and
> match the repo's tracked source.
>
> **Naming.** The repo's internal project name is **GOSTTA** ("Geometry of Open-Set
> Test-Time Adaptation"). The paper's method **NOVA-TTA** is implemented as the method
> codenamed **`cassano`** (config `configs/cassano.yaml`, module `src/tta/cassano.py`,
> results under `results/cassano/...`). Throughout, "NOVA-TTA = cassano".
>
> Paths below are relative to the clone root `/leonardo_work/IscrC_AIM/ProtoAbsorb/`.

---

## 0. Canonical branch reconciliation (origin/main) — controller-verified

**The canonical, up-to-date branch is `origin/main`** (HEAD `f6df213`, 2026-06-21), confirmed with the user. §1–§4 below were originally read from the local clone's **`fresh-start`** branch (HEAD Jun 5, dirty working tree). After fetching `origin`, all **load-bearing values were re-verified identical on `origin/main`**:

- `Hendrycks2020AugMix_WRN`, cifar10, corruptions (`configs/model.yaml`)
- Adam **lr=1e-3**; **λ=0.03**; **warmup_K=10 linear** (on LR); **score=maxcos**; GMM 2-comp **pool**, reg_covar 1e-6, id=high_mean; id_term entropy, ood_term l1_norm (`configs/nova-tta.yaml`)
- **N=200, T=80**, open_set true (⇒ α=0.5, N//2 OOD), csood **svhn_c** (`configs/stream.yaml`); tent lr 1e-3 (`configs/tent.yaml`)

**Naming on main differs from fresh-start:** method config = **`configs/nova-tta.yaml`**, module = **`src/tta/nova_tta.py`** (were `cassano.*`). **main is leaner:** no `docs/` (theory.md/implementation.md live only on other branches). Read reference files read-only via **`git show origin/main:<path>`** — NOT the dirty `fresh-start` working tree. Other remote branches (`accv`, `reframe`, `old`, `copilot/...`) — ignore unless asked.

---

## 1. Repo overview

- **Default branch:** UNKNOWN over the web (repo URL 404s anonymously). The local clone's
  working tree was read directly; latest tracked source dates 2026-06 (Rome-32 work) with
  the open-set pipeline dated 2026-06-07. Treat the clone as the canonical reference.
- **Top-level layout (relevant parts):**

```
configs/        YAML run parameters (model, stream, tent, cassano, diagnostic, sweep)
src/
  model.py            RobustBench model load; feature/logit extraction; frozen head access
  bn_affine.py        BN affine (γ,β) extract/inject/save/load + evaluate_diagnostic_stream (Phase-2 primitive)
  centroids.py        source class centroids μ_c^(0) from original weights on clean CIFAR-10
  device.py           device picker
  data/
    cifar10.py        clean CIFAR-10 test loader ([0,1], CHW)
    cifar10c.py       CIFAR-10-C loader via RobustBench (csID)
    svhnc.py          SVHN test + imagecorruptions → svhn_c (csOOD); seeded + disk-cached
    rome32*.py        Rome-32 csOOD source (EXCLUDED from our project — noted only)
    pools.py          DataPools: disjoint adapt/diagnostic split by seed
    stream.py         build_stream: frozen T-batch stream, sequential non-repeating
  tta/
    tent.py           official TENT (DequanWang/tent), BN-affine entropy min — unchanged
    cassano.py        NOVA-TTA: GMM soft-label loss = P_ID·entropy + P_OOD·λ·L1(feat)
  metrics/
    ood_scores.py     energy_score (=-T·logsumexp), max_logit, max_softmax
    ood_metrics.py    auroc, fpr_at_tpr(95), oscr, h_score
    geometry.py       feature_norms (L2/L1), cosine/maxcos to weights, centroid_distances, radial split
  viz/                matplotlib plotting per experiment (exp1/2/3, maxcos_dist, common style)
scripts/
  phase1_adapt.py     Phase-1 driver: run a method on one stream, save θ_t checkpoints   ← MAIN
  reproduce_tent.py   closed-set TENT reproduction (published protocol, mean err ≈ 11.2%)
  exp1_auroc.py       Phase-2: AUROC (energy) + csID accuracy trajectory → results.json
  exp2_geometry.py    Phase-2: geometry diagnostics trajectory → results.json
  exp3_layerwise.py   Phase-2: layer-wise BN affine drift (no forward) → results.json
  maxcos_dist.py      maxcos score distribution csID vs csOOD at θ_t
  sweep.py            run phase1_adapt over the sweep.yaml grid
docs/                 theory.md, implementation.md, research.md (superseded direction), reviews
checkpoints/ results/ figures/   gitignored outputs (per stream × experiment)
```

- **Methods that actually exist:** `tent`, `bn_adapt` (forward-only, one line in driver),
  `cassano` (= NOVA-TTA). **UniEnt / ROSETTA are NOT implemented** — referenced in docs only
  (see §2 and §4).

---

## 2. Exact values table

Every value with its source `path:line` and the verbatim line it came from.

### 2.1 Backbone / model loading

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| RobustBench model id | `Hendrycks2020AugMix_WRN` | `configs/model.yaml:1` | `robustbench_name:    Hendrycks2020AugMix_WRN` |
| dataset | `cifar10` | `configs/model.yaml:2` | `robustbench_dataset: cifar10` |
| threat_model | `corruptions` | `configs/model.yaml:3` | `robustbench_threat:  corruptions` |
| Architecture | WideResNet-40-2, AugMix+JSD | `README.md:51` | `WideResNet-40-2, pretrained with AugMix+JSD on CIFAR-10 (`Hendrycks2020AugMix_WRN` via RobustBench).` |
| Loader call | RobustBench `load_model(...)` | `src/model.py:14-19` | `model = _rb_load_model(model_name=cfg["robustbench_name"], dataset=cfg["robustbench_dataset"], threat_model=cfg["robustbench_threat"], model_dir=data_dir)` |
| BN mode (always) | train mode, batch stats, no running stats | `src/model.py:20-25` | `model.train()` … `m.track_running_stats = False; m.running_mean = None; m.running_var = None` |
| feature dim **d** | **128** | `src/viz/exp3.py:9` | `bn1 (final, pre-AvgPool)       →  index   36     (128-ch,   embedding)` (also WRN-40-2: 64×k, k=2 ⇒ 128) |
| num classes **K** | **10** (CIFAR-10; logits [N,10]) | `src/bn_affine.py` docstring `implementation.md:220` | `logits_id = … → shape [2000, 10]` |
| feature = input to last Linear | yes (forward hook on last `nn.Linear`) | `src/model.py:36-44` | `linear_layers[-1].register_forward_hook(lambda _, inp, __: activations.update({"f": inp[0].detach()}))` |
| classifier head frozen during TTA | yes | `src/model.py:47-51`; `theory.md:25` | `def classifier_weights(model): … return linear_layers[-1].weight.detach().cpu()` ; `linear head — **frozen during TTA**` |
| Clean acc / mCE (reported) | ≈95.8% clean, ≈11.2% mCE @ sev5 | `README.md:52` | `Clean acc ≈ 95.8%, mean corruption error ≈ 11.2% on CIFAR-10-C severity 5.` |

### 2.2 Tent / adaptation loop (also the NOVA adapter's optimizer)

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Params adapted | BN affine γ,β only | `src/tta/tent.py:62-68` | `if isinstance(m, nn.BatchNorm2d): for np, p in m.named_parameters(): if np in ['weight', 'bias']: params.append(p)` |
| configure_model (BN-only grad) | requires_grad only on BN; rest frozen | `src/tta/tent.py:84-92` | `model.requires_grad_(False)` … `m.requires_grad_(True)` (per BN2d) |
| Optimizer | Adam | `configs/tent.yaml:1`; `configs/cassano.yaml:11` | `optimizer: adam` |
| Learning rate | **1.0e-3** | `configs/tent.yaml:2`; `configs/cassano.yaml:12` | `lr:        1.0e-3` |
| Optimizer construction | `Adam(params, lr=lr)` | `scripts/phase1_adapt.py:21-22,110,117` | `if name == "adam": return torch.optim.Adam(params, lr=lr)` |
| Steps per batch | 1 (one grad step per batch) | `scripts/phase1_adapt.py:111` | `tent_model = tent.Tent(model, optimizer, steps=1, episodic=False)` |
| SGD momentum (if SGD) | 0.9 (Adam is the default; unused) | `configs/cassano.yaml:13` | `momentum:  0.9             # used only when optimizer = sgd` |

### 2.3 NOVA-TTA loss (`cassano`)

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Loss form | `P_ID·H(logits) + P_OOD·λ·L1(feat)`, mean | `src/tta/cassano.py:55-57` | `id_term  = p_id  * softmax_entropy(logits); ood_term = p_ood * l1_weight * feature_l1(feat); return (id_term + ood_term).mean()` |
| **L1 feature-norm weight λ** | **0.03** | `configs/cassano.yaml:38` (default also `cassano.py:43,169`) | `l1_weight:      0.03       # scale on the OOD L1 term relative to entropy term` |
| Entropy term | softmax entropy on ID-soft samples | `configs/cassano.yaml:34`; `cassano.py:29-31` | `id_term:        entropy` ; `return -(logits.softmax(dim=-1) * logits.log_softmax(dim=-1)).sum(dim=-1)` |
| OOD term | feature **L1** norm | `configs/cassano.yaml:35`; `cassano.py:34-36` | `ood_term:       l1_norm` ; `return feat.abs().sum(dim=-1)` |
| Labelling | **soft** (per-sample p_ood ∈[0,1], detached) | `src/tta/cassano.py:52-53` | `p_ood = p_ood.detach().clamp(0.0, 1.0); p_id = 1.0 - p_ood` |
| **Warm-up K** | **10** steps (linear ramp) | `configs/cassano.yaml:28-29` | `warmup_K:        10        # steps to reach full lr` ; `warmup_shape:    linear` |
| Warm-up mechanism | scale lr by `ramp(t/K)`, t 1-indexed | `cassano.py:120-131`; `scripts/phase1_adapt.py:139-143` | `f = cassano.warmup_factor(t, …); for g in optimizer.param_groups: g["lr"] = lr * f` |
| Warm-up shapes available | linear (used) / exp / cosine | `src/tta/cassano.py:124-131` | `if shape == "linear": return x` |

### 2.4 OOD scoring

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Energy score | `-T·logsumexp(logits/T)`, T=1 | `src/metrics/ood_scores.py:5-7` | `return -temperature * torch.logsumexp(logits / temperature, dim=-1)` |
| AUROC uses energy (higher=ID) | `-energy_score(...)` for both pops | `scripts/exp1_auroc.py:63-65` | `scores_id  = -energy_score(logits_id); scores_ood = -energy_score(logits_ood); auroc_list.append(auroc(scores_id, scores_ood))` |
| Frozen max-cosine alignment score | max cosine of feature to any frozen class-weight row | `src/metrics/geometry.py:28-38` | `feat_norm = F.normalize(features, dim=-1); w_norm = F.normalize(weight_matrix, dim=-1); sims = feat_norm @ w_norm.T; return sims.max(dim=-1).values` |
| maxcos computed from FROZEN scorer | separate frozen-θ0 model, no grad | `src/tta/cassano.py:176-179`; `scripts/phase1_adapt.py:120-122` | `with torch.no_grad(): feat_s, _ = get_embeddings(scorer, x, device); maxcos = max_cosine_to_weights(feat_s, W_cpu)` ; scorer = `load_model(...); scorer.requires_grad_(False); W_cpu = classifier_weights(scorer)` |
| Other scores present (unused for AUROC) | max_logit, max_softmax | `src/metrics/ood_scores.py:10-17` | `def max_logit_score(...)`, `def max_softmax_score(...)` |

### 2.5 GMM / posterior (NOVA soft labelling)

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| GMM library | sklearn `GaussianMixture` | `src/tta/cassano.py:23,100-106` | `from sklearn.mixture import GaussianMixture` ; `gmm = GaussianMixture(n_components=self.components, reg_covar=…, warm_start=…, means_init=…)` |
| Components | 2 (ID vs OOD) | `configs/cassano.yaml:19` | `gmm_components:  2         # ID vs OOD` |
| Fit accumulation | **pool** (fit on ALL past scores) | `configs/cassano.yaml:20`; `cassano.py:86-93` | `gmm_accumulate:  pool` ; `self.history.append(batch); … return np.concatenate(self.history, axis=0)` |
| Input to GMM | frozen-scorer maxcos scores | `src/tta/cassano.py:178-180` | `maxcos = max_cosine_to_weights(feat_s, W_cpu); p_ood = gmm.update_and_posterior(maxcos)` |
| Fit cadence | refit every step on pooled data | `src/tta/cassano.py:95-107` | `def update_and_posterior(self, scores): … gmm.fit(data); self.gmm = gmm` |
| Posterior emitted | per-batch `predict_proba` on current batch | `src/tta/cassano.py:114-116` | `resp = gmm.predict_proba(batch); p_ood = resp[:, ood_idx]` |
| ID component identification | **higher-mean** Gaussian is ID | `configs/cassano.yaml:24`; `cassano.py:110-112` | `id_component:    high_mean` ; `id_idx = int(means.argmax()) if self.id_component == "high_mean" else int(means.argmin()); ood_idx = 1 - id_idx` |
| reg_covar | 1e-6 | `configs/cassano.yaml:23` | `gmm_reg_covar:   1.0e-6` |
| warm_start (EM) | false | `configs/cassano.yaml:22` | `gmm_warm_start:  false` |
| window (if accumulate=window) | 0 (unused) | `configs/cassano.yaml:21` | `gmm_window:      0` |

### 2.6 Open-set stream construction

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Batch size **N** | **200** | `configs/stream.yaml:4` | `N:            200` |
| OOD fraction **α** | **0.5** (balanced: n_ood=N//2, n_id=N//2) | `src/data/stream.py:62-63`; `implementation.md:75` | `n_ood = N // 2 if open_set else 0; n_id  = N - n_ood` ; table `True | N//2 | N//2` |
| Adaptation steps **T** | **80** | `configs/stream.yaml:5` | `T:            80` |
| csOOD source | `svhn_c` | `configs/stream.yaml:6` | `csood_source: svhn_c   # svhn_c | rome32` |
| Corruption (default) / severity | gaussian_noise / 5 | `configs/stream.yaml:1-2` | `corruption:   gaussian_noise` ; `severity:     5` |
| Seed | 0 (sweep: 0,1,2) | `configs/stream.yaml:7`; `configs/sweep.yaml:19` | `seed:         0` ; `seed:         [0, 1, 2]` |
| Zero-repeat sampling | pre-shuffle pool, slice sequentially; reshuffle on exhaustion | `src/data/stream.py:34-40,66-73` | `def _sequential_samples(...): … result.extend(rng.permutation(arr).tolist()) … return result[:total]` |
| Zero-repeat invariant | T·n_id = 80·100 = 8000 = adapt-pool size | `src/data/stream.py:59-61` | `With T=80, N=200, open_set=True: 80*100=8000 draws = pool size exactly (zero repeats).` |
| Stream RNG | `np.random.default_rng(seed)` | `src/data/stream.py:65` | `rng = np.random.default_rng(seed)` |
| Per-batch t indexing | t = 1..T (1-indexed) | `src/data/stream.py:70` | `for t in range(1, T + 1):` |
| **t=0 start = BN-adapt** | θ_0 saved before any step; bn_adapt = forward-only (BN batch stats), no grad | `scripts/phase1_adapt.py:104,148-150` | `save_ckpt(extract(model, t=0), out_dir / "theta_000.pt")` ; bn_adapt branch: `with torch.no_grad(): model(x_batch)` |

### 2.7 csOOD source = SVHN-C (corruption pipeline)

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Base data | torchvision `SVHN(split="test")` | `src/data/svhnc.py:33` | `dataset = SVHN(root=data_dir, split="test", download=True, transform=T.ToTensor())` |
| Corruption fn | `imagecorruptions.corrupt` (15 types, same names as CIFAR-10-C) | `src/data/svhnc.py:22,43` | `from imagecorruptions import corrupt` ; `c = corrupt(img_np, corruption_name=corruption, severity=severity)` |
| Corruption seed | fixed `_CACHE_SEED = 0` (global NumPy RNG, restored after) | `src/data/svhnc.py:24,37-48` | `_CACHE_SEED = 0` ; `np.random.seed(_CACHE_SEED) … np.random.set_state(rng_state)` |
| Determinism / cache | corrupted once per (corruption,severity), cached to disk, atomic publish | `src/data/svhnc.py:70-81` | `cache = _cache_path(...); if use_cache and cache.exists(): … torch.save(...); os.replace(tmp, cache)` |
| Output range | float [0,1], shape [N,3,32,32] | `src/data/svhnc.py:83` | `x = x_u8.float() / 255.0` |
| Compat shim | `_corruptions_compat` patch for NumPy2/skimage before import | `src/data/svhnc.py:21` | `from src.data import _corruptions_compat  # noqa` |

### 2.8 Eval / time-tracking pipeline

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| Eval set **D** | 2000 csID + 2000 csOOD, held-out | `configs/diagnostic.yaml:1-2` | `n_csid:  2000` ; `n_csood: 2000` |
| D fixed across all t (same seed) | yes (pool seed = stream seed) | `scripts/exp1_auroc.py:38-42`; `implementation.md:263-264` | `pools = DataPools(..., seed=meta["seed"])` ; `Pool seed = stream seed.` |
| Eval batch size | **200** (mixed: 100 ID + 100 OOD) | `src/bn_affine.py:45,64-65` | `batch_size: int = 200` ; `n_id  = batch_size // 2; n_ood = batch_size // 2` |
| Eval batches K | 20 (2000/100) | `implementation.md:199` | `Split into K=20 batches of 100 ID + 100 OOD each` |
| Eval weights | θ_t (post-update) for Phase-2 experiments | `implementation.md:155-157`; `scripts/exp1_auroc.py:56-58` | `Weights at evaluation: **θ_t** (post-update, saved after each step).` ; `for t in range(T + 1): ckpt = ckpt_dir / f"theta_{t:03d}.pt"` |
| Trajectory range | t = 0..T (T+1 points) | `scripts/exp1_auroc.py:56,69` | `for t in range(T + 1):` ; `return {"t": list(range(T + 1)), ...}` |
| Metric: AUROC (energy) | per-t AUROC over pooled 2000+2000 | `scripts/exp1_auroc.py:63-65` | (see §2.4) |
| Metric: csID accuracy | top-1 on D_csID | `scripts/exp1_auroc.py:61` | `acc_list.append((logits_id.argmax(dim=-1) == y_id).float().mean().item())` |
| OOD metrics available | AUROC, FPR@95, OSCR, H-score | `src/metrics/ood_metrics.py:7,14,24,56` | `def auroc(...)`, `def fpr_at_tpr(..., tpr=0.95)`, `def oscr(...)`, `def h_score(...)` |
| Geometry diagnostics | L2 & L1 norm + Δnorm; cos & maxcos; centroid dist; OOD confidence; pred-change | `scripts/exp2_geometry.py:85-107,136-189` | record keys `norm_id/ood`, `delta_norm`, `norm_l1_*`, `delta_norm_l1`, `cos_*`, `maxcos_*`, `dist_*`, `conf_ood`, `change_ood` |
| Centroids for dist | from clean CIFAR-10 (2000) with original weights | `scripts/exp2_geometry.py:69-73`; `src/centroids.py:9-29` | `x_clean, y_clean = load_cifar10_data(n_examples=2000, ...); centroids = compute_centroids(model, x_clean, y_clean, ...)` |
| Layer-wise drift | γ/β L2 drift + CV per layer over t (no forward) | `scripts/exp3_layerwise.py:33-45` | `gamma_drift[t, li] = float(np.linalg.norm(dg)); … cv_gamma[t, li] = float(dg.std() / (abs(dg.mean()) + 1e-8))` |
| **Wall-clock / latency timing** | **NOT FOUND** (no time/perf-counter tracking in any script) | — | (our time-tracking is a new requirement, not in the reference) |

### 2.9 UniEnt / UniEnt+

| Item | Value | Source `path:line` | Verbatim |
|---|---|---|---|
| UniEnt implementation | **NOT FOUND** (no `src/tta/unient.py`; not implemented) | `implementation.md:356` | `add src/tta/fix.py, src/tta/unient.py, src/tta/rosetta.py` (listed as a *future* Path-A step) |
| UniEnt reference (upstream) | `github.com/gaozhengqing/UniEnt`, CVPR 2024, arXiv:2404.06065 | `theory.md:147`; `docs/theory.md:469` | `**UniEnt / UniEnt+** (`github.com/gaozhengqing/UniEnt`): energy GMM split; entropy min csID, entropy max csOOD.` |
| UniEnt described mechanism | energy-based 2-Gaussian GMM split; entropy min on pseudo-ID, entropy **max** on pseudo-OOD | `docs/research.md:569-571` | `Gao et al. (UniEnt/UniEnt+ …) propose a unified entropy objective that applies entropy minimization to pseudo-ID samples and entropy maximization to pseudo-OOD samples` |
| Plot color reserved | `unient` color in viz palette | `src/viz/common.py:8` | `"unient":   "#6A1B9A",` |

---

## 3. Plan reconciliation table

For each value our plan currently ASSUMES, mark CONFIRMED / DIFFERENT / NOT FOUND.
(Values we flagged as unknown — LR, warm-up K, λ — are filled in here.)

| Plan-assumed value | Status | Reference value (source) |
|---|---|---|
| model id `Hendrycks2020AugMix_WRN` | **CONFIRMED** | `configs/model.yaml:1` |
| d = 128 | **CONFIRMED** | `src/viz/exp3.py:9` (and WRN-40-2 = 64×2) |
| K = 10 | **CONFIRMED** | CIFAR-10; logits [N,10] (`implementation.md:220`) |
| N = 200 | **CONFIRMED** | `configs/stream.yaml:4` |
| α = 0.5 (SVHN-C) | **CONFIRMED** | `src/data/stream.py:62-63` (n_ood=N//2) |
| T = 80 | **CONFIRMED** | `configs/stream.yaml:5` |
| BN-affine-only adaptation | **CONFIRMED** | `src/tta/tent.py:62-68`, `src/tta/cassano.py:135-145` |
| energy score `-logsumexp` | **CONFIRMED** | `src/metrics/ood_scores.py:5-7` |
| frozen max-cosine score | **CONFIRMED** | `src/metrics/geometry.py:28-38`; scorer frozen `phase1_adapt.py:120-122` |
| 2-component GMM | **CONFIRMED** | `configs/cassano.yaml:19` |
| NOVA GMM = pooled | **CONFIRMED** | `configs/cassano.yaml:20` (`gmm_accumulate: pool`) |
| UniEnt GMM = per-batch | **NOT FOUND** in reference | UniEnt unimplemented (our design choice; reference has no UniEnt). NOVA itself emits a per-batch posterior but **fits** on the pool. |
| BN-adapt as t=0 start | **CONFIRMED** | `phase1_adapt.py:104` (θ_0 saved pre-step); bn_adapt = forward-only `:148-150` |
| **LR** (was unknown) | **FOUND = 1.0e-3 (Adam)** | `configs/tent.yaml:2`, `configs/cassano.yaml:12` |
| **warm-up K** (was unknown) | **FOUND = 10 (linear ramp on LR)** | `configs/cassano.yaml:28-29` |
| **λ (L1 weight)** (was unknown) | **FOUND = 0.03** | `configs/cassano.yaml:38` |

**Net:** every plan assumption is CONFIRMED except (a) the UniEnt per-batch-GMM choice,
which has no reference counterpart because UniEnt is not implemented in ProtoAbsorb, and
(b) wall-clock time-tracking, which the reference does not do. The three previously-unknown
values (LR, K, λ) are now pinned: **LR=1e-3, K=10 (linear), λ=0.03**.

---

## 4. Open questions (for the controller to resolve)

1. **Warm-up semantics differ from a typical "loss warm-up".** In the reference, `warmup_K`
   ramps the **learning rate** (`lr *= ramp(t/K)`), not the loss composition — the L1/entropy
   split is active from t=1. If our plan assumed a *loss* warm-up (e.g. entropy-only for the
   first K steps), reconcile: the reference warms the **optimizer LR** linearly over K=10 steps.

2. **GMM is "pooled-fit, per-batch-posterior".** NOVA fits the 2-Gaussian GMM on *all past
   maxcos scores* (`accumulate=pool`) and then calls `predict_proba` on the *current* batch
   for the soft labels. So "pooled GMM" (our NOVA assumption) is correct for the **fit**, but
   the emitted posterior is per-batch. Our planned UniEnt "per-batch GMM" has no reference
   (UniEnt unimplemented) — we will define it ourselves; decide whether per-batch means
   per-batch *fit* or per-batch *posterior on a pooled fit*.

3. **UniEnt must be ported from upstream, not from ProtoAbsorb.** ProtoAbsorb has no UniEnt
   code — only a doc reference to `github.com/gaozhengqing/UniEnt` (CVPR 2024, arXiv:2404.06065:
   energy-GMM split, entropy-min ID / entropy-**max** OOD). Note: NOVA uses **maxcos** for its
   GMM and an **L1-norm** OOD term, whereas UniEnt uses **energy** for its GMM and **entropy-max**
   for OOD — these are different mechanisms; do not conflate them when implementing.

4. **AUROC uses energy only.** The reference's headline OOD metric is AUROC of the energy
   score (`-energy`); maxcos is used as the GMM *input* and as a geometry *diagnostic*, never
   as the AUROC score. Confirm our eval uses energy-AUROC as the primary metric (FPR95/OSCR/
   H-score are implemented and available as secondary).

5. **Two model "tracks" in the repo — use the open-set one.** `configs/model.yaml` +
   `phase1_adapt.py` (the open-set / NOVA pipeline we care about) use `Hendrycks2020AugMix_WRN`
   (WRN-40-2). A *separate* legacy "TENT-replication" track under
   `experiments/tent_replication/` references a pycls **R-26** backbone for byte-for-byte TENT
   reproduction (`docs/tent_replication/comparison_proto_absorb_vs_paper.md`). Our reproduction
   target is the **WRN-40-2 open-set** track; ignore the R-26 replication track.

6. **`docs/research.md` describes a SUPERSEDED direction.** That file reframes the project as a
   "paired contamination protocol" (id_only vs mixed) using ResNet-18/ViT/ResNet-50 and α∈{0.9..0.25}.
   This is a *later pivot* away from the geometric NOVA-TTA story. For reproducing NOVA-TTA, trust
   `theory.md` + `implementation.md` + `configs/*` + `src/tta/cassano.py`, **not** `research.md`.

7. **Time-tracking is net-new.** No wall-clock/latency instrumentation exists in the reference.
   Our "timing + insight quality co-equal" requirement must be built fresh in our re-implementation.

---

## Access note (web vs. clone)

The brief's primary instruction was to read `github.com/LeonardoSani/ProtoAbsorb` over the web.
That URL was **inaccessible** at extraction time:

- `https://api.github.com/repos/LeonardoSani/ProtoAbsorb` → **HTTP 404**
- `https://github.com/LeonardoSani/ProtoAbsorb` (HTML) → **HTTP 404**
- `https://raw.githubusercontent.com/LeonardoSani/ProtoAbsorb/{main,master}/README.md` → **HTTP 404**
- `https://api.github.com/users/LeonardoSani/repos` → 200, but lists only `LAAB`,
  `Pokemon-Battle-Prediction`, `SolarVAE` (no ProtoAbsorb)
- GitHub repo search for `ProtoAbsorb` (name/desc/readme) → **0 results**; web search → no match

The repo is therefore not public under that exact owner/name (renamed, made private, or moved).
The brief's plan-file explicitly permits an alternative: *"or from a clone kept outside the
project dir."* Such a clone exists at `/leonardo_work/IscrC_AIM/ProtoAbsorb` (outside our project
tree). All facts above were extracted from it **read-only, no git commands** — satisfying the
read-only / git-free constraint. If a fresh upstream URL is later provided, re-verify the handful
of values that come from `configs/*` (LR, K, λ, N, T, α) against it.
