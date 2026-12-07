# UniEnt (Gao et al., CVPR 2024) — Faithful Continual Open-Set TTA Protocol Spec

**Source:** `github.com/gaozhengqing/UniEnt` (branch `master`), the `cifar/` directory.
**Files read verbatim via WebFetch of raw URLs:** `cifar/main.py`, `cifar/data.py`, `cifar/run.sh`, `cifar/ostta.py`, `cifar/tent.py`.
**Date extracted:** 2026-06-28. All code quotes below are VERBATIM from those files. Anything not present in the code is explicitly marked **UNKNOWN**.

> Terminology note: in the UniEnt repo, "csID" = covariate-shifted in-distribution = CIFAR-10-C (or CIFAR-100-C). "csOOD" = covariate-shifted OOD = SVHN-C (SVHN under the same corruption). Their `--adaptation ostta` + `--criterion ent_ind_ood` is "UniEnt"; `--criterion ent_unf` is "UniEnt+". Plain `tent`/`eata` are the baselines.

---

## 1. Continual loop — corruption sequencing, reset, order, severities

### 1a. The 15 corruptions and the single severity (`main.py`)

```python
args.type = ["gaussian_noise", "shot_noise", "impulse_noise",
             "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
             "snow", "frost", "fog", "brightness", "contrast",
             "elastic_transform", "pixelate", "jpeg_compression"]
args.severity = [5]
```

- **Order:** exactly the 15 corruptions in the fixed list above, in that order. This is the standard "continual TTA" corruption order (gaussian_noise → ... → jpeg_compression).
- **Severities:** **only severity 5.** `args.severity = [5]` is a single-element list; the outer `for severity in args.severity` loop runs exactly once. There is **no** sweep over severities 1–5.

### 1b. Continual = NO reset between corruptions (`main.py`, `evaluate()`)

The adaptation wrapper (`model`) is constructed ONCE, before the corruption loop:

```python
    elif args.adaptation == "ostta":
        base_model = ostta.configure_model(base_model)
        params, param_names = ostta.collect_params(base_model)
        optimizer = setup_optimizer(params)
        model = ostta.OSTTA(base_model, optimizer,
                            steps=args.steps,
                            episodic=args.episodic,
                            alpha=args.alpha,
                            criterion=args.criterion)
    # evaluate on each severity and type of corruption in turn
    for i in range(args.rounds):
        ...
        for severity in args.severity:
            for corruption_type in args.type:
                # continual adaptation for all corruption
                logger.info("not resetting model")
                x_ind, y_ind = eval(f"load_{args.dataset}c")(args.num_ex,
                                                             severity, args.data_dir, False,
                                                             [corruption_type])
                x_ood, _ = load_svhn_c(args.num_ex, severity, args.data_dir, False, [corruption_type])
                x_ind, y_ind, x_ood = x_ind.cuda(), y_ind.cuda(), x_ood.cuda()
                acc, (auc, fpr), oscr_ = get_results(model, x_ind, y_ind, x_ood, args.batch_size)
```

- The comment `# continual adaptation for all corruption` and the explicit log line `logger.info("not resetting model")` confirm: **the model is NOT reset between corruptions.** Adapted BN params (and the never-reset BN batch stats) carry over from one corruption to the next — true continual adaptation.
- `--episodic` is **off** by default (`action="store_true"`, default False; `run.sh` never passes it). With `episodic=False`, `OSTTA.forward`/`Tent.forward` do **not** call `self.reset()`. (The `reset()` machinery exists only for the episodic variant.)
- `args.rounds` defaults to `1` (`run.sh` never overrides it), so the entire 15-corruption stream is traversed **once**. (`--rounds` would repeat the whole continual stream; with the default it runs a single round.)

---

## 2. Open-set stream construction (`data.py` + `get_results` in `main.py`)

### 2a. How many csID / csOOD samples are loaded per corruption

In `evaluate()` (above), for each corruption:
- `x_ind, y_ind = load_cifar10c(args.num_ex, severity, data_dir, False, [corruption_type])` → CIFAR-10-C for that one corruption at severity 5.
- `x_ood, _ = load_svhn_c(args.num_ex, severity, data_dir, False, [corruption_type])` → SVHN-C for the same corruption at severity 5.
- `args.num_ex` default = **10000** (`parser.add_argument("--num_ex", default=10000, type=int)`). `run.sh` never overrides it.

So per corruption: **10000 csID + 10000 csOOD**.

The 4th positional arg to both loaders is `shuffle=False`:
- `load_cifar10c`/`load_cifar100c` come from `robustbench.data`; here called with `shuffle=False`.
- `load_svhn_c(n_examples, severity, data_dir, shuffle=False, corruptions=[corruption_type])`. With a single corruption and `shuffle=False`, the SVHN-C loader (`data.py`) returns the first `n_examples` images of that corruption at the given severity, in dataset order:

```python
def load_svhn_c(
    n_examples: int,
    severity: int = 5,
    data_dir: str = './data',
    shuffle: bool = False,
    corruptions: Sequence[str] = CORRUPTIONS,
    _: Callable = PREPROCESSINGS[None]
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert 1 <= severity <= 5
    n_total_svhn = 26032
    ...
    for corruption in corruptions:
        corruption_file_path = data_root_dir / (corruption + '.npy')
        images_all = np.load(corruption_file_path)
        images = images_all[(severity - 1) * n_total_svhn:severity *
                            n_total_svhn]
        n_img = int(np.ceil(n_examples / n_pert))
        x_test_list.append(images[:n_img])
        y_test_list.append(labels[:n_img])
    x_test, y_test = np.concatenate(x_test_list), np.concatenate(y_test_list)
    if shuffle:
        rand_idx = np.random.permutation(np.arange(len(x_test)))
        x_test, y_test = x_test[rand_idx], y_test[rand_idx]
    ...
    x_test = torch.tensor(x_test)[:n_examples]
    y_test = torch.tensor(y_test)[:n_examples]
    return x_test, y_test
```

With `corruptions=[corruption_type]` (length 1), `n_pert=1`, so `n_img = ceil(10000/1) = 10000`, and the loader returns the first 10000 SVHN-C images for that corruption/severity-5 block, **unshuffled**. (Note: SVHN has 26032 test images so 10000 ≤ available; no padding/duplication occurs in this single-corruption call.)

### 2b. How each mini-batch is built — ratio, batch size, interleave vs concat (`get_results`)

```python
def get_results(model, x_ind, y_ind, x_ood, batch_size=100, device=None):
    ...
    n_batches = math.ceil(x_ind.shape[0] / batch_size)
    with torch.no_grad():
        for counter in range(n_batches):
            x_ind_curr = x_ind[counter * batch_size:(counter + 1) * batch_size].to(device)
            y_ind_curr = y_ind[counter * batch_size:(counter + 1) * batch_size].to(device)
            x_ood_curr = x_ood[counter * batch_size:(counter + 1) * batch_size].to(device)
            x_curr = torch.cat((x_ind_curr, x_ood_curr), dim=0)
            output = model(x_curr)
```

- **Batch size:** `args.batch_size` default = **100** (`parser.add_argument("--batch_size", default=100)`; never overridden in `run.sh`). But note the **forward batch the model actually sees is 200**: 100 csID concatenated with 100 csOOD.
- **csID:csOOD ratio per batch = 1:1 (100:100), FIXED.** Because `x_ind` and `x_ood` each have 10000 samples and are sliced with the same `counter*batch_size` window, every batch has exactly 100 csID + 100 csOOD.
- **`--alpha` is NOT a stream ratio.** Despite the name, `args.alpha` (e.g. `[1.0]`, `[0.5]`, `[0.2]`, `[0.1]` in `run.sh`) is a **loss-weight** vector passed into the entropy objective (`alpha[0]` weights the marginal/diversity term `softmax_mean_entropy`; `alpha[1]` weights the OOD-entropy-maximization term in `ent_ind_ood`/`ent_unf`). It does **not** change how many csOOD per batch. The open-set mixing ratio is hard-coded 1:1 by the equal-window slicing.
- **Concatenation, not interleaving:** `x_curr = cat((x_ind_curr, x_ood_curr))` → first 100 rows are csID, last 100 are csOOD, in that block order. (Order within the BN batch is irrelevant to BN statistics, but it determines the index slicing used for metrics; see §4.)
- **Shuffling / seeding:** Streams are **NOT shuffled** (`shuffle=False` passed to both loaders). The global seed is set once: `set_random_seed(args.rng_seed)` with `--rng_seed` default `1`. So csID and csOOD are presented in their fixed dataset order; the batch composition is deterministic given the seed. **No per-batch random pairing.** (Note: the OSTTA/Tent GMM step uses `sklearn.mixture.GaussianMixture` whose default RNG is not seeded by `set_random_seed`; minor nondeterminism source — see §8.)
- **Batches per corruption:** `n_batches = ceil(10000 / 100) = 100` batches per corruption (model sees 200 images each) → **1500 batches over the full 15-corruption continual stream.**
- **Single online pass:** Each sample is seen **exactly once** (one pass over the 100 batches per corruption; `rounds=1`). No epochs / no revisiting within a corruption. (`--rounds > 1` would replay the whole stream, but default is 1.)

---

## 3. Adaptation — steps, predict/adapt order, params, optimizer, LR

### 3a. Steps per batch and the predict/adapt coupling (`ostta.py` / `tent.py`)

```python
    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            outputs = forward_and_adapt(x, self.model0, self.model, self.optimizer, self.alpha, self.criterion)
        return outputs
```

- **Steps per batch:** `self.steps = args.steps`, and `--steps` default = **1** (`run.sh` never overrides). So **1 gradient step per batch** (per the 200-image batch).
- **Order = adapt-and-predict in one forward.** `forward_and_adapt` does a forward pass, computes the entropy loss, `loss.backward(); optimizer.step(); optimizer.zero_grad()`, and **returns the same `outputs`** (the logits from the forward pass taken *before* this step's update). Those returned `outputs` are what `get_results` uses for both the accuracy prediction and the energy score. So for `steps=1`: the predictions/scores are computed on the pre-update params of *that* batch, but the model has already been adapted by all *previous* batches (continual). It is effectively **"predict-with-current-θ, then update θ for the next batch"** — predictions are NOT recomputed after the step. (For `steps>1` the returned `outputs` would be from the last inner iteration's pre-step forward; not relevant here since steps=1.)

`forward_and_adapt` (OSTTA, the UniEnt method) verbatim:

```python
@torch.enable_grad()
def forward_and_adapt(x, model0, model, optimizer, alpha, criterion):
    # forward
    outputs0 = model0(x)
    outputs0 = outputs0.softmax(1)
    values0, indices0 = outputs0.max(1)
    outputs = model(x)
    outputs_ = outputs.softmax(1)
    values = outputs_[torch.arange(outputs0.size(0)), indices0]
    if criterion != "ent":
        model1 = deepcopy(model0)
        model1.fc = nn.Identity()
        cos_sim = F.cosine_similarity(model1(x).unsqueeze(1), model.fc.weight, dim=2)
        max_cos_sim, _ = cos_sim.max(1)
        min_value = max_cos_sim.min()
        max_value = max_cos_sim.max()
        max_cos_sim = (max_cos_sim - min_value) / (max_value - min_value)
        os = 1 - max_cos_sim
        gm = GaussianMixture(n_components=2).fit(os.detach().cpu().numpy().reshape(-1, 1))
        if criterion != "ent_unf":
            filter_ids = gm.predict(os.detach().cpu().numpy().reshape(-1, 1))
            filter_ids = filter_ids if gm.means_[0, 0] < gm.means_[1, 0] else 1 - filter_ids
        else:
            weight = gm.predict_proba(os.detach().cpu().numpy().reshape(-1, 1))
            weight = weight if gm.means_[0, 0] < gm.means_[1, 0] else 1 - weight
    # adapt
    entropys = softmax_entropy(outputs)
    if criterion != "ent":
        if criterion != "ent_unf":
            entropys_ind = entropys[filter_ids == 0]
            loss = entropys_ind[values[filter_ids == 0] >= values0[filter_ids == 0]].mean(0)
        else:
            entropys_ind = entropys.mul(torch.from_numpy(weight[:, 0]).to(entropys.device))
            loss = entropys_ind[values >= values0].mean(0)
        if criterion != "ent_ind":
            if criterion != "ent_unf":
                entropys_ood = entropys[filter_ids == 1]
            else:
                entropys_ood = entropys.mul(torch.from_numpy(weight[:, 1]).to(entropys.device))
            loss -= alpha[1] * entropys_ood.mean(0)
    else:
        loss = entropys[values >= values0].mean(0)
    loss -= alpha[0] * softmax_mean_entropy(outputs)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return outputs
```

Key points of the UniEnt objective (`criterion="ent_ind_ood"`):
- A **frozen source copy** `model0` is kept (`self.model0 = deepcopy(self.model)`) and used to (i) compute reliability gating `values >= values0` and (ii) build the GMM-based csID/csOOD split over the in-batch open-set score `os = 1 - normalized max cosine-sim between source features and classifier weights`.
- The batch is **split by an unsupervised 2-component GMM** into pseudo-ID (`filter_ids==0`) and pseudo-OOD (`filter_ids==1`). The method **does NOT use the ground-truth is_ood labels** during adaptation — it infers them. (Confirmed in §5.)
- Loss = (entropy-minimize on pseudo-ID samples whose confidence didn't drop) − `alpha[1]`·(entropy-maximize on pseudo-OOD) − `alpha[0]`·(batch marginal entropy / diversity term).

### 3b. Params updated, optimizer, LR (`collect_params`, `configure_model`, `setup_optimizer`)

```python
def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  # weight is scale, bias is shift
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names
```

```python
def configure_model(model):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model
```

- **Params updated:** ONLY the affine `weight` (scale) and `bias` (shift) of every `BatchNorm2d`. Everything else is frozen. This is the standard Tent parameterization.
- **BN statistics:** `track_running_stats = False`, `running_mean/var = None` → BN always uses the **current (200-image) batch statistics** in both train/eval. Running stats are never accumulated, so they don't "carry over"; what carries over continually is the learned BN affine params.

```python
def setup_optimizer(params):
    if args.method == "Adam":
        return optim.Adam(params, lr=args.lr)
    elif args.method == "SGD":
        return optim.SGD(params, args.lr, momentum=args.momentum)
```

- **Optimizer:** `--method` default = **Adam** (`run.sh` never overrides). **LR = `--lr` default `1e-3`.** (`--momentum 0.9` only applies if SGD.) The optimizer is created ONCE before the corruption loop and **never reset** (continual; its momentum buffers also persist across corruptions).

---

## 4. Evaluation — exactly how Acc, AUROC, FPR@TPR95, OSCR are computed

All four metrics are computed **inside `get_results`, on the SAME batches that were just streamed/adapted-on**, accumulated across the 100 batches of **one corruption**, and returned per-corruption. There is **NO separate held-out set.** Per-corruption values are then averaged across the 15 corruptions by `AverageMeter` in `evaluate()`.

```python
            output = model(x_curr)
            max_logit, pred_ = output.max(1)
            energy = output.logsumexp(1)
            prob = output.softmax(1)
            max_prob, pred_ = prob.max(1)

            acc += (pred_[:x_ind_curr.shape[0]] == y_ind_curr).float().sum()

            y_true = torch.cat((y_true, torch.cat((torch.ones(x_ind_curr.shape[0]), torch.zeros(x_ood_curr.shape[0])), dim=0)), dim=0)
            y_score = torch.cat((y_score, energy.cpu()), dim=0)
            score_ind = torch.cat((score_ind, energy[:x_ind_curr.shape[0]].cpu()), dim=0)
            score_ood = torch.cat((score_ood, energy[x_ood_curr.shape[0]:].cpu()), dim=0)
            pred = torch.cat((pred, pred_[:x_ind_curr.shape[0]].cpu()), dim=0)

    return acc.item() / x_ind.shape[0], get_ood_metrics(y_true.numpy(), y_score.numpy()), \
           get_oscr(score_ind.numpy(), score_ood.numpy(), pred.numpy(), y_ind.cpu().numpy())
```

- **Which samples:** the streamed + adapted-on samples themselves (the same 200-image batches). Predictions/scores are accumulated over **all 100 batches of the current corruption**, then scored once **per corruption**. NOT scored per-batch; NOT a global single score over all corruptions (each corruption gets its own AUROC/Acc/etc., then averaged).
- **The score for OOD detection is ENERGY**, not MSP: `energy = output.logsumexp(1)`. (MSP `max_prob` is computed but only `pred_` from it is reused; `max_prob`/`max_logit` are unused for scoring.) Energy = `logsumexp` of the (adapted) logits.

### 4a. Accuracy

```python
acc += (pred_[:x_ind_curr.shape[0]] == y_ind_curr).float().sum()
...
return acc.item() / x_ind.shape[0], ...
```

- **Accuracy is over csID ONLY** (`pred_[:100]` = predictions on the csID half, compared to `y_ind_curr`; divided by `x_ind.shape[0]` = 10000). csOOD samples are excluded from accuracy. `pred_` here is the argmax of softmax (== argmax of logits). `evaluate()` reports `err = 1 - acc`.

### 4b. AUROC and FPR@TPR95 (`get_ood_metrics`)

```python
def get_ood_metrics(y_true, y_score):
    auroc = metrics.roc_auc_score(y_true, y_score)
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score)
    return auroc, float(interpolate.interp1d(tpr, fpr)(0.95))
```

- `y_true = 1` for csID, `= 0` for csOOD (the `torch.ones(...)`/`torch.zeros(...)` concat above). `y_score = energy`.
- **AUROC is computed with csID as the POSITIVE class and higher energy ⇒ more ID.** (This is the *opposite* of the common convention "OOD = positive, OOD has higher score." Here higher energy is treated as ID-ness. With this sign convention AUROC near 1.0 means ID samples reliably get higher energy than OOD; a faithful reimplementation must match this sign or it will report `1 - AUROC`.)
- **FPR@TPR95:** `interp1d(tpr, fpr)(0.95)` — interpolate the FPR at the threshold where TPR (= true-positive rate on the ID-positive ROC) reaches 0.95. So it is **FPR at 95% TPR on the ID-as-positive ROC** (i.e. fraction of OOD that score above the threshold admitting 95% of ID). Lower is better.

### 4c. OSCR (`get_oscr`)

```python
def get_oscr(score_ind, score_ood, pred, y_ind):
    score = np.concatenate((score_ind, score_ood), axis=0)
    def get_fpr(t):
        return (score_ood >= t).sum() / len(score_ood)
    def get_ccr(t):
        return ((score_ind > t) & (pred == y_ind)).sum() / len(score_ind)
    fpr = [0.0]; ccr = [0.0]
    for s in -np.sort(-score):
        fpr.append(get_fpr(s))
        ccr.append(get_ccr(s))
    fpr.append(1.0); ccr.append(1.0)
    roc = sorted(zip(fpr, ccr), reverse=True)
    oscr = 0.0
    for i in range(len(score)):
        oscr += (roc[i][0] - roc[i + 1][0]) * (roc[i][1] + roc[i + 1][1]) / 2.0
    return oscr
```

- Standard OSCR: sweep threshold `t` over all (sorted) energy scores; **CCR** = fraction of csID that are *both* above threshold AND correctly classified; **FPR** = fraction of csOOD above threshold; integrate CCR over FPR (area). Uses energy as the score and the csID classification correctness `pred == y_ind`. Computed per corruption from the accumulated `score_ind`/`score_ood`/`pred`.
  - (Minor: `score_ind` uses strict `>`, `score_ood` uses `>=`; cosmetic asymmetry, immaterial with continuous scores.)

### 4d. Index-slicing detail (csID first, csOOD second)

Because `x_curr = cat((x_ind_curr, x_ood_curr))` with each half = 100:
- `energy[:x_ind_curr.shape[0]]` = `energy[:100]` = csID scores ✓
- `energy[x_ood_curr.shape[0]:]` = `energy[100:]` = csOOD scores ✓ (works only because both halves are size 100; relies on the 1:1 batch ratio and the ind-then-ood concat order).

---

## 5. Does adaptation see is_ood? Does eval use ground-truth is_ood? — CONFIRMED

- **Adaptation does NOT see is_ood labels.** `forward_and_adapt` receives only `x` (the mixed 200-image tensor). It must **infer** the ID/OOD split itself via the unsupervised GMM over the cosine-similarity open-set score (`filter_ids = gm.predict(...)` / `weight = gm.predict_proba(...)`). No ground-truth `is_ood` is ever passed into the model/loss. (The reliability gate `values >= values0` is also self-supervised, comparing adapted vs frozen-source confidence.) CONFIRMED.
- **Evaluation DOES use ground-truth is_ood.** In `get_results`, the labels are assigned by construction: `y_true = cat((ones(n_ind), zeros(n_ood)))`, and `score_ind`/`score_ood` are split using the *known* fact that the first 100 of each batch are csID and the last 100 are csOOD. So AUROC/FPR/OSCR are all scored against ground-truth ID/OOD membership. CONFIRMED.

---

## 6. Backbone / batch size / severity / csOOD source confirmations

- **Backbone (csID = CIFAR-10):** `--arch` default `"Hendrycks2020AugMix_WRN"` (a RobustBench WideResNet AugMix-trained model), loaded via `load_model(args.arch, args.ckpt_dir, args.dataset, ThreatModel.corruptions)`. `run.sh` never overrides `--arch`, so default WRN-AugMix is used for both cifar10 and cifar100. (Choices also include `"Standard"` and `"Hendrycks2020AugMix_ResNeXt"`.)
- **Batch size:** `--batch_size` default **100** (csID) + 100 (csOOD) = **200 forward**. Confirmed (§2b).
- **Severity:** **5 only** (`args.severity = [5]`). Confirmed (§1a).
- **csOOD source:** **SVHN-C** — SVHN corrupted with the *same* corruption type & severity as the csID CIFAR-10-C, loaded from `data_dir/SVHN-C/{corruption}.npy` with a per-severity block of `26032` images (`load_svhn_c`). Confirmed (§2a).
- **csID source:** CIFAR-10-C (`load_cifar10c`) / CIFAR-100-C (`load_cifar100c`) from RobustBench, severity 5.

---

## 7. Protocol as numbered steps (faithful)

1. Load source model (RobustBench `Hendrycks2020AugMix_WRN`, trained on clean CIFAR-10) → `.cuda()`.
2. `configure_model`: set train mode, freeze all params, **enable grad on BN affine (weight,bias) only**, set BN to **batch-stat mode** (`track_running_stats=False`, running stats=None).
3. Build the adaptation wrapper ONCE (e.g. `OSTTA(...)`), keeping a frozen `model0 = deepcopy`. Create Adam optimizer over BN-affine params, lr=1e-3, ONCE.
4. For `round in range(1)`:  (single round)
   1. For `severity in [5]`:  (single severity)
      1. For `corruption` in the fixed 15-corruption list **in order**, **without resetting** model/optimizer/BN-affine between corruptions:
         1. Load `x_ind,y_ind` = CIFAR-10-C[corruption,sev5], first 10000, **unshuffled**.
         2. Load `x_ood` = SVHN-C[corruption,sev5], first 10000, **unshuffled**.
         3. For `counter in range(100)` (= 100 batches; each sample seen once):
            1. `x_ind_curr = x_ind[100c:100(c+1)]` (100 csID); `x_ood_curr = x_ood[100c:100(c+1)]` (100 csOOD).
            2. `x_curr = cat([x_ind_curr, x_ood_curr])` → 200 images (csID first, csOOD second).
            3. `outputs = model(x_curr)`: inside, run `steps=1` of forward_and_adapt → compute UniEnt loss (self-inferred ID/OOD via GMM + source-confidence gate), `backward`, `optimizer.step()`. Returns the pre-step logits of this batch.
            4. Accumulate (per corruption): csID accuracy from `argmax(outputs[:100]) == y_ind_curr`; `y_true` (1 for the 100 ID, 0 for the 100 OOD); `y_score = energy = logsumexp(outputs)`; split `score_ind=energy[:100]`, `score_ood=energy[100:]`, `pred=argmax(outputs[:100])`.
         4. After all 100 batches: compute **per-corruption** Acc (csID only, /10000), AUROC (ID-positive, score=energy), FPR@TPR95, OSCR; store in AverageMeter.
   2. Report mean over the 15 corruptions for each metric.

---

## 8. Pseudo-code sketch (continual loop + eval)

```text
model = OSTTA(configure_model(source_WRN), Adam(BN_affine_params, lr=1e-3),
              steps=1, episodic=False, alpha=[a0,a1], criterion="ent_ind_ood")
model0 = frozen deepcopy(source)              # kept inside wrapper

top1, auroc, fpr95, oscr = AverageMeters()
for corruption in CORRUPTIONS_15:             # fixed order; NO reset between
    x_ind = CIFAR10C[corruption, sev5][:10000]        # unshuffled
    x_ood = SVHNC  [corruption, sev5][:10000]         # unshuffled
    acc_buf=0; Y=[]; S=[]; Sind=[]; Sood=[]; P=[]
    for c in range(100):                       # 100 batches; one online pass
        xi = x_ind[100c:100c+100]; yi = y_ind[100c:100c+100]
        xo = x_ood[100c:100c+100]
        x  = cat(xi, xo)                       # 200 imgs: [ID(100) | OOD(100)]
        # ---- adapt-and-predict (steps=1) ----
        out = model(x)                         # forward; GMM-split; loss; step; returns this-batch logits
        e   = logsumexp(out, dim=1)            # ENERGY = OOD score
        acc_buf += (argmax(out[:100]) == yi).sum()
        Y   += [1]*100 + [0]*100               # 1=ID, 0=OOD  (ground truth)
        S   += e
        Sind+= e[:100];  Sood += e[100:]
        P   += argmax(out[:100])
    acc   = acc_buf / 10000                                  # csID only
    auc   = roc_auc_score(Y, S)                              # ID-positive, energy
    fpr   = interp(tpr->fpr)(0.95)                           # FPR@TPR95, ID-positive ROC
    osc   = OSCR(Sind, Sood, P, y_ind)                       # CCR vs FPR area
    top1.update(acc); auroc.update(auc); fpr95.update(fpr); oscr.update(osc)
report mean(top1, auroc, fpr95, oscr) over the 15 corruptions
```

---

## 9. DELTA table — UniEnt protocol vs OUR current per-corruption protocol

| Aspect | **UniEnt (this spec)** | **Our current protocol** | Delta / action to match UniEnt |
|---|---|---|---|
| Model reset between corruptions | **None** — continual; BN-affine + Adam momentum carry over across all 15 | **Reset θ per corruption** (each corruption starts from source) | **MAJOR.** To match: build wrapper+optimizer once, do NOT reset across the 15-corruption sequence. |
| Corruption sequencing | 15 corruptions in fixed order, **single severity 5**, single round | (per-corruption, presumably each in isolation) | Run them as one ordered continual stream at sev5. |
| Steps per batch | **1** Adam step (`steps=1`) on the 200-img batch | **T = 80 steps** over a zero-repeat adapt pool | **MAJOR.** UniEnt = 1 step/batch online; ours = 80 steps over a pool. Fundamentally different optimization budget. |
| Data each step sees | Fresh online mini-batch (100 ID + 100 OOD), each sample seen once | A "zero-repeat adapt pool" iterated for 80 steps | Switch to single-pass online stream if matching UniEnt. |
| OOD detection scored on | **Same streamed/adapted batches**, accumulated per corruption (no held-out) | **Separate held-out D: 2000 csID + 2000 csOOD** | **MAJOR.** UniEnt scores the adapted stream itself; ours uses a disjoint balanced held-out set. |
| Batch composition / ratio | Fixed **1:1** (100 csID : 100 csOOD), concat ID-then-OOD, **unshuffled**, seed=1 | (depends on ours; held-out D is balanced 2000:2000) | Stream ratio is hard-coded 1:1 in UniEnt; not from `--alpha`. |
| OOD score | **Energy = logsumexp(logits)** | (ours: per energy-filter-finding, energy too) | Likely matches; confirm sign convention. |
| AUROC positive class & sign | **csID = positive, higher energy ⇒ ID** (note: inverse of common "OOD-positive") | (verify ours) | Match the sign or you'll report `1 − AUROC`. |
| Accuracy denominator | csID only, /10000 (csOOD excluded) | (verify ours) | Match (ID-only acc). |
| Aggregation | **Per-corruption metric, then mean over 15** (AverageMeter) | (verify) | Per-corruption then averaged; not one global score. |
| Params updated | BN affine (weight,bias) only; BN in batch-stat mode | (verify ours) | Match Tent-style BN-affine. |
| Optimizer / LR | **Adam, lr=1e-3** (single optimizer, never reset) | (verify ours) | Match Adam/1e-3 + no reset. |
| Backbone | RobustBench `Hendrycks2020AugMix_WRN` (WRN, AugMix) | (verify ours) | Match arch + RobustBench checkpoint. |
| csOOD source | **SVHN-C** (same corruption+severity as csID) | (verify ours) | Match SVHN-C, corruption-matched. |
| `--alpha` meaning | **Loss weights** (`alpha[0]`=diversity, `alpha[1]`=OOD-entropy-max), NOT a stream ratio | — | Do not confuse with a mixing ratio. |

**Top-3 highest-impact deltas:** (1) continual / **no reset** vs our per-corruption reset; (2) **1 online step/batch** vs our **T=80 over a pool**; (3) eval on the **adapted stream itself** vs our **separate 2000+2000 held-out D**. These three change the numbers the most and must be decided explicitly when comparing.

---

## 10. AMBIGUOUS / UNKNOWN (not determinable from the code read)

- **`alpha[1]` when `--alpha` has length 1.** `run.sh` Phase-2 passes a single `--alpha $alpha` (length-1 list), but `ent_ind_ood`/`ent_unf` index `alpha[1]`. With a length-1 alpha this would IndexError. The "UniEnt"/"UniEnt+" Phase-3 runs always pass two values (`--alpha $alpha1 $alpha2`), so `criterion="ent"`-style (length-1) and `ent_ind_ood` (length-2) are paired correctly in Phase 3. **Which exact (alpha0, alpha1) pair the paper reports as the headline UniEnt result is UNKNOWN from the code** (run.sh sweeps a 4×4 grid × 2 criteria; the selected/best config is not encoded). Mark as a hyperparameter to confirm from the paper/tables.
- **GMM seeding / determinism.** `GaussianMixture(n_components=2)` is created per batch with sklearn's default `random_state=None`; `set_random_seed` (which presumably seeds torch/numpy/python in `utils.py`) does NOT control sklearn's GMM init. So the ID/OOD split has a small nondeterministic component. **Exact reproducibility of the split is UNKNOWN.** (`utils.set_random_seed` body not read; its exact scope is UNKNOWN — assumed to seed numpy/torch/random.)
- **CIFAR-10-C loader internals** (`robustbench.data.load_cifar10c`): we confirmed the call signature `(n_examples, severity, data_dir, shuffle=False, [corruption])` and that `shuffle=False`, but the exact on-disk ordering / whether RobustBench pads or truncates to 10000 for a single corruption was not re-derived here (RobustBench's CIFAR-10-C has exactly 10000 images per corruption per severity, so 10000 is the full set; no padding). Treated as standard RobustBench behavior.
- **`load_svhn` (clean, no corruption)** is defined but **not used** in `evaluate()` (only `load_svhn_c` is). No effect on the protocol.
- **`num_ex` vs available SVHN-C** for *multi*-corruption calls would trigger the `ceil(n_examples/n_pert)` duplication path, but the actual runs always pass a **single** corruption, so duplication does not occur. (Only relevant if someone passes multiple corruptions at once.)
- **`utils.py`** (AverageMeter, get_logger, set_random_seed) was not fetched line-by-line; `AverageMeter.avg` is assumed to be a standard running mean (consistent with `.update`/`.avg` usage). Low risk.
- **`norm.py`, `eata.py`, `cotta.py`** internals beyond what `main.py` shows were not all fetched; not needed for the UniEnt (`ostta`) protocol, but EATA's Fisher-regularization loop (computed once from `fisher_size=2000` clean training samples before the stream) is shown in `main.py` for completeness.

---

### Reachability note
All five raw URLs were reachable and returned full file contents:
`cifar/main.py`, `cifar/data.py`, `cifar/run.sh`, `cifar/ostta.py`, `cifar/tent.py`. No file was unreachable.
