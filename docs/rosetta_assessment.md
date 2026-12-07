# ROSETTA vs. NOVA — Method-Comparison Assessment

**Paper under review:** "Mitigating the ID–OOD Tradeoff in Open-Set Test-Time Adaptation" (ROSETTA)
**arXiv:** 2604.01589 (v1, posted 2026-04-02)
**Authors:** Wenjie Zhao, Jia Li, Xin Dong, Yapeng Tian, Yu Xiang, Yunhui Guo
**Sources read:** abstract (`arxiv.org/abs/2604.01589`) + full HTML (`arxiv.org/html/2604.01589v1`).
**Code:** No GitHub repository found. Searches for "ROSETTA open-set test-time adaptation github / Zhao Guo code release" returned only the arXiv abstract/HTML/PDF and *unrelated* repos (ROSITA, awesome-test-time-adaptation list). **No official code located.** All evidence below is from the paper text only.

> **Reading-method caveat:** the body text was extracted via WebFetch's summarizing model, not by reading the raw LaTeX/PDF line-by-line. Equation contents and section numbers below are as reported by that extraction and should be treated as high-confidence-but-not-character-exact. Items I could not pin down are marked **UNKNOWN** rather than guessed.

---

## Executive summary (the bottom line for NOVA)

NOVA claims four distinctions: **(1) pooled score accumulation, (2) frozen-θ₀ scorer, (3) soft posterior weighting, (4) LR warm-up.** Against ROSETTA's available text:

- **(1) Pooled accumulation — ROSETTA LACKS it (DIFFERENT).** ROSETTA's only cross-batch state is an **EMA** of class prototypes (α=0.005) for the *angular loss*; its csID/csOOD *detection* is per-batch ("separates each test batch"), with no growing score history / memory bank for the detector. NOVA's pooled-over-all-history GMM has no analogue.
- **(2) Frozen-θ₀ scorer — ROSETTA LACKS it (DIFFERENT).** Detection scores come from the **adapting model** (only BN params updated; no frozen/anchor/source scorer, no stop-gradient on the detector path). Prototypes are also computed from adapting-model features.
- **(3) Soft posterior — ROSETTA LACKS it (DIFFERENT).** Samples are split into **disjoint hard sets** ℬ_csID / ℬ_csOOD; losses apply to one set or the other. No per-sample soft weight w∈[0,1] multiplying the loss.
- **(4) LR warm-up — ROSETTA LACKS it (DIFFERENT).** Optimizer is Adam at a **constant LR** (0.001 / 0.01); **zero** hits for "warm", "warmup", "warm-up", or "schedule" in the text.

**So all four of NOVA's claimed distinctions appear genuinely absent from ROSETTA.** The one *shared* lever is the **csOOD feature-norm suppression**, and even there the match is exact and notable: ROSETTA uses an **L1-norm penalty on csOOD features** (Eq. 8), the same lever and norm NOVA uses. Caveat: several "absent" claims rest on *absence of evidence* in a text that delegates detection to baseline methods — see UNKNOWNS.

---

## Per-question evidence

### Q1 — Score source (frozen vs adapting) + score statistic

- **Score source = ADAPTING model.** "we update only the batch normalization parameters during test-time adaptation for efficiency" (§4, final paragraph). No mention anywhere of a frozen source model, anchor weights, θ₀, or stop-gradient on the detection path. Detection uses the model M_θ being optimized.
- **Score statistic = inherited energy/entropy, NOT a NOVA-style cosine-to-classifier score, and NOT proposed by ROSETTA.** ROSETTA does not define its own detection score. It describes the standard two-step pipeline it plugs into: "They first apply a post-hoc OOD detection stage that separates each test batch into presumed ID and OOD samples based on confidence measures derived from the model's outputs, **such as energy or entropy**" (§3.3). In experiments it builds on TENT / EATA / OSTTA detectors and references "UniEnt models the distribution of energy scores with a Gaussian mixture, whereas AEO applies a fixed entropy threshold."
- **Note on prototypes (separate from the detector):** the *angular loss* uses class prototypes μ_proto,c computed from **adapting-model** features (Eq. 5: μ_t,c = mean of a^(l)(x̃_i) over detected csID; EMA-updated Eq. 6). Separately, §5.1 reports "Following T3A, we treat the linear classifier weights as source prototypes, updating them via the mean embedding of csID samples" — i.e. classifier weights are *initialized* from source but then **updated online**, so not a frozen scorer.
- **Comparison to NOVA:** NOVA scores with **max-cosine-to-classifier-weights from a frozen θ₀**. ROSETTA's detection statistic (energy/entropy) and its source (adapting model) are **both DIFFERENT**.

### Q2 — Pooled vs per-batch vs EMA

- **Detection = PER-BATCH.** "separates **each test batch** into presumed ID and OOD samples" (§3.3). No memory bank / queue / growing score history is described for the detector. Whether the detector threshold is re-estimated each batch or held fixed is not explicitly stated → see UNKNOWN.
- **Only cross-batch state = an EMA of prototypes (for the loss, not the detector).** "The running mean μ_proto,c for each class c is updated at each batch as: μ_proto,c ← (1−α)μ_proto,c + α μ_t,c" (Eq. 6), α=0.005 (§5.1). This is an exponential moving average, **not** a full accumulated history and **not** used to score/detect OOD.
- **Comparison to NOVA:** NOVA **pools all per-sample scores over the entire stream** and refits a GMM on the full history (valid only because the scorer is frozen/stationary). ROSETTA has **no pooled detection history**; its EMA is a different object (running prototype for an alignment loss). **DIFFERENT.**

### Q3 — Detector type + hard vs soft

- **ROSETTA proposes no detector of its own; it inherits one** ("can be integrated with other entropy-based test-time adaptation methods"; "We integrate our approach with TENT, EATA, and OSTTA"). It *characterizes* others' detectors: UniEnt = **GMM on energy scores**; AEO = **fixed entropy threshold**. ROSETTA's own choice in the main tables is not given as an explicit equation/threshold → see UNKNOWN. (One extracted phrase mentions a "distribution-aware filter" but with no defining equation.)
- **Assignment = HARD.** Disjoint set notation throughout: "Let ℬ_t,csID denote the detected csID samples" and "ℬ_t,csOOD"; the two losses are applied to these disjoint sets. **No soft per-sample weight w_i∈[0,1]** is described.
- **Comparison to NOVA:** NOVA = **2-component GMM producing a SOFT P(csOOD) posterior** used as a continuous weight. ROSETTA = hard partition from an inherited detector. The *family* (GMM) overlaps with UniEnt (which ROSETTA cites, not authors), but ROSETTA's own usage is **hard**, so vs NOVA's soft posterior this is **DIFFERENT**; ROSETTA's specific detector identity is **UNKNOWN**.

### Q4 — LR schedule, optimizer, adapted params

- **Optimizer = Adam.** "Adam (LR 0.001 for TENT, EATA, OSTTA, 0.01 for CoTTA)" (§5.1).
- **LR schedule = NONE (constant).** **Zero** occurrences of "warm", "warmup", "warm-up", or "schedule" in the text. No ramp, no decay described.
- **Adapted params = BN only.** "Following prior work, we update only the batch normalization parameters during test-time adaptation for efficiency" (§4). (BN affine; consistent with NOVA's BN-affine-only.)
- **Comparison to NOVA:** NOVA's **linear LR warm-up over K steps** has **no analogue** in ROSETTA → **DIFFERENT**. "What is adapted" (BN params) is **SHARED**.

### Q5 — The two losses (angular + feature-norm) vs NOVA's L1-on-csOOD

- **Angular loss L_ang (Eq. 7), on csID only:**
  L_ang = (1/|ℬ_t,csID|) Σ_{x̃_i∈ℬ_t,csID} ( 1 − (μ_proto,c · a^(l)(x̃_i)) / (‖μ_proto,c‖ ‖a^(l)(x̃_i)‖) ).
  Purpose: "encourages csID features to align with their prototypes **in direction** … through angular consistency **rather than norm escalation**." It regulates *direction* (cosine), not norm. **NOVA has no angular alignment loss** → this is an extra ROSETTA component, not a NOVA element.
- **Feature-norm loss L_norm (Eq. 8), on csOOD only — THE SHARED LEVER:**
  L_norm = (1/|ℬ_t,csOOD|) Σ_{x̃_i∈ℬ_t,csOOD} ‖a^(l)(x̃_i)‖₁.
  "introduce an l₁-norm loss for samples identified as csOOD"; "We minimize this norm for csOOD samples" → **minimizes the L1 norm of csOOD feature embeddings** to suppress csOOD logits. **This is the same lever and the same norm (L1) as NOVA's csOOD feature-norm suppression** → **SHARED** (and a near-exact match: L1, on csOOD features, minimized).
- **csID entropy term (Eq. 1):** L_csID = (1/|ℬ_t,csID|) Σ H(p_θ(x̃_i)) − β₁ H(p̄_θ) — entropy minimization on csID plus a marginal-entropy anti-collapse term. NOVA also minimizes csID entropy → **SHARED** (anti-collapse marginal term is an extra ROSETTA detail).
- **Total (Eq. 9):** L_ROSETTA = L_csID + γ₁ L_ang + γ₂ L_norm, with γ₁≈0.1–0.2, γ₂≈0.01–0.05 (dataset-specific).
- **Net comparison:** the **csOOD-feature-norm-suppression lever is SHARED and uses the same L1 norm.** ROSETTA additionally adds an **angular/cosine alignment loss on csID** that NOVA does not have; NOVA adds **soft weighting + pooled frozen detector** that ROSETTA does not have.

### Q6 — Protocol

- **ID datasets:** CIFAR-10-C, CIFAR-100-C, Tiny-ImageNet-C, ImageNet-C, plus Cityscapes (segmentation) and a HAC multimodal setting.
- **csOOD sources:** SVHN-C (for CIFAR-10/100-C); ImageNet-O-C (for Tiny-ImageNet-C / ImageNet-C); ACDC (Cityscapes); EPIC-KITCHENS (HAC). *(Note: these are corruption-applied OOD sets, "-C" / acdc, distinct from NOVA's csOOD source — confirm NOVA's source separately.)*
- **Backbones:** WideResNet-40 (CIFAR), ResNet-50 (Tiny-ImageNet-C, ImageNet-C), SegFormer-B5 (segmentation).
- **Mode:** online, continual, single-pass; BN params updated after each mini-batch. Segmentation = single pass over 400 unlabeled images per corruption. Corruptions at highest severity.
- **Batch size:** 200 (CIFAR, Tiny-ImageNet-C), 64 (ImageNet-C).
- **Continual vs reset:** described as continual/online single-pass; explicit per-corruption *reset* policy not separately stated → minor UNKNOWN.

---

## NOVA-vs-ROSETTA design table

| Axis | NOVA | ROSETTA (per available text) | Verdict for NOVA element |
|---|---|---|---|
| **Score statistic** | max cosine to classifier weights | energy / entropy (inherited; no own score defined) | **DIFFERENT** |
| **Score source (frozen vs adapting)** | **frozen θ₀** | **adapting** model (BN updated; no frozen/anchor scorer) | **DIFFERENT** |
| **Pooled vs per-batch** | **pooled** over full stream; GMM refit on history | **per-batch** detection; only an EMA of *prototypes* (α=0.005) as cross-batch state — not a detector history | **DIFFERENT** |
| **Detector type** | 2-component **GMM** on pooled scores | none of its own; inherits baseline (UniEnt=GMM, AEO=fixed thr.); ROSETTA's exact choice **UNKNOWN** | **DIFFERENT** (own detector) / detector identity **UNKNOWN** |
| **Hard vs soft assignment** | **soft** P(csOOD) posterior weight | **hard** disjoint sets ℬ_csID / ℬ_csOOD | **DIFFERENT** |
| **LR warm-up** | **linear warm-up** over K steps | **none** (constant Adam LR; 0 hits for warm/schedule) | **DIFFERENT** |
| **csOOD lever (feature-norm suppression)** | minimize **L1** feature norm on csOOD | minimize **L1** feature norm on csOOD (Eq. 8) | **SHARED** (exact: L1, csOOD, minimized) |
| **csID objective** | csID entropy min | csID entropy min + marginal-entropy anti-collapse (Eq. 1) | **SHARED** (ROSETTA adds anti-collapse term) |
| **Direction/angular loss** | none | **angular cosine-alignment loss on csID** (Eq. 7) | ROSETTA-only extra |
| **What's adapted** | BN affine only | BN params only | **SHARED** |
| **Protocol** | (NOVA's own) | online continual single-pass; WRN-40/RN-50/SegFormer; SVHN-C/ImageNet-O-C/ACDC csOOD; bs 200/64 | comparable family; specifics differ |

---

## What NOVA has that ROSETTA appears to lack

1. **Frozen-θ₀ scorer** — ROSETTA scores from the adapting model; no uncorrupted-by-adaptation scorer.
2. **Pooled score accumulation + GMM-on-full-history** — ROSETTA detects per-batch; its only cross-batch memory is an EMA of prototypes used for an *alignment* loss, not for detection. NOVA's key statistical argument (pooling is valid *because* the scorer is frozen/stationary) has no counterpart.
3. **Soft P(csOOD) posterior weighting** — ROSETTA uses a hard csID/csOOD partition.
4. **Linear LR warm-up** — ROSETTA uses a constant LR.

**What NOVA shares with ROSETTA:** the **L1 csOOD-feature-norm-suppression lever** (exact match) and **csID entropy minimization with BN-affine-only adaptation**. (This corroborates the prior note in memory that ROSETTA independently uses the L1 norm-suppression lever — confirmed here as Eq. 8, L1, on csOOD.)

**What ROSETTA has that NOVA does not:** an **angular (cosine) alignment loss on csID features** (Eq. 7) explicitly framed as boosting csID confidence "rather than norm escalation," plus a marginal-entropy anti-collapse term (Eq. 1).

---

## UNKNOWNS to resolve (absence-of-evidence flags — do NOT treat as confirmed negatives)

1. **ROSETTA's own detector in the main tables.** The paper delegates detection to the base method (TENT/EATA/OSTTA) and only *describes* UniEnt's GMM and AEO's threshold. The exact score + threshold ROSETTA uses for its headline numbers is not given as an equation. A phrase "distribution-aware filter" appears without a defining equation. → Resolve by reading the raw §5.1 / §4 in the **PDF/LaTeX** (the WebFetch summarizer may have dropped an equation).
2. **Per-batch vs running threshold.** "each test batch" implies per-batch detection, but whether the *threshold* is recomputed per batch or fixed/accumulated is not explicitly stated.
3. **Reset vs continual per corruption.** Described as online/continual single-pass; an explicit reset-between-corruptions policy is not separately confirmed.
4. **Are any soft weights used anywhere?** Hard sets are clearly used for L_ang/L_norm; confirm no soft weighting hides in the inherited detector (e.g., if it wraps UniEnt's GMM posterior).
5. **Exact equation text / section numbers.** All equations above are summarizer-reported, not character-verified against LaTeX. Verify Eq. 1, 5–9 and the γ/α/β hyperparameters against the PDF before citing in a paper.

**Recommended next step:** download and grep the LaTeX source / PDF (`arxiv.org/pdf/2604.01589`) for: `frozen`, `source`, `anchor`, `stop-grad`, `threshold`, `percentile`, `memory`, `bank`, `running`, `warm`, `schedule`, and the equation environments, to upgrade items 1–5 from UNKNOWN to confirmed. No code repo exists to cross-check implementation.
