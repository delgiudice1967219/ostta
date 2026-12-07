# DLAI Project Design — Open-Set TTA: the lever you cure on

**Date:** 2026-06-25
**Author:** Xavier Del Giudice (solo submission)
**Course:** Deep Learning & Applied AI (DLAI), Prof. Emanuele Rodolà — Sapienza, BYOP format
**Quality target:** 30 e lode
**Location:** `/leonardo_work/IscrC_AIM/open-set-tta-dlai/` (work dir, sibling of `meldir`)

---

## Context

This project repurposes and extends a completed group project — *"The Geometry of Open-Set Test-Time Adaptation"*, which proposes **NOVA-TTA** — into a **solo** DLAI submission.

- **Why it's eligible & a fit.** Two DLAI topic areas: **representation learning** (embedding geometry — feature norms, angles, alignment to class prototypes) and **training dynamics** (how detection/geometry evolve over the adaptation stream). Both are on the allowed-topics list; no permission email required.
- **What makes it a *new* DLAI contribution** (not a recompile of the group work):
  1. An **empirical head-to-head against UniEnt / UniEnt+** (CVPR 2024, the closest prior method) — only a *conceptual* mention in the original, never measured.
  2. A **factorized `split × lever` ablation** isolating what drives open-set performance.
  3. A **training-dynamics experiment** (history-pooled vs per-batch posterior over the stream).
  4. A **reframing** around a single sharp geometric thesis.
- **Reuse across courses** is confirmed acceptable by the author; the new DLAI contributions (above) are the author's own work and defensible.
- **Bar reference (NOT a template to copy).** A 30-e-lode project from the same course (Sani, *"Do Latent Vector Fields Align?"*) is used **only to calibrate the qualities this professor rewards** — a sharp falsifiable thesis, representation-learning resonance, a small theorem + rigorous empirics, a credible AI-use statement. **The structure and execution of this project are the author's own**, not a 1:1 imitation of any specific project.
- **Code workflow.** Clone the group's private GitHub repo **as a reference only**; then start a **fresh repository under the author's GitHub** and **port + refactor incrementally, committing step by step** — improving code quality and keeping **only what this project needs** (no 1:1 reuse of the original code).
- **Timeline:** ~1 month. **Compute:** CIFAR-10-C TTA on WideResNet-40-2 is light — a single Leonardo GPU suffices.

---

## Thesis (geometry-first)

> **Open-set TTA fails on the *angular* lever** — entropy minimization re-aligns csOOD features onto the class prototypes (the *adapted* model's max-cosine climbs to the csID level), collapsing the separation, while the **norm gap stays intact**. A frozen classifier cannot reverse that angular collapse, so NOVA routes around it: it **identifies** likely-OOD inputs with the **frozen** model's alignment score (norm-invariant, immune to the drift), then **restores** the **energy** gap the deployed detector reads by **suppressing those inputs' feature norms**.
>
> **The damage is angular; the cure is the norm — they live on different geometric levers.**

Faithful to the original report's diagnosis (the norm gap *widens* under Tent yet AUROC collapses, so the failure must be angular) and to NOVA's design (frozen max-cosine score + L1 norm suppression).

---

## Method space — the factorization

Every method here is a choice on **two independent axes**: how it splits ID/OOD, and what operation it applies to likely-OOD inputs.

|                          | OOD op: *none* | *entropy-max*        | *L1 norm-suppress* |
| ------------------------ | -------------- | -------------------- | ------------------ |
| **split: none**          | Tent           | —                    | norm-only (ablation) |
| **per-batch GMM**        | —              | **UniEnt / UniEnt+** | cross-cell (ablation) |
| **history-pooled GMM**   | —              | cross-cell (ablation)| **NOVA**           |

Named methods occupy specific cells; the empty/cross cells are the **ablations** that isolate each factor. This converts "my method wins" into "we found *what* drives the win."

- **Split axis:** none → per-batch GMM (UniEnt) → history-pooled GMM (NOVA).
- **Lever axis (OOD op):** none → entropy-maximization (UniEnt, indirect, leans on the already-collapsing angular side) → explicit L1 **norm** suppression (NOVA, the still-free lever).

---

## Contributions / claims (framed as tested hypotheses)

1. **Diagnosis — the failure is angular, not norm.** Under Tent, csOOD re-aligns onto class prototypes; the norm gap holds. (Established in the original; compressed into main text, full version in appendix.)
2. **The lever, not the split, is causal *(headline)*.** Holding the split fixed and swapping only the OOD operation (entropy-max → norm-suppress) is what recovers AUROC. *Robust either way:* even if UniEnt is competitive, the cross-cell ablation still reveals which factor carries it.
3. **Norm-based open-set TTA matches/beats entropy-based *(benchmark)*.** NOVA vs UniEnt / UniEnt+ across the 15 CIFAR-10-C corruptions at matched csID accuracy.
4. **Pool the posterior over the stream, not per-batch *(dynamics)*.** History-pooling sharpens the OOD posterior as adaptation proceeds, where per-batch stays noisy — partly explaining NOVA's edge.
5. **Honest limits.** Where it fails (e.g. `glass_blur`, where frozen alignment barely separates the populations to begin with).

The grade does **not** depend on NOVA being state-of-the-art. The geometry-first framing is robust to the head-to-head outcome: the *lever insight* (claim 2) holds regardless of whether UniEnt is competitive.

---

## Experiments

- **Ablation grid (spine).** Run the cross-cells of the `split × lever` table. Primary evidence for claims 2 & 4.
- **Benchmark.** Add **UniEnt** and **UniEnt+** as methods in the ported pipeline; full **15-corruption × SVHN-C** sweep vs NOVA (and Tent, BN-adapt as anchors). Claim 3.
- **Dynamics experiment.** Posterior quality (separation of `π(OOD|x)` against true ID/OOD labels) as a function of adaptation step `t`: per-batch (UniEnt) vs history-pooled (NOVA). Claim 4.
- **Geometry diagnostics on UniEnt/UniEnt+.** Re-run the *existing* time-tracking diagnostics (norm gap, adapted max-cosine, absorption/centroid distance, confidence) on UniEnt/+ — not just Tent/NOVA — to show *which lever each method actually moves*. Deepens claims 1–2 at near-zero cost.
- **Settings = the original protocol, unchanged** (keeps prior numbers valid): CIFAR-10-C, WideResNet-40-2 (RobustBench / AugMix), **SVHN-C as the single csOOD source at α=0.5 / T=80**, shared `t=0` BN-adapt start; **energy-score AUROC + csID accuracy** as primary metrics.

> **Scope note:** **Rome-5 is deliberately excluded** — out of scope for this project. The csOOD source is **SVHN-C only**; the project's depth goes into the UniEnt comparison and the ablations rather than a second dataset.

---

## Report structure

The author's own structure, following strong general ML-paper practice and aimed at the qualities this professor rewards (per the bar reference) — not a copy of any specific project. ICML two-column, **official DLAI template**. Solo ⇒ **2 pages** main text; AI statement, references, appendix excluded from the limit.

### Main text (the 2 pages)
- **Abstract** — thesis + the UniEnt comparison/lever ablation + headline number.
- **1. Introduction** — problem + geometric framing + 4 contribution bullets (the claims above).
- **2. Setup** *(compressed)* — classifier, energy score, the logit `= ‖w‖·‖g‖·cosφ` decomposition (two levers), open-set stream. Full notation → appendix.
- **3. Diagnosis** *(compressed)* — angular collapse, **1 figure**. Full trajectories → appendix.
- **4. NOVA & the method space** — the `split × lever` table (key conceptual figure); NOVA's choices; UniEnt/+ as cells.
- **5. Experiments** *(≈ half the space)* — benchmark, lever ablation, dynamics. 2–3 figures/tables.
- **6. Conclusion** — 3–4 lines.

### Appendix (depth lives here — excluded from the limit)
- **AI-use statement** (per-task table) + **References**
- **A.** Full geometry & time-tracking trajectories (original §4–5)
- **B.** Full tables: 15 corruptions × SVHN-C × {Tent, BN-adapt, UniEnt, UniEnt+, NOVA, + ablation cells}
- **C.** Energy/logit derivation — *with one small formal proposition* (e.g. "with a frozen head, entropy-min cannot raise the energy gap") to add a theory anchor
- **D.** Implementation (RobustBench, WRN-40-2, AugMix, hyperparameters, the UniEnt port)
- **E.** Limitations & future work

---

## Practical requirements

- **Official template.** Download the ICML-style DLAI template from the course page. Non-compliant templates are graded only up to the template length.
- **AI-use statement.** Mandatory (new this year), graded on credibility — use the per-task table format.
- **Repository.** Fresh repo under the **author's GitHub** (the group repo is cloned **as a reference only**). Incremental port + code-quality refactor, **step-by-step commits**, keeping only what this project needs; clean README and structure (the author's own). Make it shareable (public, or shared with `rodola`, `strano`, `solombrino`).
- **Delivery.** Email repo link + 2-page report + AI statement to `{rodola,strano,solombrino}@di.uniroma1.it`, subject `[DLAI 2026] Project delivery`. Must be registered on Infostud for the chosen session; grading happens near the exam date.

---

## Verification (how we know each step works)

1. **Port sanity.** After the minimal pipeline is ported into the fresh repo, reproduce the original headline on `gaussian_noise` / SVHN-C: Tent AUROC ≈ 0.79→0.65, NOVA ≈ 0.79→0.93, accuracy ≈ 0.80–0.82. Matching these confirms the refactored port is faithful.
2. **UniEnt integration.** UniEnt/UniEnt+ run end-to-end in the pipeline and produce AUROC/accuracy on the main setting; behaviour cross-checks against the UniEnt paper where comparable.
3. **Ablation coherence.** Cross-cell configs run and produce interpretable numbers; the cross-over cells (per-batch + norm-suppress; history-pooled + entropy-max) cleanly isolate the split vs lever factors.
4. **Dynamics curve.** Posterior-separation vs `t` is computable and shows the pooled-vs-per-batch difference.
5. **Reproducibility.** All tables/figures regenerate from scripts; the 2-page PDF compiles in the official template.

---

## Risks / open items

- **Porting/refactor time inside a 1-month budget.** Mitigated by dropping Rome-5 and keeping scope tight: port the *minimal* pipeline first (data, backbone, Tent, energy/AUROC eval, time-tracking, NOVA), verify reproduction, then add UniEnt/+ and the ablation cells.
- **NOVA may not beat UniEnt+ on every corruption.** Acceptable and expected — claim 2 (the lever insight) carries the paper regardless; report honestly.
- **UniEnt port fidelity.** Use the official UniEnt code (`github.com/gaozhengqing/UniEnt`) as reference; verify the port reproduces its expected open-set behaviour before trusting comparisons.
- **Template acquisition.** Get the exact current-year DLAI template from the course page before writing.
