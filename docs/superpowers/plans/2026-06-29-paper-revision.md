# Paper Revision Implementation Plan — "The Geometry of Open-Set TTA" (DLAI)

> **For the executor (Claude, this session):** This plan is executed *inline with user checkpoints*, not by fresh subagents. The user owns git: **there are NO `git commit` steps** — every "Checkpoint" is a report to the user, who decides what to stage. Steps use `- [ ]` for tracking.

**Goal:** Rewrite the 2-page DLAI report so it is clear, self-contained, uses standard open-set-TTA terminology, fills the 2 pages well, and is backed by a SANI-style rich appendix and error-barred experiments — targeting a top mark (30 e lode).

**Architecture:** Three pipelined phases. **Phase A** patches `run.py` (FPR95/OSCR, openness override, per-sample dump) then launches the "maximal" experiment set as *short* SLURM array jobs (tight walltimes + concurrency cap). **Phase B** aggregates multi-seed results (mean±std) and regenerates figures/tables with neutral labels + error bars. **Phase C** rewrites the paper + appendix, swapping in the new numbers as Phase-A jobs land. Phases B/C writing proceeds in parallel with the Phase-A GPU wait.

**Tech Stack:** PyTorch + RobustBench WRN-40-2; Hydra/OmegaConf configs; `uv --no-sync` on compute nodes; SLURM (`boost_usr_prod`, A100, account `iscrc_aim`); matplotlib (Agg) for figures; LaTeX (`dlaiml2026.sty`) for the report.

## Global Constraints (load-bearing — apply to every task)

- **No git commits.** User owns git. Report changed files at each checkpoint; never run `git add`/`commit`/`push`.
- **Compute nodes:** every GPU command uses `env -u VIRTUAL_ENV uv run --no-sync python …` (plain `uv run` races the shared `.venv` on Lustre → transient `antlr4`/import failures). Verified in the ledger.
- **SLURM sizing (user mandate — keep jobs SHORT):** measured costs — one `(method, corruption, T=80)` run ≈ **30–80 s**; one continual run (1 method × 15 corruptions) ≈ **2 min**; first touch of a `(corruption, seed)` SVHN-C cache adds ≈ **1–2 min**. Therefore: request **`--time=00:20:00`** (small tasks) to **`--time=00:30:00`** (per-corruption arrays that do ~15 runs + cache-gen). Never request hours. Use **job arrays, one task per corruption**, with a **concurrency cap `%6`** (`--array=0-14%6`) to backfill cleanly and avoid the 15-way `.venv` read race.
- **Reproducibility:** seeded + disk-cached SVHN-C (cache key `(corruption, severity, seed)`); seeds **{0,1,2}** for error bars. `severity=5`, `N=200`, `α=0.5` are the defaults; only sweep what a task says to.
- **Faithful baselines unchanged:** UniEnt/UniEnt+ = per-batch GMM, `warmup_K=0`, `reliability_gate=true`, `marginal_lambda=0.2`; Tent (continual) = `marginal_lambda=0.2`, `warmup_K=0`; NOVA = maxcos/pooled/l1_norm/soft, `λ=0.03`, `warmup_K=10`. Do not silently change these — they reproduce the papers.
- **Honesty:** report protocol-dependence as-is (NOVA wins per-corruption multi-step; UniEnt+gate wins 1-step continual). Goal is understanding, not beating SOTA. Single OOD source (SVHN-C) stays a stated limitation; **do not** port Rome-5.
- **Number provenance:** every number/figure in the paper must trace to one declared run directory. Resolve the existing `ablation_grid` (seeded, NOVA gaussian_noise 0.928) vs `sweep`/`geometry` (full-SVHN, 0.945) ambiguity by sourcing each claim from one place and saying which.

---

## PHASE A — Code patches + experiments

### Task A0: Patch `run.py` — FPR95/OSCR, openness override, optional per-sample dump

**Files:**
- Modify: `src/run.py` (summary assembly; add `alpha`/`dump` config handling)
- Modify: `src/eval/timetrack.py` (compute FPR95 + OSCR alongside AUROC at each tracked step) — confirm exact integration point by reading the file first
- Read first (no edits): `src/eval/metrics.py` (`fpr_at_tpr95(scores, is_ood)`, `oscr(score_id, score_ood, pred, y_id)` already exist)
- Modify: `experiments/configs/config.yaml` (add `alpha: 0.5`, `dump_per_sample: false`)
- Test: `tests/test_run.py` (extend)

**Interfaces:**
- Produces: `summary.json` gains keys `fpr_t0,fpr_tT,oscr_t0,oscr_tT` (fractions in [0,1], FPR at 95% TPR with csOOD positive; OSCR area). Config `alpha∈(0,1)` → `n_ood = round(alpha*N)` passed to `build_stream`. `dump_per_sample=true` → writes `<run>/dump.npz` with `energy_id_t0, energy_ood_t0, norm_id_t0, norm_ood_t0` and the `tT` counterparts.

- [ ] **Step 1:** Read `src/run.py`, `src/eval/timetrack.py`, `src/eval/metrics.py` to find where AUROC/acc are computed and the summary dict is built. Record exact line numbers.
- [ ] **Step 2 (test, FPR/OSCR):** add `tests/test_run.py::test_summary_has_fpr_oscr` — run `run.py` core on a tiny in-memory config (T=2, n=300, like the existing CPU smoke) and assert `summary.json` contains finite `fpr_t0,fpr_tT,oscr_t0,oscr_tT` in `[0,1]`.
- [ ] **Step 3:** Run → FAIL (keys absent).
- [ ] **Step 4:** Implement — in the per-step metric block, also call `fpr_at_tpr95(-energy, is_ood)` and `oscr(...)`; add the four keys to the summary at t0/tT. Match the AUROC sign convention already in `timetrack.py` (ID = `-energy`, higher = ID).
- [ ] **Step 5:** Run → PASS. Then full suite: `env -u VIRTUAL_ENV uv run --no-sync pytest -q` → no regressions.
- [ ] **Step 6 (test, openness):** add `tests/test_run.py::test_alpha_sets_n_ood` — build the stream with `alpha=0.25, N=200` and assert `n_ood == 50`; `alpha=0.5 → 100`. Run → FAIL → implement `n_ood=round(alpha*N)` thread-through in `run.py` → PASS.
- [ ] **Step 7 (dump):** add `dump_per_sample` branch in `run.py` that, when true, saves the held-out-D per-sample energy and L2 feature norm for csID/csOOD at t0 and tT to `<run>/dump.npz`. Smoke: a T=2 run with `dump_per_sample=true` writes a loadable npz with the 8 arrays. (No separate unit test required beyond the smoke; it is plumbing over existing tensors.)
- [ ] **Step 8 — CHECKPOINT:** report the diff of `run.py`/`timetrack.py`/`config.yaml`, the new tests, and `pytest` output to the user. Suggested (uncommitted) message: `feat(run): per-corruption FPR95/OSCR, openness override, per-sample dump`.

### Task A1: Multi-seed per-corruption benchmark (E1 + E4) — array, 15 tasks

**Files:**
- Create: `experiments/scripts/bench_seeds.sbatch`

**Script body (verbatim):**
```bash
#!/bin/bash
#SBATCH --account=iscrc_aim
#SBATCH --partition=boost_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --job-name=bench-seeds
#SBATCH -o results/%x-%A_%a.out
#SBATCH --chdir=/leonardo_work/IscrC_AIM/open-set-tta-dlai
#SBATCH --array=0-14%6
set -euo pipefail
cd /leonardo_work/IscrC_AIM/open-set-tta-dlai
CORRUPTIONS=(gaussian_noise shot_noise impulse_noise defocus_blur glass_blur \
  motion_blur zoom_blur snow frost fog brightness contrast elastic_transform \
  pixelate jpeg_compression)
C=${CORRUPTIONS[$SLURM_ARRAY_TASK_ID]}
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=bnadapt,tent,nova,unient,unient_plus corruption=$C seed=0,1,2 \
  device=cuda hydra.sweep.dir=multirun/bench/$C
```
- [ ] **Step 1:** Write the script.
- [ ] **Step 2:** Launch `sbatch experiments/scripts/bench_seeds.sbatch`; record the array job id.
- [ ] **Step 3:** Poll `squeue -u $USER` (background-friendly). On completion, spot-check 2 `summary.json` files for finite `auroc/acc/fpr/oscr` at t0/tT and that `seed` appears in `.hydra/config.yaml`.
- [ ] **Step 4 — CHECKPOINT:** report per-method seed-0 sanity vs the known anchors (NOVA ~89.7 / UniEnt ~87.2 mean AUROC) so we catch any regression from the A0 patch early.

### Task A2: Lever ablation × 15 corruptions × 3 seeds (E2) — array

**Files:** Create `experiments/scripts/lever_seeds.sbatch` (same skeleton as A1; `--time=00:20:00`, `--array=0-14%6`).

**Sweep line:**
```bash
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=cell_det_only,cell_novadet_entmax corruption=$C seed=0,1,2 \
  device=cuda hydra.sweep.dir=multirun/lever/$C
```
(NOVA's L1 cell of the triplet = `nova` from A1 — same config, do not re-run.)
- [ ] **Step 1–3:** write, launch, verify finite metrics; confirm all three cells share `auroc_t0` per corruption/seed (identical detector start).
- [ ] **Step 4 — CHECKPOINT:** report the lever triplet means±std (det_only / entropy-max / L1) over 15 corruptions — this is the headline causal result.

### Task A3: Openness sweep (E3) — array over a 4-corruption subset

**Files:** Create `experiments/scripts/openness.sbatch` (`--time=00:20:00`, `--array=0-3%4`).

Subset = `(gaussian_noise fog snow pixelate)` (noise/weather/digital mix). Sweep line:
```bash
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=nova,unient corruption=$C alpha=0.25,0.5,0.75 seed=0,1,2 \
  device=cuda hydra.sweep.dir=multirun/openness/$C
```
- [ ] Write, launch, verify; **CHECKPOINT** with the α-vs-AUROC trend (expect NOVA's soft posterior to degrade gracefully).

### Task A4: Frozen-vs-adapting scorer (E5) + λ sensitivity (E6)

**Files:**
- Create config `experiments/configs/method/cell_scorer_adapting.yaml` = copy `nova.yaml` with `scorer_frozen: false` (confirm the key name in `factorized.py`; default frozen=true).
- Create `experiments/scripts/scorer_lambda.sbatch` (`--time=00:20:00`, single job — both are small).

**Body:**
```bash
# E5: frozen vs adapting scorer (nova=frozen already in A1/A2)
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=cell_scorer_adapting corruption=gaussian_noise,fog,snow,pixelate seed=0,1,2 \
  device=cuda hydra.sweep.dir=multirun/scorer
# E6: lambda sensitivity (0.03 = nova, already have it)
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=nova corruption=gaussian_noise,fog,snow lam=0.01,0.1,0.3 seed=0,1,2 \
  device=cuda hydra.sweep.dir=multirun/lambda
```
- [ ] Write configs+script, launch, verify; **CHECKPOINT**: frozen ≥ adapting AUROC (supports the NOVA-vs-ROSETTA differentiator); λ curve shape.

### Task A5: Continual benchmark — 3 seeds (E1 continual)

**Files:** Create `experiments/scripts/continual_seeds.sbatch` (`--time=00:30:00`, array by seed `--array=0-2`).
```bash
S=$SLURM_ARRAY_TASK_ID
env -u VIRTUAL_ENV uv run --no-sync python src/run_continual.py -m \
  method=bnadapt,tent,unient,unient_plus,nova device=cuda seed=$S \
  hydra.sweep.dir=multirun/continual_seeds/seed$S
```
(Faithful configs already carry marginal/gate/warmup per Global Constraints.)
- [ ] Write, launch, verify per_corruption + mean for each seed; **CHECKPOINT**: confirm the protocol flip holds across seeds (UniEnt+ ~96 vs NOVA ~85 AUROC).

### Task A6: Energy / feature-norm distribution dump (E7)

**Files:** Create `experiments/scripts/dist_dump.sbatch` (`--time=00:20:00`, single job).
```bash
env -u VIRTUAL_ENV uv run --no-sync python src/run.py -m \
  method=nova,tent corruption=gaussian_noise,snow seed=0 \
  dump_per_sample=true device=cuda hydra.sweep.dir=multirun/dist
```
- [ ] Write, launch, verify each `dump.npz` loads with the 8 arrays; **CHECKPOINT**.

---

## PHASE B — Aggregation, figures, tables (no GPU; runs as Phase-A jobs land)

### Task B1: Seed-aware aggregator (mean±std)

**Files:**
- Modify: `src/aggregate.py` — add a mode that groups rows by `(corruption, method)` over seeds and emits `<metric>_mean,<metric>_std` columns; include `fpr_tT,oscr_tT`.
- Test: `tests/test_aggregate.py` (extend)

- [ ] **Step 1 (test):** synthetic multirun with 3 seeds of one (corruption,method) → assert grouped output has correct `auroc_tT_mean` and a nonzero `auroc_tT_std`. Run → FAIL.
- [ ] **Step 2:** implement grouping (pandas: `groupby(['corruption','method']).agg(['mean','std'])`), CLI flag `--by-seed`. Run → PASS; full suite green.
- [ ] **Step 3:** run it on `multirun/bench`, `multirun/lever`, `multirun/openness`, `multirun/scorer`, `multirun/lambda` → `results/*/summary_seeds.csv`; aggregate the continual seeds means→std by hand-readable script. **CHECKPOINT** with the headline mean±std table.

### Task B2: Regenerate figures with neutral titles + error bars

**Files:** Modify `src/figures.py` (currently the only modified file in git status). Read it first.

- [ ] **fig_geometry:** neutral panel titles — left "feature-norm gap (csID − csOOD)", middle "csOOD confidence", right "detection AUROC (energy)". Remove "Tent's failure" / "NOVA's lever" editorial titles. Fix the clipped y-label. Source from one declared run dir (state which in the caption).
- [ ] **fig_ablation:** rebuild as the lever triplet **over 15 corruptions** with **error bars** (mean±std across seeds); keep the Tent baseline. Title: "Detection AUROC by csOOD loss term (OOD scoring rule held fixed)".
- [ ] **fig_pooling:** keep; relabel "per-batch (UniEnt)" / "pooled (NOVA)" → add "GMM fit quality" framing in caption.
- [ ] **NEW fig_distributions:** from `multirun/dist/dump.npz` — energy and feature-norm histograms, csID vs csOOD, NOVA vs Tent, t0 vs tT (2×2 or 1×2). Shows the mechanism directly.
- [ ] **NEW fig_openness** (appendix): AUROC vs α for NOVA/UniEnt with error bars.
- [ ] Regenerate all `paper/figures/*.{pdf,png}`; **view each** before accepting. **CHECKPOINT**: show the user the rendered figures.

### Task B3: Build the appendix tables (LaTeX, from aggregated CSVs)

- [ ] Per-corruption benchmark table: 15 rows × {BN,Tent,UniEnt,UniEnt+,NOVA}, AUROC mean±std + acc; FPR95/OSCR columns now available. Bold best per metric.
- [ ] Continual benchmark table: same methods, AUROC/acc/FPR95/OSCR (mean±std over seeds).
- [ ] Lever × detector ablation table (the grid), with the gaussian_noise + 15-corr-mean values clearly labelled by source.
- [ ] λ-sensitivity and openness mini-tables.
- [ ] **CHECKPOINT**: tables reviewed for number provenance (each value traced to a run dir).

---

## PHASE C — Paper rewrite (driven with checkpoints; reuse SML content)

**Target structure (main text ≤ 2 pages; AI statement + refs + appendix excluded):**
Abstract → 1 Introduction (+ contributions) → 2 Background & problem setup → 3 The failure of closed-set adaptation (diagnosis) → 4 A framework for open-set TTA, and NOVA → 5 Experiments → 6 Related work → 7 Conclusion. Then **AI-use statement (tool×task table, outside the 2 pp)**, references, and **Appendix A–E**.

**Terminology pass (apply throughout):** "detector × lever factorization" → "a unifying framework (OOD scoring rule × loss on detected-OOD samples)"; "lever" → introduce as the two geometric components (feature-norm magnitude, cosine alignment), then allow "lever" as a defined informal alias; "detector" → "OOD scoring rule / novelty filter"; "cross-cells" → "controlled ablations"; "L1" → "L1 feature-norm penalty"; define `csID/csOOD` on first use. Drop "Naming this factorization is our contribution."

### Task C0: Skeleton + AI statement relocation
- [ ] Restructure `paper/main.tex` to the section list above. Move the AI statement *after* the bibliography (or a clearly post-2pp section), reformatted as a **tool × task table** (SANI style) reusing the existing honest prose. Verify it compiles (`latexmk -pdf main.tex`). **CHECKPOINT**.

### Task C1: Background & setup (§2) — reuse SML
- [ ] Draft a compact background: classifier = feature extractor + linear head; softmax/entropy; BN-affine adaptation; the logit factorization `ℓ_c = ‖w_c‖‖g(x)‖cosφ_c` and the **two geometric components**; energy score as the OOD signal; the open-set stream (csID+csOOD, openness α); the two evaluation protocols (per-corruption multi-step *analysis lens*; continual 1-step *deployment*). Lift derivations/figures from the SML report (your prior work). **CHECKPOINT**.

### Task C2: Diagnosis (§3)
- [ ] Rewrite around the verified geometry: closed-set entropy-min raises csID accuracy but **collapses energy-AUROC** (80→67 mean) by inflating csOOD confidence (0.69→0.92 mean; 0.69→0.87 gaussian_noise) and rotating csOOD onto prototypes — *not* by closing the norm gap (which it widens). State each number with its source. Point to fig_geometry + fig_distributions. **CHECKPOINT**.

### Task C3: Framework + NOVA (§4) — reuse SML's four-stage pipeline
- [ ] Present the unifying framework (score → posterior → labelling → loss) with the SML framework figure; place UniEnt/UniEnt+/Tent/OSTTA-gate and NOVA as instances. Define NOVA plainly: frozen max-cosine score → GMM over the **pooled** stream → **soft** posterior → entropy-min on csID + **L1 feature-norm penalty** on csOOD, with LR warm-up. **CHECKPOINT**.

### Task C4: Experiments (§5)
- [ ] Three claims, each with its evidence and the new error bars: (1) the **loss term, not the scoring rule, drives detection** (lever triplet over 15 corruptions, mean±std); (2) **benchmark** (NOVA 89.7±_ vs UniEnt 87.2±_, matched acc); (3) **honest protocol-dependence** (continual: UniEnt+gate 96.2 vs NOVA 84.6; the OSTTA gate, not the lever, dominates 1-step online). Add the openness/λ/scorer robustness in one or two sentences pointing to the appendix. **CHECKPOINT**.

### Task C5: Related work (§6) — methodological, generous
- [ ] One organized paragraph: closed-set TTA (Tent/BN-adapt) → open-set/OOD-aware (OSTTA, OWTTT, UniEnt) → the OOD lever moving off entropy (ROSETTA — concurrent, shares the exact L1 lever; differentiate on frozen+pooled+soft detector + the geometric account) → detection-only prototypes (DART) → the ID-vs-OOD tradeoff analysis (li2026closerlook, justifies reporting both metrics). **Add citations:** Park et al. 2023 (feature-norm OOD — grounds the norm signal) and PAF-KIP. Fetch any new BibTeX programmatically (no hand-typed entries). **CHECKPOINT**.

### Task C6: Abstract + intro + conclusion
- [ ] Abstract via the 5-sentence formula; positive contribution statement. Intro with 3–4 crisp contribution bullets. Conclusion: geometry problem framing + honest protocol-dependence as a feature. **CHECKPOINT**.

### Task C7: Appendix A–E (SANI-style, rich)
- [ ] **A Figures & tables:** all figures + the full per-corruption and continual tables (Phase B).
- [ ] **B Geometry & math:** logit factorization; the energy↔feature-norm bound `m(x) ≤ −E(x) ≤ m(x)+logC`; why detection reads the norm; why entropy-min acts mainly through the angle.
- [ ] **C Detector derivation:** GMM/EM soft posterior; why a *frozen* scorer makes pooling valid (stationary scores) — back with the pooling-dynamics result (fig_pooling) and the frozen-vs-adapting ablation.
- [ ] **D Implementation:** backbone, data, both protocols, all hyperparameters, compute (CINECA Leonardo, single A100, run-time budget), seeds.
- [ ] **E Limitations & future work:** single OOD source (SVHN-C); NOVA's L1 lever underperforms 1-step online (gated-NOVA = future work, with the continual gate×lever numbers); glass_blur boundary case.
- [ ] **CHECKPOINT** after each appendix subsection.

### Task C8: Number-provenance + consistency audit
- [ ] Cross-check every number in main text + appendix against the aggregated CSVs; ensure gaussian_noise-specific vs 15-corr-mean is always labelled; verify the SVHN bib entry; confirm figures and tables agree. **CHECKPOINT** with a provenance map.

### Task C9: Final compile + read-through
- [ ] `latexmk -pdf`; verify main text ≤ 2 pp; read for clarity as a cold reader; check colorblind-safe / grayscale figures. **FINAL CHECKPOINT** — hand the PDF to the user.

---

## Self-Review (against the approved design)

- **Spec coverage:** Maximal experiments (E1 seeds ✓ A1/A5; E2 lever×15 ✓ A2; E3 openness ✓ A3; E4 FPR/OSCR ✓ A0+A1; E5 scorer ✓ A4; E6 λ ✓ A4; E7 dump ✓ A0+A6). Figures/tables ✓ B2/B3. Rewrite + terminology + SANI appendix + AI-table + citations ✓ C0–C9. Rome-5 correctly excluded. Short SLURM jobs ✓ (Global Constraints + per-task walltimes). No commits ✓.
- **Placeholder scan:** code-patch tasks (A0,B1) specify file + test + integration points to read first (exact line numbers captured at execution since I am also the executor); SLURM tasks give verbatim scripts. Acceptable for inline self-execution.
- **Consistency:** output dirs are distinct per experiment (`multirun/{bench,lever,openness,scorer,lambda,dist,continual_seeds}`); aggregator keys on `(corruption,method,seed)` from `.hydra/config.yaml`; NOVA reused across A1/A2 (not double-run).
- **Risk:** new seeds generate SVHN-C caches on first touch (folded into the 30-min walltime); `%6` cap mitigates the `.venv` read race.

## Execution order
A0 → launch A1,A2,A5 (independent arrays, run concurrently) → A3,A4,A6 → B1 as soon as A1/A2 land → B2/B3 → C0–C9 (start C0–C3 prose during the GPU wait using current numbers as placeholders; swap in B's mean±std before C8).
