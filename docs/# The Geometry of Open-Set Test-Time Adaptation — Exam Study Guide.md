

_A self-contained study document: likely exam questions with model answers, plus an appendix of foundational concepts built up step by step. You should be able to prepare entirely from this file._

---

## How to use this document

- **Part I** is what you'll most likely be _asked_. Each answer is written so you can say it out loud in an oral.
- **Part II** is the _foundations_ — the conceptual machinery the paper assumes. Read this first if any answer in Part I feels shaky.
- **Part III** is a one-page cheat sheet of equations, numbers, and the logical spine.

A note on this version of the paper: the **Rome-5** experiments (formerly "Rome32") are now **completed** (Tables 2 and 3, §6.4). Answers below use those real numbers. Two draft artifacts remain in the manuscript: an unfinished editorial note in §5.3 (the Italian "_Aggiungere … CITA QUI_" about citing a "norm gap is a signal" reference) and the conclusion listing a UniEnt head-to-head as the one remaining piece of future work.

---

# PART I — Likely Exam Questions & Model Answers

## A. The Conceptual Core (highest priority)

> If you can answer A1–A4 cleanly, you understand the paper. Everything else is detail.

### A1. Why does Tent's accuracy improve while its OOD detection degrades? Aren't these independent goals?

**They are not independent — they are two competing demands on a single quantity: the absolute scale of the logits.**

- **Accuracy needs large winning logits.** Tent minimizes predictive entropy. Minimizing entropy means making the prediction sharp, which (through the softmax) means widening the gap between the winning logit and the rest. Because the linear classifier is frozen, Tent can only achieve this by _inflating the magnitude_ of the winning logit.
- **OOD detection needs csOOD logits to stay small.** The energy score $E(x) = -\log\sum_k e^{\psi_k}$ depends on absolute logit magnitude: big logits → low energy, small logits → high energy. Detection works only because csID inputs naturally have larger logits (lower energy) than csOOD inputs (eq. 7: $\mathbb{E}_{\text{OOD}}[E] > \mathbb{E}_{\text{ID}}[E]$).
- **The collision.** Tent applies its entropy objective _uniformly over the whole batch, csOOD included_ — it has no labels and cannot tell which inputs are novel. So it forces the model to be confident on csOOD inputs too, inflating _their_ winning logits, dragging csOOD energy down toward csID energy and erasing the gap.

**One-line version:** there is one dial — overall logit scale — and accuracy yanks it up while detection needs it held down for novel inputs; because Tent yanks it up for _everything_ indiscriminately, accuracy rises (0.77→0.81) while AUROC collapses (0.79→0.65).

---

### A2. You say the failure is geometric. Norm or angle — which lever, and how do you know?

The damage is **angular (re-alignment), not norm**. This is a "rule out one suspect, convict the other" argument.

**Acquit the norm.** The norm gap $\Delta = \mathbb{E}_{\text{csID}}[|g_\theta|] - \mathbb{E}_{\text{csOOD}}[|g_\theta|]$ is what energy detection wants large and positive. Under covariate shift _both_ populations are corrupted, so their norms inflate together. Measured: the L2 gap actually **widens** (0.33→0.56) and the L1 gap stays negative but doesn't close in a harmful way. A _wider_ norm gap can only **help** detection — it would push AUROC _up_. But AUROC went _down_. A suspect whose effect points the wrong way cannot be the culprit. **Norm ruled out.**

> ⚠️ Common trap: §4.1 talks a lot about "norm inflation," so it's tempting to blame the norm. Don't. Norm inflation is a _symptom_; the norm _gap_ is what matters for detection, and that gap widened.

**Convict the angle.** Track two cosines for csOOD and note they move in _opposite_ directions:

- **max cosine** (to the _angularly nearest_ prototype): climbs **0.40 → 0.57**, meeting the csID level → the alignment gap that separated the populations at $t=0$ **collapses**.
- **cosine to the source-predicted class** $c^{(0)}$: **drops 0.40 → 0.27** → each csOOD feature rotates _away_ from its original class direction and _onto_ whichever prototype is now nearest. This is **angular relabelling**.

Since the winning logit scales with this cosine and the norm lever is inert here, the closing alignment gap is what erases the csID/csOOD separation. **Angle convicted.**

**Confirmed a second way — absorption.** csOOD's distance to the nearest frozen clean-ID _centroid_ falls **2.84 → 2.36** (below even the shifted csID at 2.70), and csOOD confidence climbs to **0.89**. Novel inputs are physically drawn into the source clusters until they look like confident known inputs.

---

### A3. Why is NOVA-TTA's scorer the **frozen** model $\theta_0$ rather than the adapting model $\theta_t$?

**Because you cannot supervise adaptation with a signal that adaptation destroys.**

The whole §4–§5 analysis shows that the energy score _on the adapting model_ is exactly the thing that rots over the stream — its discriminative power is eroded by the angular drift. If NOVA-TTA scored with $\theta_t$, its supervisor would degrade in lockstep with the failure it's trying to prevent.

The frozen max-cosine score $s_i = \max_k \frac{g_{\theta_0}(x_i)\cdot w_k}{|g_{\theta_0}(x_i)|,|w_k|}$ avoids this on two counts:

1. **Norm-invariant** — it's a cosine, so logit/feature-norm inflation can't move it.
2. **Frozen** — computed on $\theta_0$, so the adapting model literally _cannot_ force csOOD features to re-align in the score's eyes.

Consequently the scores are **stationary across the stream** (Fig. 8 shows they already separate the populations at $t=0$: csID ≈ 0.54 vs csOOD ≈ 0.40). It is "the signal that survives." That stationarity is also what makes pooling scores over time valid (see C9).

---

### A4. A frozen linear layer means NOVA-TTA _cannot_ undo the angular collapse. So how does it fix detection at all?

**It switches levers.** The two levers are norm and angle. The angle lever is _not repairable_: the prototypes $w_k$ are frozen, so NOVA-TTA can't rotate csOOD features back out of the source clusters (indeed, csOOD still mildly re-aligns under NOVA-TTA, 0.40→0.48). But the **norm lever is fully controllable**, and energy reads norm directly.

So NOVA-TTA **concedes the angle and wins on the norm**: its loss puts an **L1 penalty on the feature norm of likely-csOOD inputs** (gated by the soft posterior). Shrinking csOOD norms shrinks their logits → raises their energy → _re-opens_ the energy gap. It doesn't merely _preserve_ the baseline gap; it _manufactures_ a larger one — driving AUROC **above** the $t=0$ baseline, from 0.79 to **0.93**.

**Division of labour in the loss (eq. 13):**

$$\mathcal{L}_t = \frac{1}{N}\sum_i \Big[ \underbrace{\pi_{\text{ID}}(x_i)H(p_i)}_{\text{angle/confidence lever: recover accuracy}} + \underbrace{\pi_{\text{OOD}}(x_i)\lambda|g_{\theta_t}(x_i)|_1}_{\text{norm lever: manufacture energy margin}} \Big]$$

- The **ID term** is Tent's entropy minimization, but _weighted by_ $\pi_{\text{ID}}$ so it fires only on likely-csID inputs — it no longer sharpens novel ones.
- The **OOD term** suppresses csOOD norm to push them to high energy.

---

## B. The Math Questions

### B5. Show that minimizing entropy is equivalent to maximizing the winning-logit gap.

Entropy $H(p)$ hits its minimum of 0 only when one class gets all the mass: $p_{c^*}\to 1$. Write the winning probability and divide through by $e^{\psi_{c^*}}$:

$$p_{c^*}(x) = \frac{e^{\psi_{c^*}}}{\sum_j e^{\psi_j}} = \frac{1}{1 + \sum_{k\neq c^*} e^{\psi_k - \psi_{c^*}}}.$$

$p_{c^*}\to 1$ iff the denominator sum $\to 0$, i.e. iff each exponent $\psi_k - \psi_{c^*}\to -\infty$, i.e. iff

$$\psi_{c^*} - \psi_k \to +\infty \quad \forall k\neq c^* .$$

That is the winning-logit gap growing without bound. So

$$H\to 0 \iff p_{c^*}\to 1 \iff \text{winning-logit gap}\to\infty.$$

Key subtlety: softmax depends only on logit _differences_ (adding a constant to all logits leaves $p$, hence $H$, unchanged). So entropy only _needs_ the gap. But Tent, routing this through a frozen linear layer, gets the gap by _stretching the embedding along the winning direction_ — which inflates the **absolute** logit scale as a side effect. That side effect is what corrupts the energy score.

---

### B6. The energy score depends on absolute logit magnitude, yet softmax only sees differences. Reconcile this — and why does it matter?

It's an **asymmetry between the classifier and the detector**:

- **Softmax / entropy / prediction / accuracy** are _shift-invariant_ in the logits. Add a constant $c$ to every $\psi_k$: numerator and denominator both pick up $e^c$, it cancels, nothing changes. These only see the _shape_ (differences).
- **Energy** $E(x) = -\log\sum_k e^{\psi_k}$ has **no normalization**. Add $c$ to every logit and $\sum_k e^{\psi_k}$ scales by $e^c$, so $E$ shifts by $-c$. Energy _does_ see the absolute scale.

**Why it matters:** this asymmetry is the entire vulnerability. Tent optimizes a shift-invariant objective (entropy), but the _mechanism_ it uses (inflating the embedding, hence absolute logit scale) moves precisely the quantity the energy detector reads. Accuracy is blind to the scale change; detection is not. So Tent can improve accuracy "for free" while silently dragging the energy detector toward collapse.

---

### B7. Walk through how a raw score becomes the OOD posterior $\pi(\text{OOD}\mid x)$.

Four stages, all read off the **frozen** model:

1. **Score.** Each input gets the scalar max-cosine $s_i$ (eq. 10). Higher = more ID-like.
2. **Model — two-component GMM (eq. 11).** Assume the scores were generated by two hidden Gaussians, a high-mean csID bell and a low-mean csOOD bell ($\mu_{\text{id}}>\mu_{\text{ood}}$ fixes which is which). Five unknown parameters: two means, two variances, one mixing weight.
3. **Fit — EM, on _pooled_ scores** $\mathcal{S}_t=\bigcup_{\tau\le t}{s_i}$. EM breaks the chicken-and-egg problem (need labels to fit bells; need bells to infer labels) by alternating:
    - **E-step:** given current bells, compute each score's soft responsibility (how much it belongs to each bell).
    - **M-step:** given responsibilities, re-estimate each bell's mean/variance/weight as responsibility-weighted statistics.
    - Iterate to convergence.
4. **Read off — Bayes' rule (eq. 12).** The detached posterior is

$$\pi(\text{OOD}\mid x_i) = \frac{\pi_{\text{ood}}\mathcal{N}(s_i\mid \mu_{\text{ood}},\sigma_{\text{ood}}^2)}{\sum_{c}\pi_c\mathcal{N}(s_i\mid \mu_c,\sigma_c^2)} \in [0,1].$$

This is "of all the ways score $s_i$ could have arisen, what share is explained by the OOD bell?" It is **soft** (a probability, not a 0/1 split), and **never optimized** — it only _weights_ the loss, which avoids the brittle threshold errors of hard split-and-oppose at the overlap region.

---

## C. Depth / Trap Questions (B-vs-A discriminators)

### C8. AUROC = 0.5 — what does that mean geometrically?

AUROC has a clean meaning: $\text{AUROC} = P\big(E(x_{\text{OOD}}) > E(x_{\text{ID}})\big)$ — the probability that a random csOOD input outranks (here, has higher energy than) a random csID input. It is **threshold-free** and **base-rate-free**, so it measures the _intrinsic separability_ of the two energy distributions.

- **1.0** = perfectly separated (some threshold splits them with zero error).
- **0.5** = the two energy distributions **completely overlap**; ranking is no better than a coin flip; _no_ threshold separates them — the detector is useless.

"csOOD energy ≈ csID energy" is exactly the maximal-overlap case, so AUROC heads toward the 0.5 floor. AUROC collapsing is the operational reading of "the energy gap (eq. 7) closed."

---

### C9. If the scorer is frozen, the scores never change — so isn't pooling them up to step $t$ useless?

**No — and the reason is a statistics point, not a value-of-the-score point.**

Pooling is _not_ re-scoring the same inputs repeatedly. The scorer $\theta_0$ is fixed, but **each batch brings new, different inputs**. So $\mathcal{S}_t$ accumulates the scores of $t\times N$ _distinct_ samples, not one sample seen $t$ times.

What EM estimates is the _parameters of the two bells_ — properties of the score _distribution_ — and you estimate a distribution better with more independent samples. Fitting on one batch (≈100 scores per component) gives noisy means/variances that can mislocate or collapse the bells; fitting on the growing pool sharpens them.

Crucially, **the frozen scorer is what _licenses_ pooling**: because $s(\cdot)$ doesn't drift, scores from batch 1 and batch 50 are drawn from the _same_ fixed distribution, so combining them is statistically valid ("the pool is unbiased"). Pooling the _energy_ score would be illegitimate — those come from a drifting distribution.

_Analogy:_ to estimate average human height, measuring one person 100 times adds nothing (your worry), but measuring 100 different people beats measuring 5. Pooling is the latter; the frozen scorer guarantees they're all from the same population.

**Corollary (C9b):** as $t$ grows, $|\mathcal{S}_t|\uparrow$ → EM fit converges toward the true two-component structure → the posterior becomes **better calibrated**. Caveat: "more accurate" means closer to the _true_ posterior, not more _confident_ — inputs in the genuine overlap region (Fig. 8) correctly stay near 0.5. This is exactly why the **warm-up** exists: early on the pool is tiny and the posterior is unreliable, so NOVA-TTA ramps the learning rate linearly over the first $K$ steps to avoid acting hard on a bad early posterior.

---

### C10. Prototype vs. centroid — what's the difference, and which does the absorption argument use?

- **Class prototype** = the frozen classifier weight vector $w_k$. A _learned_ direction; the logit $\psi_k = w_k^\top g_\theta(x)+b_k$ is large when the embedding points along $w_k$. The **two-levers / re-alignment** argument is about angle to the _prototype_.
- **Centroid** = the _mean embedding_ of a clean class — a statistic of actual data, not a learned weight. The **absorption** argument (distance 2.84→2.36) is about distance to the _centroid_.

They both mark "where a class lives" and often point similar ways, but don't conflate them: prototype = weight $w_k$; centroid = mean of features.

---

### C11. NOVA-TTA wins on 14/15 corruptions. What happens on `glass_blur`, and why?

`glass_blur` is the **one exception**: Tent actually _gains_ AUROC there (0.64→0.75) and ends above NOVA-TTA (0.63→0.70). Reason: NOVA-TTA's entire edifice rests on the **frozen alignment score being discriminative at $t=0$**. On `glass_blur` that score barely separates the populations to begin with, so the artificially induced norm margin has _no sufficient foundation_ to build on. (Accuracy still holds, though.)

This is the honest "weakest link": NOVA-TTA is only as good as the frozen scorer's $t=0$ separation. On Rome-5 the same pattern appears — `glass_blur` shows the smallest gain (+0.01), again the corruption with the weakest frozen signal.

---

### C12. Why an L1 norm penalty rather than L2?

Both shrink the norm when minimized; L1 is more aggressive and stable for this purpose. L1's gradient has _constant magnitude_ regardless of coordinate size, so it pushes norms down steadily and drives many coordinates toward zero — forceful, non-vanishing suppression. Consistent with the results: under NOVA-TTA the **L1 gap swings hardest** (−1.9→12.1, vs L2 0.35→2.75), the signature of strong L1-driven norm suppression on csOOD.

---

## D. Critique / Limitations (very common in orals)

Be ready to critique the paper yourself — it reads as understanding, not disloyalty.

1. **No head-to-head against UniEnt.** UniEnt/UniEnt+ is the closest prior method and is _described_ and decomposed into the same pipeline, but never _empirically compared_. The conclusion explicitly lists this as the remaining future work. NOVA-TTA's claimed improvements over UniEnt (pooled history for the posterior; locating the failure in affine geometry rather than the split) are argued, not benchmarked.
2. **Dependence on the frozen scorer's $t=0$ separation.** The whole method fails gracefully exactly where the frozen alignment signal is weak (`glass_blur`). It's a single point of failure.
3. **Scale and scope.** Everything is CIFAR-10 scale, one architecture (WideResNet-40-2), one source-training recipe (AugMix). No evidence it scales to larger label sets or backbones.
4. **Two-Gaussian assumption.** The posterior assumes the scores split into exactly two Gaussian components. If the OOD set is heterogeneous (several novel types) or the score distribution is skewed/multimodal, the GMM may be misspecified.
5. **The Rome-5 failure is milder, partly by construction.** Under Rome-5 Tent barely drifts (mean 0.74→0.73). The paper attributes this to (a) Rome scenes being semantically closer to CIFAR than SVHN digits and (b) the much shorter stream ($T=20$ vs 80) and lower csOOD fraction ($\alpha=0.125$). So Rome-5 confirms the _direction_ of the effect but is not an equally stressful test of the failure — NOVA-TTA still clearly wins (0.75→0.84 mean), but Tent's collapse is muted mostly because the stream is short.
6. **Draft artifacts.** §5.3 still contains an unfinished editorial note (an uncited "norm gap is a strong OOD signal" reference to add). Minor, but a careful reader will spot it.

---

# PART II — Appendix: Foundational Concepts

_The machinery the paper assumes, built up from scratch. Use this to shore up any answer in Part I._

## II.1 Why are the softmax outputs $p_k(x)$ "the posterior" $P(y=k\mid x)$?

The shape alone isn't enough (any normalized vector sums to 1). Two things justify it:

**(a) Cross-entropy training pins it to the true posterior.** Training minimizes $-\log p_y(x)$. For fixed $x$, the expected loss is the cross-entropy between the _true_ conditional $P(\cdot\mid x)$ and the model's $p(x)$, which decomposes as

$$\mathbb{E}_{y\sim P(\cdot\mid x)}[-\log p_y(x)] = H(P(\cdot\mid x)) + D_{\mathrm{KL}}\big(P(\cdot\mid x),|,p(x)\big).$$

The first term is model-independent, so minimizing the loss = minimizing the KL, which is 0 iff $p(x)=P(\cdot\mid x)$. With enough data/capacity, the softmax output converges to the genuine posterior.

**(b) Softmax form = Bayes' rule on logits.** If the logit is the log-joint $\psi_k = \log p(x,y=k)$ (up to a class-independent constant that cancels), then

$$\frac{e^{\psi_k}}{\sum_j e^{\psi_j}} = \frac{p(x,y=k)}{\sum_j p(x,y=j)} = P(y=k\mid x).$$

**Crucial caveat (this is the seed of the whole paper):** this justification holds only on the _training distribution_. Off-distribution — under shift, and especially for genuine OOD inputs that have no true class in the label set — the softmax need not reflect any meaningful posterior. Entropy minimization treats $p(x)$ as a trustworthy posterior and sharpens it; harmless for csID, actively harmful for csOOD where the "posterior" is fiction.

## II.2 Product rule and Bayes' rule

**Product rule** (definition of conditional probability, rearranged):

$$P(x\mid y=k) = \frac{P(x,y=k)}{P(y=k)} \Longrightarrow P(x,y=k)=P(x\mid y=k)P(y=k).$$

The joint can be factored _two ways_; setting them equal gives **Bayes**:

$$P(x,y=k)=P(y=k\mid x)P(x)=P(x\mid y=k)P(y=k) \Longrightarrow P(y=k\mid x)=\frac{P(x\mid y=k)P(y=k)}{P(x)}.$$

The "joint over marginal" form $\dfrac{p(x,y=k)}{\sum_j p(x,y=j)}$ is identical (numerator = product rule; denominator = marginalization $P(x)=\sum_j p(x,y=j)$). It's written this way because it maps **term-for-term** onto the softmax.

## II.3 Shannon entropy as a confidence measure

$$H(p)=-\sum_k p_k\log p_k = \mathbb{E}_{k\sim p}[-\log p_k] = \text{average "surprise."}$$

- One-hot $p=(1,0,\dots)$: $H=0$ (minimum) — perfectly peaked/confident.
- Uniform $p=(1/K,\dots)$: $H=\log K$ (maximum) — perfectly flat/uncertain.

So $H$ ranges $[0,\log K]$ and "peakedness" = "low $H$." The log is singled out because it makes independent surprises _add_: $-\log(pq)=-\log p-\log q$. Tent minimizing $H$ = forcing $p$ peaked = forcing one logit to dominate (link to §4.1).

## II.4 Batch normalization: what "standardize each channel" means

A conv feature map is (N × C × H × W). BN computes a **separate** mean/variance **per channel $c$**, pooling over all spatial positions _and_ all images in the batch:

$$\mu_c=\frac{1}{NHW}\sum_{n,h,w} z_{n,c,h,w},\qquad \sigma_c^2=\frac{1}{NHW}\sum_{n,h,w}(z_{n,c,h,w}-\mu_c)^2,$$

then standardizes channel $c$ with _its own_ $\mu_c,\sigma_c$ (mean 0, var 1), and re-scales by **learned per-channel** $(\gamma_c,\beta_c)$:

$$\text{BN}(z)_c=\gamma_c\frac{z_c-\mu_c}{\sigma_c}+\beta_c.$$

Per-channel because different filters live on different scales; the channel is the meaningful unit. Key split for the paper: $(\mu_\mathcal{B},\sigma_\mathcal{B})$ are _data statistics_ (recomputed, never learned); $(\gamma,\beta)$ are _learned parameters_ — and **the only thing Tent adapts**.

## II.5 Why "Tent adapts only $(\gamma,\beta)$" ⟹ "look at last-layer geometry"

The logic chain:

1. Tent adapts only $(\gamma,\beta)$, which live _inside_ the backbone $g_\theta$.
2. So its only effect is to change the **embedding** $g_\theta(x)$ — it can't touch the frozen classifier $(W,b)$.
3. The logit is a _frozen_ linear readout: $\psi_k=w_k^\top g_\theta(x)+b_k$.
4. Decompose the winning logit by the dot-product identity:

$$\psi_{c^*}=\underbrace{|w_{c^*}|}_{\text{frozen}}\underbrace{|g_\theta(x)|\cos\varphi_{c^*}}_{\text{all Tent can move}}+\underbrace{b_{c^*}}_{\text{frozen}}.$$

The only movable parts are the embedding's **length** $|g_\theta(x)|$ and its **angle** $\varphi_{c^*}$ to the prototype. A frozen linear classifier is blind to anything else about the embedding. **Therefore every effect of adaptation must be a change in norm or angle** — geometry is the _complete_ language for what Tent does. This tight constraint is what makes "look at the last layer" sufficient rather than incomplete.

## II.6 The two levers (eq. 8)

$$\psi_{c^*}(x)=|w_{c^*}|,|g_\theta(x)|\cos\varphi_{c^*}+b_{c^*}.$$

- **Norm inflation:** $|g_\theta(x)|\uparrow$ at fixed angle.
- **Re-alignment:** $\varphi_{c^*}\downarrow$ (rotate toward $w_{c^*}$) at fixed length.

Both raise the dot product identically, so the logit alone can't tell them apart — hence the empirical question of §5: _which_ lever does Tent use, and do csID and csOOD move along the same one?

## II.7 Energy-based OOD detection

**OOD detection** = a binary "known vs novel" gate on top of the classifier: compute a score $s(x)$ high for ID, low for novel, then threshold.

**Energy score** $E(x)=-\log\sum_k e^{\psi_k}$ is (negative) log-sum-exp of the logits ≈ $-\max_k\psi_k$. Uses **raw logits**, not softmax probabilities — that's the point. ID inputs excite large logits → low energy; novel inputs → small logits → high energy. Detection rule: **low energy = ID, high energy = OOD** (eq. 7). Called "energy-based" because $\sum_k e^{\psi_k}$ is the unnormalized density the classifier implicitly defines; low energy = high density = plausible. Fragile precisely because it reads absolute logit scale, which entropy minimization inflates.

## II.8 The §5.2 note: "angularly nearest ≠ predicted class"

Two "nearest class" notions differ:

- **Angularly nearest:** $\arg\max_k\cos\varphi_k$ — pure direction, ignores $|w_k|$ and $b_k$.
- **Predicted class $\hat y$:** $\arg\max_k\psi_k=\arg\max_k(|w_k||g_\theta|\cos\varphi_k+b_k)$ — includes per-class magnitude and bias.

A longer $|w_k|$ or larger $b_k$ can make a class win the logit even with a worse angle. (The common factor $|g_\theta(x)|$ can't break the tie since it scales all classes equally.) The max-cosine metric strips out $|w_k|,b_k$ on purpose, to be a **pure, norm-free angular probe**. Keeping these two notions distinct is what lets §5.3 show the two cosines _diverging_ (max cosine ↑ while source-class cosine ↓) — the signature of angular relabelling.

## II.9 AUROC, fully

ROC sweeps the threshold $\tau$, plotting true-positive vs false-positive rate; AUROC is the area under it, and equals $P(E_{\text{OOD}}>E_{\text{ID}})$. It is threshold-free and base-rate-free, measuring intrinsic separability. 1.0 = perfect, 0.5 = full overlap / useless, <0.5 = anti-correlated (just flip the rule). It's the scalar reading of the eq. 7 gap.

## II.10 Gradient descent = minimizing the loss

$\theta_t=\theta_{t-1}-\eta\nabla_\theta\mathcal{L}$. The gradient points uphill (steepest _increase_), so $-\nabla$ points downhill. First-order: $\mathcal{L}(\theta_t)\approx\mathcal{L}(\theta_{t-1})-\eta|\nabla\mathcal{L}|^2\le\mathcal{L}(\theta_{t-1})$. So each step lowers $\mathcal{L}$. For Tent, $\mathcal{L}$ = mean batch entropy; one step per batch (descent, not full minimization). Entropy works as a _label-free_ loss (needs only $p(x)$) — that's what makes TTA possible. The danger: the same step is applied to _every_ input including csOOD (uniform objective).

## II.11 Why the L1 penalty "induces an energy margin beyond the baseline"

Minimizing $\pi_{\text{OOD}}\lambda|g_{\theta_t}|_1$ shrinks likely-csOOD embedding norms → smaller csOOD logits → larger $E$ (higher energy) → bigger gap to csID (held low by the entropy term). "Margin" = the deliberately enforced energy gap. "Beyond the baseline" is the subtle part: it's **constructive, not just defensive** — NOVA-TTA shrinks csOOD norms _below their natural level_, manufacturing a gap larger than the source model's, so AUROC rises _above_ 0.79 (to 0.93), not merely "stops falling." Evidence: norm gaps blow open (L2 0.35→2.75, L1 −1.9→12.1).

---

# PART III — One-Page Cheat Sheet

## Key equations

|Eq|Meaning|
|---|---|
|$\psi_k=w_k^\top g_\theta(x)+b_k$|logit = frozen linear readout of embedding|
|$p_k=e^{\psi_k}/\sum_j e^{\psi_j}$|softmax (shift-invariant in logits)|
|$H(p)=-\sum_k p_k\log p_k$|entropy; Tent's objective; 0=peaked, $\log K$=flat|
|$\theta_t=\theta_{t-1}-\eta\nabla_\theta\frac1N\sum H(p)$|Tent: one entropy-descent step/batch, on $(\gamma,\beta)$ only|
|$E(x)=-\log\sum_k e^{\psi_k}$|energy score; **absolute**-magnitude-dependent|
|$\mathbb{E}_{\text{OOD}}[E]>\mathbb{E}_{\text{ID}}[E]$|detection assumption (gap Tent erases)|
|$\psi_{c^*}=\|w_{c^*}\|g_\theta\|\cos\varphi_{c^*}+b_{c^*}$|two levers: norm × angle|
|$s_i=\max_k\frac{g_{\theta_0}(x_i)\cdot w_k}{\|g_{\theta_0}(x_i)\|w_k\|}$|NOVA score: frozen, norm-invariant max-cosine|
|$\mathcal{L}_t=\frac1N\sum_i[\pi_{\text{ID}}H(p_i)+\pi_{\text{OOD}}\lambda\|g_{\theta_t}(x_i)\|_1]$|NOVA loss: entropy(ID) + L1(OOD), soft-gated|

## The logical spine (memorize this order)

1. Tent minimizes entropy → widens winning-logit gap → (frozen classifier) inflates absolute logit scale.
2. Energy reads absolute scale → inflating csOOD logits (uniform objective) drops csOOD energy → gap closes → AUROC falls.
3. Which lever? **Norm acquitted** (gap _widened_, would help). **Angle convicted**: csOOD max-cosine 0.40→0.57 (collapses gap), source-cosine 0.40→0.27 (angular relabelling), absorbed into centroids 2.84→2.36, confidence →0.89.
4. Surviving signal = frozen max-cosine (norm-invariant, stationary, separates at $t=0$).
5. NOVA-TTA: score with frozen max-cosine → GMM+EM on pooled scores → soft Bayes posterior → split loss (entropy on ID, **L1 norm penalty on OOD**).
6. Can't fix angle (frozen prototypes) → fix **norm** instead → manufactures energy margin → AUROC 0.79→**0.93** at matched accuracy.

## Headline numbers

|Quantity|Tent|NOVA-TTA|
|---|---|---|
|AUROC (gaussian_noise, SVHN-C)|0.79 → 0.65|0.79 → **0.93**|
|AUROC mean, 15 corruptions (SVHN-C)|0.80 → 0.66 (−0.14)|0.80 → **0.90** (+0.10)|
|csID accuracy mean (SVHN-C)|0.82 → 0.84|0.82 → **0.85**|
|AUROC mean, 15 corruptions (Rome-5)|0.74 → 0.73|0.75 → **0.84** (+0.09)|
|L2 / L1 norm gap|widens weakly / negative|**0.35→2.75 / −1.9→12.1**|
|csOOD max-cosine|0.40 → 0.57|0.40 → 0.48 (mild)|
|csOOD dist. to centroid|2.84 → 2.36 (absorbed)|2.83 → 2.87 (un-absorbed)|
|csOOD confidence|0.70 → 0.89|0.70 → 0.63|

## Setup facts

- Backbone: **WideResNet-40-2**, AugMix-trained, from RobustBench; $d=128$, $K=10$.
- ID stream: **CIFAR-10-C** (15 corruptions). OOD sources: **SVHN-C** and **Rome-5-C**.
- SVHN-C regime: $\alpha=0.5$, $N=200$, $T=80$. Rome-5 regime: $\alpha=0.125$, $N=200$, $T=20$ (smaller pool → shorter, sparser, zero-repeat).
- $t=0$ baseline = **BN-Adapt** (BN stats adapted, no gradient step), AUROC ≈ 0.79.
- Tent adapts **only BN affine $(\gamma,\beta)$**; conv weights + linear layer frozen; BN stats recomputed per batch.

## Three contributions (how to state them)

1. **Evaluation pipeline** — a two-phase, time-tracking protocol: adapt on a stream of small batches to get iterates $\theta_t$, freeze each and evaluate on a fixed held-out set, so metric trajectories are comparable across $t$ and isolate true parameter drift from noisy batch statistics.
2. **Analysis** — a geometric account of why closed-set TTA breaks open-set detection: the damage is _angular_ (re-alignment/absorption), not norm.
3. **Method** — NOVA-TTA: frozen norm-invariant scorer + soft GMM posterior + split loss that fixes detection via the norm lever it can control.

### WideResNet-40-2

![[{31ADC8C4-87BB-4066-9A80-D879F54849C1}.png]]

![[{0319B3AA-4D41-4E1D-9ADB-2E0B507A9435}.png]]
