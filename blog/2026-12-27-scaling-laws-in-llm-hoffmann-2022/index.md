---
title: "Scaling laws for language models (2): Chinchilla (Hoffmann et al., 2022)"
publishDate: '2026-12-27'
tags: [llm]
language: en
series: "Scaling laws for language models"
seriesOrder: 2
draft: false
---

In practice, the total training compute budget is often fixed in advance. This leads to a central question: *given a fixed FLOPs budget, how should we trade off model size and the number of training tokens?* Equivalently,

$$
N_{\mathrm{opt}}(C), D_{\mathrm{opt}}(C) = \operatorname*{arg\,min}_{N, D \text{ s.t. } \mathrm{FLOPs}(N,D) = C} L(N, D),
\tag{1}
$$

where $N$ is the number of model parameters, $D$ is the number of training tokens, $C$ is the compute budget in FLOPs, and $L(N, D)$ is the final pre-training loss.

<figure>
  <img src="/blog/post/20261227/figure-1.png" alt="Log-log plot of model parameter count against training FLOPs, comparing Hoffmann et al.'s three approaches with Kaplan et al. (2020) and placing Chinchilla (70B) below Gopher (280B), GPT-3 (175B), and Megatron-Turing NLG (530B)." style="display: block; width: 70%; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Predicted compute-optimal model size as a function of training FLOPs across Hoffmann et al.'s three approaches and Kaplan et al. (2020), alongside existing large models. Reproduced from <a href="https://arxiv.org/pdf/2203.15556#page=2">Hoffmann et al. (2022), Figure 1</a>.</figcaption>
</figure>

In [Part 1](/blog/scaling-laws-in-llm-kaplan-2020), *Scaling Laws for Neural Language Models*<sup class="cite">[<a href="#ref-1">1</a>]</sup> concluded that most of any extra compute should go to larger models ($N_{\mathrm{opt}} \propto C^{0.73}$, $D_{\mathrm{opt}} \propto C^{0.27}$). In *Training Compute-Optimal Large Language Models*<sup class="cite">[<a href="#ref-2">2</a>]</sup>—better known as the Chinchilla paper—Hoffmann et al. (2022) revisit the same question and reach a different conclusion: **model size and training tokens should scale in equal proportions** ($N_{\mathrm{opt}} \propto C^{0.5}$, $D_{\mathrm{opt}} \propto C^{0.5}$).

---

## Estimating the optimal allocation

All three methods in the paper share the same setup and four basic assumptions. Unlike Part 1, Hoffmann et al. include embedding layers in both parameter count $N$ and FLOPs (Appendix F; their exact FLOP count stays within $0.99\text{–}1.10\times$ of $6ND$ in Table A4).

- **Power-law scaling.** Optimal allocation follows $N_{\mathrm{opt}} \propto C^a$ and $D_{\mathrm{opt}} \propto C^b$, ignoring potential curvature at large scales.
- **Single-epoch regime (infinite data).** Training data is not repeated, so smoothed training loss approximates test loss.
- **Cosine LR scheduling.** Each run decays the learning rate to $0.1\times$ its peak over a cosine cycle matched to its training length.
- **Heuristic auxiliary hyperparameters.** Batch size, peak learning rate, optimizer, and model shape are set via heuristics rather than jointly tuned.

Under these assumptions, Hoffmann et al. estimate $N_{\mathrm{opt}}(C)$ and $D_{\mathrm{opt}}(C)$ in three ways—fixing $N$ and varying $D$, fixing $C$ and varying $N$, and fitting $L(N, D)$ directly—all converging on roughly equal scaling.

### Approach 1: Fix model sizes and vary training tokens

The first approach fixes a family of model sizes (from 70M to over 10B parameters) and trains each model size $N$ over four different token horizons $D^{(N)}_1, \dots, D^{(N)}_4$ spanning a 16× range. For every run, the cosine learning rate schedule (decaying to $0.1\times$ peak LR) is matched to that run's training horizon.

<figure>
  <img src="/blog/post/20261227/figure-2.png" alt="Three panels showing all training loss curves versus FLOPs with their lower envelope (left), the fitted optimal model size versus FLOPs (center), and the fitted optimal token count versus FLOPs (right), projecting 67B parameters and 1.5T tokens at the Gopher budget." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Training loss curves and lower envelope across runs (left), and power-law fits for optimal model size (center) and training tokens (right). Reproduced from <a href="https://arxiv.org/pdf/2203.15556#page=5">Hoffmann et al. (2022), Figure 2</a>.</figcaption>
</figure>

After smoothing and interpolating each loss curve against FLOPs, Hoffmann et al. evaluate 1,500 logarithmically spaced FLOP budgets $C$ and extract the minimal-loss envelope across all runs:

$$
(N_{\mathrm{opt}}(C), D_{\mathrm{opt}}(C)) = \operatorname*{arg\,min}_{(N, D) \in \text{runs}:\; \mathrm{FLOPs}(N, D) = C} L(N, D).
$$

Notably, every point selected on this envelope falls within the **last 15% of its training run** (p. 5, Footnote 4)—suggesting that a cosine schedule should finish decaying near the target horizon to sit on the optimal frontier. Fitting power laws to the envelope points yields

$$
N_{\mathrm{opt}}(C) \propto C^{0.50}, \qquad D_{\mathrm{opt}}(C) \propto C^{0.50}.
$$

### Approach 2: IsoFLOP profiles

Instead of taking intermediate points along training curves, the second approach fixes **9 FLOP budgets** $C \in [6 \times 10^{18}, 3 \times 10^{21}]$ and varies model size $N$ up to 16B parameters. For each $(C, N)$, the token count $D$ is determined by $\mathrm{FLOPs}(N, D) = C$, the cosine cycle length is matched directly to $D$, and only the **final smoothed training loss** $L_{\mathrm{final}}(N; C)$ is recorded.

<figure>
  <img src="/blog/post/20261227/figure-3.png" alt="Three panels showing U-shaped IsoFLOP loss curves against parameter count with fitted parabolas (left), and power-law projections for optimal model size (center) and optimal training tokens (right), projecting 63B parameters and 1.4T tokens at the Gopher budget." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">IsoFLOP loss profiles with parabola fits (left), and power-law fits for optimal model size (center) and training tokens (right). Reproduced from <a href="https://arxiv.org/pdf/2203.15556#page=6">Hoffmann et al. (2022), Figure 3</a>.</figcaption>
</figure>

Plotting $L_{\mathrm{final}}(N; C)$ against $\log N$ for each fixed budget produces a clear U-shaped valley: models that are too small lack capacity, while models that are too large see too few tokens. Fitting a parabola to each valley gives $N_{\mathrm{opt}}(C) = \operatorname*{arg\,min}_N L_{\mathrm{final}}(N; C)$ and its corresponding $D_{\mathrm{opt}}(C)$. Fitting power laws across the 9 budgets yields

$$
N_{\mathrm{opt}}(C) \propto C^{0.49}, \qquad D_{\mathrm{opt}}(C) \propto C^{0.51}.
$$

Repeating the same IsoFLOP analysis on C4 ($a = 0.50, b = 0.50$) and GitHub code ($a = 0.53, b = 0.47$) gives nearly identical exponents (Appendix C, Table A2).

### Approach 3: Fit a parametric loss function

The third approach fits a single parametric model to all final losses from Approaches 1 and 2, then derives the compute-optimal frontier analytically:

$$
\hat{L}(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}.
\tag{2}
$$

Following a risk decomposition (Appendix D.2), $E$ represents the irreducible entropy of natural text, $A/N^{\alpha}$ captures finite-capacity approximation error, and $B/D^{\beta}$ captures finite-data (single-epoch) optimization error. Compared with Approaches 1 and 2, this adds two extra assumptions: the $N$- and $D$-dependent errors separate **additively with no interaction term** (motivated by dimension-free SGD convergence rates), and the analytical frontier below uses the **$C \approx 6ND$** approximation.

Hoffmann et al. fit $(E, A, B, \alpha, \beta)$ via L-BFGS by minimizing the Huber loss ($\delta = 10^{-3}$) on log loss:

$$
\min_{E, A, B, \alpha, \beta} \sum_{i} \operatorname{Huber}_{\delta}\!\left(\log \hat{L}(N_i, D_i) - \log L_i\right),
\tag{3}
$$

which gives (Appendix D.2, Eq. 10)

$$
\hat{L}(N, D) = 1.69 + \frac{406.4}{N^{0.34}} + \frac{410.7}{D^{0.28}}.
$$

<figure>
  <img src="/blog/post/20261227/figure-4.png" alt="Two panels showing IsoLoss contours and the linear compute-optimal frontier in log-log FLOPs versus model size space (left), and fitted IsoFLOP slices alongside empirical points (right), projecting a 40B model at Gopher compute." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Fitted parametric loss contours and efficient frontier (left), with IsoFLOP slices overlaid on empirical runs (right). Reproduced from <a href="https://arxiv.org/pdf/2203.15556#page=7">Hoffmann et al. (2022), Figure 4</a>.</figcaption>
</figure>

Minimizing $\hat{L}(N, D)$ subject to $C \approx 6ND$ yields closed-form power laws:

$$
N_{\mathrm{opt}}(C) = G\left(\frac{C}{6}\right)^a,
\qquad
D_{\mathrm{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^b,
\tag{4}
$$

where $G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha + \beta)}$, $a = \frac{\beta}{\alpha + \beta}$, and $b = \frac{\alpha}{\alpha + \beta}$.

<details>
<summary>Derivation</summary>

Substituting $D = C/(6N)$ into $\hat{L}(N, D)$ gives

$$
\hat{L}(N) = E + A N^{-\alpha} + B \left(\frac{6N}{C}\right)^{\beta}.
$$

Setting $\frac{d\hat{L}}{dN} = 0$ balances the marginal effects of model size and training tokens ($\alpha A N^{-\alpha} = \beta B D^{-\beta}$):

$$
-\alpha A N^{-\alpha - 1} + \beta B \left(\frac{6}{C}\right)^{\beta} N^{\beta - 1} = 0
\implies
N^{\alpha + \beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}.
$$

Raising both sides to $1/(\alpha + \beta)$ gives $N_{\mathrm{opt}}(C) = G(C/6)^a$ with $a = \beta/(\alpha + \beta)$, and substituting into $D = C/(6N)$ gives $D_{\mathrm{opt}}(C) = G^{-1}(C/6)^b$ with $b = \alpha/(\alpha + \beta)$.

</details>

In Table 2, this fit yields

$$
N_{\mathrm{opt}}(C) \propto C^{0.46}, \qquad D_{\mathrm{opt}}(C) \propto C^{0.54}.
$$

---

## Optimal allocation

The table below summarizes the scaling exponents from all three approaches (Table 2) alongside their projections at the compute budget of Gopher<sup class="cite">[<a href="#ref-3">3</a>]</sup>—DeepMind's 280B-parameter model trained on 300B tokens (Figures 2–4, $5.76 \times 10^{23}$ FLOPs).

<div style="width: fit-content; max-width: 100%; margin-inline: auto; overflow-x: auto;">

| Method | $a$ ($N_{\mathrm{opt}} \propto C^a$) | $b$ ($D_{\mathrm{opt}} \propto C^b$) | Gopher budget ($N_{\mathrm{opt}}$ / $D_{\mathrm{opt}}$) |
|:---|---:|---:|---:|
| 1. Minimum over training curves | 0.50 | 0.50 | 67B / 1.5T |
| 2. IsoFLOP profiles | 0.49 | 0.51 | 63B / 1.4T |
| 3. Parametric loss fit | 0.46 | 0.54 | 40B / — |
| Kaplan et al. (2020) | 0.73 | 0.27 | — |

</div>

For Approaches 1 and 2, equal scaling ($a \approx b \approx 0.5$) implies a roughly constant ratio of **~20 training tokens per parameter** (Table 3).

<details>
<summary>Why does Approach 3 predict a smaller model than Approaches 1 and 2?</summary>

Approach 3 predicts a smaller $N_{\mathrm{opt}}$ (40B vs. 63–67B) because the Huber loss down-weights noisier low-FLOP runs ($C \le 10^{21}$), placing more weight on the larger-scale, slightly curved frontier.

</details>

<details>
<summary>How do Hoffmann et al. explain the disagreement with Kaplan et al.?</summary>

Hoffmann et al. point to two main experimental differences behind the shift from $N_{\mathrm{opt}} \propto C^{0.73}$ to roughly $N_{\mathrm{opt}} \propto C^{0.5}$.

**Fixed learning rate schedule.** In Part 1, Kaplan et al.'s default setup used a fixed cosine decay schedule over 250k steps of 512 sequences × 1,024 tokens (roughly 130B tokens) across models. Hoffmann et al. vary cosine cycle length from 1× to 5× the target step count (decaying to $0.1\times$ peak LR, Appendix B) and find that approximately matching the schedule length to the number of training tokens yields the lowest final loss, while overshooting by more than 25% clearly degrades performance (Figure A1).

<figure>
  <img src="/blog/post/20261227/figure-a1.png" alt="Two-row grid of plots showing learning rate schedules, training loss, and C4 loss when the cosine cycle length is 1×, 1.1×, 1.25×, 1.5×, 2×, and 5× the target number of training steps. Longer cycles fail to decay the learning rate sufficiently and end with higher loss." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Learning rate schedule (left), training loss (center), and C4 loss (right) across cosine cycle lengths from 1× to 5× the target training horizon, shown for two step counts (top and bottom). Reproduced from <a href="https://arxiv.org/pdf/2203.15556#page=23">Hoffmann et al. (2022), Figure A1</a>.</figcaption>
</figure>

In Hoffmann et al.'s interpretation, reading intermediate losses at $D_0 \ll 130\text{B}$ along a fixed 130B-token schedule overestimates the loss achievable with a schedule tailored to $D_0$, underestimating the effectiveness of training on fewer tokens and tilting the fitted scaling toward larger models over more data.

**Model scale and frontier curvature.** Many runs in Kaplan et al. had fewer than 100M parameters, whereas most runs in Hoffmann et al. exceed 500M parameters and reach up to 16B. Hoffmann et al. also observe slight concavity in $\log N_{\mathrm{opt}}$ along the FLOP-loss frontier (Appendix E), meaning extrapolations from very small models can overestimate optimal model size at larger compute budgets.

</details>

### Validating with Chinchilla

To test these predictions at scale, Hoffmann et al. train **Chinchilla** (70B parameters, 1.4T tokens—the upper end of the 40–70B range) using the same training compute budget as Gopher (280B parameters, 300B tokens). Across language modeling and downstream benchmarks, the 4× smaller model consistently outperforms Gopher while also cutting fine-tuning and inference cost.

<div style="width: fit-content; max-width: 100%; margin-inline: auto; overflow-x: auto;">

| Benchmark | Gopher (280B, 300B) | Chinchilla (70B, 1.4T) |
|:---|---:|---:|
| WikiText-103 (ppl ↓) | 7.75 | 7.16 |
| MMLU (5-shot, 57 tasks) | 60.0% | 67.6% |
| BIG-bench (62 tasks) | 54.4% | 65.1% |
| LAMBADA (0-shot) | 74.5% | 77.4% |
| RACE-h (few-shot) | 71.6% | 82.3% |

</div>

The comparison is not strictly isolated to $(N, D)$: Chinchilla also switches from Adam to AdamW, keeps a float32 weight copy in the distributed optimizer state, removes NFKC normalization from the SentencePiece tokenizer, and adjusts MassiveText subset sampling (Section 4.1, Appendix G). Hoffmann et al. show in Appendix G that AdamW and the higher-precision optimizer state do improve loss on their own, though the 4× parameter reduction with 4.7× more tokens remains the primary shift.

---

## Takeaways

- **Scale $N$ and $D$ at roughly the same rate.** Rule of thumb: **~20 training tokens per parameter**.
- **Use IsoFLOP profiles in new settings.** Fixing several small compute budgets and fitting parabolas to final losses (Approach 2) is a clean, reproducible way to estimate scaling laws for a new domain.
- **Learning rate decay matters.** Match the cosine decay schedule to the training length; overshooting by more than 25% clearly degrades final loss.
- **We may need an even smaller $N$ in practice.**
  - At larger compute budgets, concavity in $\log N_{\mathrm{opt}}$ suggests scaling $D$ slightly faster than $N$.
  - Eq. (1) minimizes pre-training FLOPs only; accounting for inference cost further favors smaller models trained on more tokens.

### Caveats

- **Single-epoch assumption.** The scaling analysis assumes less than one epoch of data and leaves the multi-epoch regime unmodeled.
- **Other domains remain untested.** Beyond MassiveText, the paper checks C4 and GitHub code (Appendix C), but the exact ratio (such as ~20 tokens per parameter) is not verified for other modalities or domains.
- **Cosine schedules require knowing the training length upfront.** Because the decay horizon must roughly match the target token count (Appendix D.1, Footnote 10), extending a completed run later is awkward once the learning rate has already decayed.

---

## References

<ol class="references">
  <li id="ref-1">Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>. 2020.</li>
  <li id="ref-2">Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and Laurent Sifre. <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>. 2022.</li>
  <li id="ref-3">Jack W. Rae et al. <a href="https://arxiv.org/abs/2112.11446">Scaling Language Models: Methods, Analysis &amp; Insights from Training Gopher</a>. 2021.</li>
</ol>
