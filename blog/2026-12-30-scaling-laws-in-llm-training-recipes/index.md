---
title: "Scaling laws for language models (4): Training recipes"
publishDate: '2026-12-30'
tags: [llm, optimization]
language: en
series: "Scaling laws for language models"
seriesOrder: 4
draft: false
---

Once a target model size $N$ and token budget $D$ are set, you cannot grid-search hyperparameters at target scale, so you test them on a small pilot model first. To check whether that recipe holds as scale grows, you run at least three geometrically spaced $(N, D)$ rungs—since two points always form a line—and then verify that the target run lands on the extrapolated validation negative log-likelihood (NLL) trend across training FLOPs $C \approx 6ND$.

<figure>
  <img src="/blog/post/20261230/scaling-ladder-loss-check.svg" alt="Schematic log-log plot of validation NLL versus training FLOPs C at fixed TPP. Pilot rungs at 100M, 300M, and 900M define a power-law line extrapolating to the expected target NLL, while a second dashed curve bending upward above the line illustrates recipe drift." style="display: block; width: 100%; max-width: 720px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">What a pilot ladder should produce (schematic, not fitted to a specific run): a clean power-law trend across pilot rungs at fixed tokens per parameter (TPP) that predicts the target NLL, plus an early warning if larger rungs drift upward above the trend.</figcaption>
</figure>

Getting that curve follows a four-step workflow: build a small scaling ladder, tune hyperparameters on the cheapest rung, verify transfer rules on larger rungs, and launch the target run.

<figure>
  <img src="/blog/post/20261230/scaling-ladder-transfer.svg" alt="Four-step left-to-right process diagram: (1) Design a three-rung scaling ladder (100M/2B, 300M/6B, 900M/18B spanning training FLOPs with fixed TPP, aspect ratio, and context length), (2) Tune batch size, peak LR and optimizer, WSD LR scheduling, and stability on the 100M rung, (3) Transfer and verify across 300M and 900M grouped by what grows with N, what grows with D and B, and what to monitor or re-check, and (4) Launch the full-scale target run." style="display: block; width: 100%; max-width: 720px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Four-step training-recipe workflow from a 100M–900M pilot ladder to the target run. Neutral panels show design, tuning, and scaling rules; red marks checks that require direct monitoring or re-verification.</figcaption>
</figure>

---

## Designing a scaling ladder

A scaling ladder only yields a reliable trend if every rung keeps three experimental controls consistent:

- **Total $N$, full FLOPs, and matched $\mathrm{TPP}$.** Count embeddings in $N$ (matching Part 2's convention; note that Porian et al.<sup class="cite">[<a href="#ref-1">1</a>]</sup> instead use $N_P$, excluding input embeddings while keeping the output head), track full training FLOPs, and hold $\mathrm{TPP} = D / N$ fixed across rungs (typically $\ge 20$ if data allows).
- **Consistent aspect ratio.** Keep the width-to-depth ratio $d_{\mathrm{model}} / n_{\mathrm{layer}}$ in a narrow band (32–64 in *Resolving Discrepancies in Compute-Optimal Scaling of Language Models*<sup class="cite">[<a href="#ref-1">1</a>]</sup>, Porian et al., 2024)—or hold depth fixed and scale width alone when isolating maximal update parametrization ($\mu$P) width transfer.
- **Fixed context length.** Hold sequence length constant across rungs so token-level batch statistics and attention compute remain comparable.

---

## Tuning on the smallest rung

Tune broadly on the smallest rung (e.g., 100M / 2B tokens) in four steps:

1. **Batch size $B$ (tokens per update).**
   - Define the critical batch size $B_{\mathrm{crit}}$ as the batch size where data-parallel efficiency begins to drop off (*An Empirical Model of Large-Batch Training*<sup class="cite">[<a href="#ref-2">2</a>]</sup>, McCandlish et al., 2018).
   - When compute is tight, fix $B < B_{\mathrm{crit}}$ (staying above the small-batch degradation region $B_{\mathrm{opt}}$).
   - When wall-clock speed matters, push $B$ toward $B_{\mathrm{crit}}$.

2. **Peak LR and optimizer.**
   - Sweep peak $\eta$ in $2\times$ steps near an empirical starting point—for example, *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*<sup class="cite">[<a href="#ref-3">3</a>]</sup> fits $\eta_{\mathrm{opt}}(C) = 0.3118\,C^{-0.1250}$ (fitted under non-embedding FLOPs $C = MD$, useful as an order-of-magnitude starting point).
   - Fix AdamW $\beta_1 = 0.9$, and raise $\beta_2$ ($0.95 \to 0.99\text{–}0.999$) for small batches<sup class="cite">[<a href="#ref-1">1</a>]</sup> to preserve its token half-life $t_2 = B \ln(1/2) / \ln \beta_2$ (*Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful*<sup class="cite">[<a href="#ref-4">4</a>]</sup>, Marek et al., 2025).

3. **WSD LR scheduling: warmup–stable–decay.**
   WSD shares one constant-LR run across horizons and branches a short cooldown for each, avoiding a full re-run whenever the token budget changes.

   <figure>
     <img src="/blog/post/20261230/wsd-schedule.svg" alt="Schematic learning-rate schedule comparing warmup–stable–decay (WSD) with cosine decay. WSD shares one linear warmup and constant stable phase at peak learning rate, branching three 1 - sqrt(u) cooldowns to zero at horizons D_1, D_2, and D_3, whereas cosine decay commits to a single fixed horizon D_3." style="display: block; width: 100%; max-width: 720px; height: auto; margin: 0 auto;" />
     <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Warmup–stable–decay (WSD) versus fixed-horizon cosine decay. One shared stable trajectory branches separate 1 − √<em>u</em> cooldowns (over cooldown progress <em>u</em> ∈ [0, 1]) at horizons <em>D</em><sub>1</sub>, <em>D</em><sub>2</sub>, and <em>D</em><sub>3</sub>.</figcaption>
   </figure>

   - Scale warmup tokens $\propto N_P$ (linear parameters including the output head)<sup class="cite">[<a href="#ref-1">1</a>]</sup> so warmup stays proportional on small rungs.
   - Hold the LR constant after warmup, then apply a cooldown of up to $10\text{–}20\%$ using $1 - \sqrt{u}$ over $u \in [0, 1]$ (*Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*<sup class="cite">[<a href="#ref-5">5</a>]</sup>, Hägele et al., 2024)—matching cosine decay (to 10%, or to zero in their ablation) without restarting from scratch for each horizon $D$.

4. **Stability.**
   - *Gradient clipping $c$:* apply global norm clipping (*On the difficulty of training Recurrent Neural Networks*<sup class="cite">[<a href="#ref-6">6</a>]</sup>, Pascanu et al., 2013), starting near the common LLM default $c = 1.0$<sup class="cite">[<a href="#ref-3">3</a>]</sup>, and in practice log pre-clip norms and clip rate to catch spikes.
   - *Weight decay $\lambda$:* used even in 1-epoch runs (often starting near $0.1$) to control weight norms and set AdamW's update-averaging timescale $\tau = B / (\eta \lambda D)$ (*Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training*<sup class="cite">[<a href="#ref-7">7</a>]</sup>, Bergsma et al., 2025).
   - *Dropout:* typically kept at $0$ in 1-epoch LLM pre-training; when repeating data across epochs, ablate dropout directly on validation loss (*To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis*<sup class="cite">[<a href="#ref-8">8</a>]</sup>, Xue et al., 2023).

---

## Transferring to larger rungs and the target run

Once 100M is tuned, what you adjust on 300M, 900M, and the target run depends on which axis is growing:

1. **As model size $N$ grows (width $d$, depth $L$).**
   The core goal is to keep layer activation updates $\Delta W x$ (and cumulative residual updates across depth) at $\Theta(1)$ as the model grows.
   - *Peak LR transfer for SP:* under standard parametrization (one LR for all layers), optimal peak LR shrinks roughly as the heuristic $\eta \propto 1/d$ with width $d$—fit the exact power law across the ladder (for example, $\mathrm{LR} \propto N^{-0.36}$ at fixed aspect ratio in Porian et al.<sup class="cite">[<a href="#ref-1">1</a>]</sup>, or $\eta_{\mathrm{opt}}(C)$ in *DeepSeek LLM*<sup class="cite">[<a href="#ref-3">3</a>]</sup>).
   - *Peak LR transfer for $\mu$P* (*Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*<sup class="cite">[<a href="#ref-9">9</a>]</sup>, Yang et al., 2022): keeps $\Delta W x = \Theta(1)$ so one base LR $\eta_{\mathrm{base}}$ transfers zero-shot across width.
     - Input embeddings & biases (no sum over $d$): keep their LR fixed.
     - Hidden & output layers (sum over $d$): scale AdamW LR by $1/d$, output init variance by $1/d^2$, and attention by $1/d$.
   - *Residual adjustment (across depth $L$):* scaling residual branches by $1/\sqrt{L}$ (*Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit*<sup class="cite">[<a href="#ref-10">10</a>]</sup>, Bordelon et al., 2023)—together with $1/\sqrt{L}$ Adam LR in Depth-$\mu$P (*Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks*<sup class="cite">[<a href="#ref-11">11</a>]</sup>, Yang et al., 2023)—controls cumulative updates across depth, though multi-layer Transformers can still drift as depth grows.
   - *Warmup:* scale warmup tokens $\propto N_P$<sup class="cite">[<a href="#ref-1">1</a>]</sup>.

2. **As token budget $D$ (and batch size $B$) grows.**
   - *Batch size $B$:* lower target NLL raises $B_{\mathrm{crit}}$<sup class="cite">[<a href="#ref-2">2</a>]</sup>, and in practice $B_{\mathrm{opt}} \propto D^{0.383}$ (roughly $2.4\times$ larger per $10\times$ more tokens) with $B_{\mathrm{crit}} \propto D_{\min}^{0.462}$<sup class="cite">[<a href="#ref-7">7</a>]</sup>. You can hold $B$ fixed across pilot rungs while it stays inside $B_{\mathrm{opt}} \le B \le B_{\mathrm{crit}}$, then scale it up for the target run.
   - *Weight decay $\lambda$:* many practical recipes keep $\lambda \approx 0.1$ fixed, but *Power Lines*<sup class="cite">[<a href="#ref-7">7</a>]</sup> shows that fixed $\lambda$ degrades loss when $B$, $\eta$, or $D$ shifts substantially—optimally, adjust $\lambda$ to track $\tau_{\mathrm{opt}} = B / (\eta \lambda D) \propto \mathrm{TPP}^{-0.527}$ (linear in $B$ at fixed $N, D, \eta$; $D^{-0.473}$ at fixed $N, B, \eta$).
   - *AdamW $\beta_2$:* keep $\beta_1 = 0.9$ fixed, and whenever $B$ changes preserve the second-moment token half-life via $\beta_{2,\mathrm{new}} = \beta_{2,\mathrm{old}}^{\,B_{\mathrm{new}} / B_{\mathrm{old}}}$<sup class="cite">[<a href="#ref-4">4</a>]</sup>.
   - *Cooldown (WSD):* use a $\le 20\%$ $1 - \sqrt{u}$ cooldown fraction at the target horizon $D$ (longer runs can often use a smaller fraction, down toward $5\%$)<sup class="cite">[<a href="#ref-5">5</a>]</sup>.

3. **What still needs direct monitoring or re-checking.**
   - *LR alignment & depth drift:* verify $\mu$P on 300M and 900M with a coordinate check and short LR sweeps after cooldown to confirm $\eta_{\mathrm{base}}$ has not drifted.
   - *Gradient spikes:* track pre-clip gradient norms and clip rates throughout the target run.
   - *Multi-epoch repetition ($D > D_{\mathrm{unique}}$):* re-check weight decay and dropout directly on validation loss.

If the 900M rung bends upward above the expected NLL trend, diagnose the drift before committing compute to the target run.

---

## References

<ol class="references">
  <li id="ref-1">Tomer Porian, Mitchell Wortsman, Jenia Jitsev, Ludwig Schmidt, and Yair Carmon. <a href="https://arxiv.org/abs/2406.19146">Resolving Discrepancies in Compute-Optimal Scaling of Language Models</a>. 2024.</li>
  <li id="ref-2">Sam McCandlish, Jared Kaplan, Dario Amodei, and the OpenAI Dota Team. <a href="https://arxiv.org/abs/1812.06162">An Empirical Model of Large-Batch Training</a>. 2018.</li>
  <li id="ref-3">DeepSeek-AI. <a href="https://arxiv.org/abs/2401.02954">DeepSeek LLM: Scaling Open-Source Language Models with Longtermism</a>. 2024.</li>
  <li id="ref-4">Martin Marek, Sanae Lotfi, Aditya Somasundaram, Andrew Gordon Wilson, and Micah Goldblum. <a href="https://arxiv.org/abs/2507.07101">Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful</a>. 2025.</li>
  <li id="ref-5">Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, and Martin Jaggi. <a href="https://arxiv.org/abs/2405.18392">Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations</a>. 2024.</li>
  <li id="ref-6">Razvan Pascanu, Tomas Mikolov, and Yoshua Bengio. <a href="https://arxiv.org/abs/1211.5063">On the difficulty of training Recurrent Neural Networks</a>. 2013.</li>
  <li id="ref-7">Shane Bergsma, Nolan Dey, Gurpreet Gosal, Gavia Gray, Daria Soboleva, and Joel Hestness. <a href="https://arxiv.org/abs/2505.13738">Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training</a>. 2025.</li>
  <li id="ref-8">Fuzhao Xue, Yao Fu, Wangchunshu Zhou, Zangwei Zheng, and Yang You. <a href="https://arxiv.org/abs/2305.13230">To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis</a>. 2023.</li>
  <li id="ref-9">Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao. <a href="https://arxiv.org/abs/2203.03466">Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer</a>. 2022.</li>
  <li id="ref-10">Blake Bordelon, Lorenzo Noci, Mufan Bill Li, Boris Hanin, and Cengiz Pehlevan. <a href="https://arxiv.org/abs/2309.16620">Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit</a>. 2023.</li>
  <li id="ref-11">Greg Yang, Dingli Yu, Chen Zhu, and Soufiane Hayou. <a href="https://arxiv.org/abs/2310.02244">Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks</a>. 2023.</li>
</ol>
