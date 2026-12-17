---
title: "Scaling laws for language models (1): Kaplan et al. (2020)"
publishDate: '2026-12-16'
tags: [llm]
language: en
series: "Scaling laws for language models"
seriesOrder: 1
draft: false
---

Recently, I started pretraining a limit order book (LOB) message generation model and found myself struggling with a few fundamental questions.

- Given a fixed parameter budget, how should I choose the depth and width of the model?
- How should I choose the batch size and learning rate?
- How much training data is enough for a model of a given size?
- Can I extrapolate the results of small-scale experiments to larger scales?

More broadly, how can I design scientifically sound experiments to support my claims? What makes a comparison between different model configurations fair? 

With limited compute, data, and time, it is hard to test everything. So I decided to study scaling laws for large language models and use them as a prior for my own experiments. Here, I begin with *Scaling Laws for Neural Language Models*<sup class="cite">[<a href="#ref-1">1</a>]</sup> by Kaplan et al. (2020). It’s a shame that I’m reading such an important paper this late in 2026, but better late than never.

---

## What are scaling laws?

A scaling law describes how model performance changes with scale. Kaplan et al. study how in-distribution test loss scales with three factors.

- $N$: Number of non-embedding parameters
- $D$: Dataset size in tokens
- $C$: Training compute in FLOPs

Let $L(\cdot)$ denote the in-distribution test loss when the factors shown in parentheses are finite and all other scale factors are assumed to be infinite. For example, $L(D)$ is the test loss for a finite dataset of $D$ tokens, assuming unlimited model size $N$ and training compute $C$. Surprisingly, language modeling performance improves smoothly and predictably as we scale up $N$, $D$, and $C$.

### Experimental setup

To study how $N$, $D$, and $C$ affect test loss, Kaplan et al. examine how sensitive their results are to model shape and adjust the learning rate for different model sizes.

- **Model shape.** At a fixed number of non-embedding parameters, performance varies little across a wide range of Transformer shapes (see [Appendix](#appendix)).
- **Learning rate.** Larger models require smaller learning rates to avoid divergence. For most runs, Kaplan et al. use the rule of thumb $\mathrm{LR}(N) \approx 0.003239 - 0.0001395\ln N$ (Appendix D.6, Eq. D.1).
- **Learning rate schedule.** The default schedule starts with a 3,000-step linear warmup followed by cosine decay to zero.
- **Batch size and training steps.** Unless otherwise specified, they train for 250k steps with a batch size of 512 sequences, each containing 1,024 tokens. This keeps the total number of tokens processed the same across models, while training compute varies with model size.

They then vary the constraints on $N$, $D$, and $C$ depending on the research question.

---

## Basic scaling laws

<figure>
  <img src="/blog/post/20261216/figure-1.png" alt="Three log-log plots of test loss against training compute, dataset size, and non-embedding parameter count. The fitted slopes are −0.050, −0.095, and −0.076, respectively." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Test loss as a function of training compute (left), dataset size (center), and model size (right). On logarithmic axes, the fitted power laws appear as straight lines. Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=3">Kaplan et al. (2020), Figure 1</a>.</figcaption>
</figure>

### $L(N)$: 10× parameters → 16% lower loss

The right panel of Figure 1 shows how test loss scales with the number of non-embedding parameters $N$ when both dataset size $D$ and training compute $C$ are sufficiently large.

$$
L(N) = \left(\frac{N}{N_c}\right)^{-0.076}, \quad N_c \approx 8.8 \times 10^{13}
\tag{1.1}
$$

Kaplan et al. train models of varying sizes to near convergence on the full WebText2 training set and fit the power law to their test losses.

### $L(D)$: 10× data → 20% lower loss

The middle panel of Figure 1 shows how test loss scales with dataset size $D$ when model size $N$ (708M non-embedding parameters in this experiment) and training compute $C$ are sufficiently large.

$$
L(D) = \left(\frac{D}{D_c}\right)^{-0.095}, \quad D_c \approx 5.4 \times 10^{13}
\tag{1.2}
$$

For each dataset size $D$, Kaplan et al. stop training when the test loss stops decreasing.

### $L(C)$: 10× compute → 11% lower loss

The dashed orange line in the left panel of Figure 1 shows how test loss scales with the minimum compute $C$ needed to reach it. Kaplan et al. assume a sufficiently large dataset, an optimally sized model, and a sufficiently small batch size.

$$
L(C) = \left(\frac{C}{C_c}\right)^{-0.050}, \quad C_c \approx 3.1 \times 10^8 \text{ PF-days}
\tag{1.3}
$$

I use the value of $C_c$ from [Eq. (1.3)](https://arxiv.org/pdf/2001.08361#page=4). The figure legend gives $2.3 \times 10^8$ PF-days for the same constant.

The optimal model size depends on the compute budget. Larger models require more compute per token but can achieve a lower test loss. 
Kaplan et al. approximate the total training compute as $C \approx 6NBS$, where $B$ is the number of tokens per batch and $S$ is the number of optimization steps. At a fixed batch size, for each budget $C$, they compare models at step $S \approx C/(6NB)$ and take the lowest test loss. These minima trace out the black curve in the left panel of Figure 1.

---

## $L(N,D)$: Finite model and dataset sizes

### Functional form

Assuming sufficient training compute, Kaplan et al. propose the following functional form for the early-stopped test loss.

$$
L(N,D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}
$$

Three assumptions motivate this choice.

1. **Rescaling of loss.** The functional form should allow the loss to be rescaled by a constant factor to account for changes in vocabulary size or tokenization.

   <details>
   <summary>Why would changing the tokenizer rescale the loss?</summary>

   Suppose two tokenizers split the same text $x$ into $T_1$ and $T_2$ tokens. If both models assign the same probability $P(x)$ to the text, the total negative log-likelihood is the same. What changes is the number of tokens we average it over.

   $$
   L_1 = -\frac{\log P(x)}{T_1}, \qquad
   L_2 = -\frac{\log P(x)}{T_2} = \frac{T_1}{T_2}L_1.
   $$

   For example, if the second tokenizer produces twice as many tokens, the loss per token is half as large.

   In practice, changing the tokenizer can also change how much text fits in the context window and how well the model predicts it. So this gives us some intuition for the constant factor, but it doesn't guarantee that the scaling exponents stay the same.

   </details>

2. **Consistency.** We should recover the scaling laws from the previous section as either $D$ or $N$ approaches infinity, i.e., $L(N,\infty) = L(N)$ and $L(\infty,D) = L(D)$.
3. **Analyticity.** For fixed $N$ and sufficiently large $D$, we should be able to expand the loss in integer powers of $1/D$.

   <details>
   <summary>Why expand the loss in powers of 1/D?</summary>

   Think of estimating a mean from $D$ independent samples, each with variance $\sigma^2$. The sample mean has variance $\sigma^2/D$. Kaplan et al. suggest that the extra loss from having a finite dataset might shrink at the same rate.

   $$
   L(N,D) = L(N,\infty) + \frac{a(N)}{D} + O(D^{-2})
   $$

   The authors note that this assumption is more speculative than the first two.

   </details>

### Fitting the scaling law

<figure>
  <img src="/blog/post/20261216/figure-9.png" alt="Early-stopped test loss versus model size for different dataset sizes (left) and the relative increase in loss due to limited data (right)." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Early-stopped test loss (left) and overfitting penalty (right). Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=11">Kaplan et al. (2020), Figure 9</a>.</figcaption>
</figure>

For each combination of model size $N$ and dataset size $D$, Kaplan et al. train the model (with 10% dropout) until the test loss stops decreasing. Each point in the left panel shows the lowest test loss for one such run. They fit $L(N,D)$ to these points and obtain the parameter estimates below (Table 2 in the paper).

<div style="width: fit-content; max-width: 100%; margin-inline: auto; overflow-x: auto;">

| Parameter | $\alpha_N$ | $\alpha_D$ | $N_c$ | $D_c$ |
|:---:|:---:|:---:|:---:|:---:|
| Fitted value | $0.076$ | $0.103$ | $6.4 \times 10^{13}$ | $1.8 \times 10^{13}$ |

</div>

### How much data is enough?

Kaplan et al. define the **overfitting penalty** as the relative increase in test loss due to limited training data, $\delta L(N,D) = \frac{L(N,D)}{L(N,\infty)} - 1$. For sufficiently large $D$, the fitted scaling law gives

$$
\delta L(N,D) \approx \alpha_D \left(\frac{N}{N_c}\right)^{\alpha_N/\alpha_D}\frac{D_c}{D}
\propto \frac{N^{0.74}}{D}.
$$

<details>
<summary>Derivation</summary>

Substituting the fitted scaling law and factoring out $L(N,\infty)$ gives

$$
\begin{aligned}
\delta L(N,D)
&= \frac{\left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}}{\left(\frac{N_c}{N}\right)^{\alpha_N}} - 1 \\
&= \left[1 + \left(\frac{N}{N_c}\right)^{\alpha_N/\alpha_D}\frac{D_c}{D}\right]^{\alpha_D} - 1.
\end{aligned}
$$

For fixed $N$ and sufficiently large $D$, the term added to $1$ is small. Using the first-order Taylor approximation $(1+x)^a \approx 1+ax$, we get

$$
\delta L(N,D) \approx \alpha_D \left(\frac{N}{N_c}\right)^{\alpha_N/\alpha_D}\frac{D_c}{D}.
$$

The fitted exponents give $\alpha_N/\alpha_D = 0.076/0.103 \approx 0.74$.

</details>

The right panel of Figure 9 shows that the fitted curve closely matches the observed penalties across model and dataset sizes. If we allow roughly a **2% increase in test loss**, the fitted scaling law gives $D \gtrsim 5 \times 10^3 N^{0.74}$. For example, a model with 100M non-embedding parameters would need roughly 4B training tokens.

---

## $L(N,S)$: Finite model size and training steps

In the previous section, we assumed sufficient training compute and recorded the lowest test loss for each combination of $N$ and $D$. Now we assume sufficient training data and track how test loss changes with model size $N$ and the number of optimizer steps $S$.

### Removing the effect of batch size from the scaling law

<figure>
  <img src="/blog/post/20261216/figure-10.png" alt="Critical batch size rises as WebText2 training loss decreases from left to right for both the 3M and 85M parameter models." style="display: block; width: 65%; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Critical batch size versus training loss. The horizontal axis runs from higher to lower loss. Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=12">Kaplan et al. (2020), Figure 10</a>.</figcaption>
</figure>

Even if we fix the batch size across all models, its effect on training efficiency may differ across models and training stages. A batch that is sufficiently large early in training may become too small later on.

To account for this, Kaplan et al. adjust the observed training steps $S$ and compute $C$ before fitting the scaling law.

For small batches, doubling the batch size $B$ roughly halves the number of training steps needed to reach a given training loss. For large batches, doubling $B$ barely reduces the number of steps but nearly doubles the compute. The **critical batch size** $B_{\mathrm{crit}}$ marks the transition between these regimes.

In *An Empirical Model of Large-Batch Training*<sup class="cite">[<a href="#ref-2">2</a>]</sup>, McCandlish et al. (2018, Eq. 2.11) describe the trade-off between the number of steps $S$ and the total number of tokens processed $E = BS$ to reach a target loss $L$ as

$$
\underbrace{\left(\frac{S}{S_{\min}}-1\right)}_{\text{Step overhead}}
\underbrace{\left(\frac{E}{E_{\min}}-1\right)}_{\text{Compute overhead}}
= 1,
$$

where $S_{\min}$ and $E_{\min}$ are the minimum number of steps and the minimum number of tokens needed to reach the same loss, respectively. When the two relative increases are equal, each is $1$, so $S = 2S_{\min}$ and $E = 2E_{\min}$. The batch size at this point is

$$
B_{\mathrm{crit}}(L) = \frac{E}{S} = \frac{2E_{\min}(L)}{2S_{\min}(L)} = \frac{E_{\min}(L)}{S_{\min}(L)}.
$$

Kaplan et al. repeat this comparison for different target losses $L$. For the two model sizes in Figure 10, they find a similar relationship between the target loss and the critical batch size.

$$
B_{\mathrm{crit}}(L) \approx \frac{2 \times 10^8}{L^{1/0.21}}.
$$

Interestingly, the critical batch size appears to depend more on the target training loss than on model size. The lower the target loss, the larger the critical batch size. Intuitively, as the loss decreases, the gradient signal can get weaker relative to the noise. Averaging over a larger batch then helps us estimate the gradient more accurately.

Since the critical batch size varies with the target loss, Kaplan et al. adjust their results after training to estimate how many steps and how much compute would have been required had the models been trained at the critical batch size. They first estimate the minimum number of steps $S_{\min}$ and the minimum compute $C_{\min}$ from the same training run.

$$
S_{\min} = \frac{S}{1 + B_{\mathrm{crit}}(L)/B},
\qquad
C_{\min} = \frac{C}{1 + B/B_{\mathrm{crit}}(L)}.
$$

Training at the critical batch size would require $2S_{\min}$ steps and $2C_{\min}$ compute.

### Fitting the scaling law

<figure>
  <img src="/blog/post/20261216/figure-11.png" alt="At fixed compute, test loss reaches a minimum at a budget-dependent model size. At fixed steps, larger models generally achieve lower test loss." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Test loss versus model size at fixed compute (left) and fixed training steps (right). Each color represents one budget or step count. Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=14">Kaplan et al. (2020), Figure 11</a>.</figcaption>
</figure>

Kaplan et al. train models of different sizes with a fixed batch size of $B = 2^{19}$ tokens and measure test loss throughout training. Figure 11 compares the same learning curves in two ways. Solid lines connect the observed test losses, while dotted lines show the predictions of the fitted scaling law after accounting for batch size.

- **Fixed compute (left).** For a given budget $C$, they compare each model at $S \approx C/(6NB)$. A larger model costs more per step, so it gets fewer updates. Each budget has an optimal model size.
- **Fixed training steps (right).** At the same step $S$, all models have seen the same number of tokens $BS$. Larger models generally achieve lower test loss, but they use more compute.

Using the adjusted step count $S_{\min}$, Kaplan et al. fit a single scaling law to the learning curves after learning rate warmup.

$$
L(N,S_{\min}) = \left(\frac{N_c}{N}\right)^{0.077} + \left(\frac{S_c}{S_{\min}}\right)^{0.76},
$$

where $N_c = 6.5 \times 10^{13}$ and $S_c = 2.1 \times 10^3$.

---

## How should we allocate a fixed compute budget?

<figure>
  <img src="/blog/post/20261216/figure-14.png" alt="As compute increases, the optimal model size grows rapidly while the batch-adjusted step count stays nearly flat." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Optimal model size (left) and training steps (right) at each compute budget. Orange shows the fixed-batch results and blue shows the batch-adjusted estimates. Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=16">Kaplan et al. (2020), Figure 14</a>.</figcaption>
</figure>

For each adjusted compute budget $C_{\min}$, Kaplan et al. identify the lowest test loss and the model size that achieves it. They fit two power laws to these points, then use the fits to derive how batch size and training steps scale.

1. **Fit the lowest test loss.** The fit gives $L_{\mathrm{opt}} \propto C_{\min}^{-0.050}$, the scaling law we saw in Figure 1.
2. **Fit the optimal model size.** The blue dashed line in the left panel of Figure 14 gives $N_{\mathrm{opt}} \propto C_{\min}^{0.73}$.
3. **Calculate the critical batch size.** Substituting the first fit into $B_{\mathrm{crit}} \propto L^{-4.8}$ gives $B_{\mathrm{crit}} \propto C_{\min}^{0.050 \times 4.8} = C_{\min}^{0.24}$.
4. **Calculate the training steps.** Since $C_{\min} = 6N_{\mathrm{opt}}B_{\mathrm{crit}}S_{\min}$, we get $S_{\min} \propto C_{\min}^{1-0.73-0.24} = C_{\min}^{0.03}$.

Putting everything together, at the critical batch size ($C = 2C_{\min}$), we get

$$
C \approx 6
\underbrace{N}_{\propto C^{0.73}}
\underbrace{B}_{\propto C^{0.24}}
\underbrace{S}_{\propto C^{0.03}}.
$$

Kaplan et al. also derive the optimal allocation by minimizing $L(N,S_{\min})$ under a fixed compute budget. In Section 6.2, they report $N_{\mathrm{opt}} \propto C_{\min}^{0.71}$, close to the empirical fit of $N_{\mathrm{opt}} \propto C_{\min}^{0.73}$.

<details>
<summary>Derivation</summary>

Fixing the target loss $L$ also fixes $B_{\mathrm{crit}}(L)$. Since $C_{\min}=6NB_{\mathrm{crit}}(L)S_{\min}$, minimizing compute reduces to

$$
\begin{aligned}
\min_{N,S_{\min}}\quad & NS_{\min} \\
\text{subject to}\quad &
\left(\frac{N_c}{N}\right)^{\alpha_N}
+\left(\frac{S_c}{S_{\min}}\right)^{\alpha_S}=L.
\end{aligned}
$$

Solving this problem, Kaplan et al. report $N_{\mathrm{opt}}\propto C_{\min}^{0.71}$ (Eq. 6.5).

</details>

With a fixed compute budget, I’d consider training a larger model and stopping early instead of training a smaller one to convergence.

### Caveats

Kaplan et al. point out that their scaling laws eventually contradict each other if we extrapolate them far enough (Section 6.3). Under the compute-optimal allocation, even if we use each token only once, the dataset size grows as $D \propto C^{0.27}$. Yet keeping the overfitting penalty constant would require $D \propto N^{0.74} \propto C^{0.54}$.

This means that even if we train for only one epoch, we may eventually suffer from overfitting as we scale up. At some point, the compute scaling law predicts a lower test loss than is achievable with the available data, suggesting that at least one of the scaling laws must break down.

---

## Appendix

### Does model shape matter?

<figure>
  <img src="/blog/post/20261216/figure-5.png" alt="Loss increases sharply at high feed-forward ratios and extreme aspect ratios, but varies little across the tested attention head dimensions." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Percentage increase in loss as the feed-forward ratio (left), aspect ratio (center), or attention head dimension (right) varies. Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=8">Kaplan et al. (2020), Figure 5</a>.</figcaption>
</figure>

To isolate the effect of Transformer shape, Kaplan et al. match the number of non-embedding parameters $N$ across models.
My takeaway from Figure 5 is that at a fixed $N$, I have some flexibility in choosing the shape of the Transformer. I estimate that loss varies little within the following ranges:

- Feed-forward ratio ($d_{\text{ff}}/d_{\text{model}}$): 1–4
- Aspect ratio ($d_{\text{model}}/n_{\text{layer}}$): 16–256
- Attention head dimension ($d_{\text{model}}/n_{\text{heads}}$): 16–128

### Why exclude embedding parameters?

<figure>
  <img src="/blog/post/20261216/figure-6.png" alt="Test loss curves for different depths separate when embeddings are counted. Excluding embeddings brings the curves for two or more layers close together." />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; font-weight: 400; color: hsl(var(--muted-foreground, 0 0% 45%)); margin: 0.4rem auto 0; text-align: left;">Test loss by model depth, with embedding parameters included in the parameter count (left) and excluded (right). Reproduced from <a href="https://arxiv.org/pdf/2001.08361#page=8">Kaplan et al. (2020), Figure 6</a>.</figcaption>
</figure>

When embedding parameters are included, performance appears to depend strongly on the number of layers. However, when they are excluded, Transformers with two or more layers generally achieve similar performance at a fixed parameter count.
Even for small experiments, I’d use at least two Transformer layers.

---

## References

<ol class="references">
  <li id="ref-1">Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>. 2020.</li>
  <li id="ref-2">Sam McCandlish, Jared Kaplan, Dario Amodei, and OpenAI Dota Team. <a href="https://arxiv.org/abs/1812.06162">An Empirical Model of Large-Batch Training</a>. 2018.</li>
</ol>
