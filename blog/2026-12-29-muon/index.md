---
title: "Muon: A new optimizer for neural networks"
publishDate: '2026-12-29'
tags: [llm, optimization]
language: en
draft: false
---

At NeurIPS, I noticed that [Muon](https://kellerjordan.github.io/posts/muon/) was getting a lot of attention as an optimizer for LLM pretraining. In *Muon is Scalable for LLM Training*<sup class="cite">[<a href="#ref-2">2</a>]</sup>, Liu et al. estimate from scaling laws fitted to dense models that Muon can match AdamW’s loss with roughly half the training FLOPs. In this post, I will study how Muon works and why it is effective.

<figure>
  <img src="/blog/post/20261229/jordan-figure-3.jpeg" alt="FineWeb validation loss for a 1.5B-parameter model. Muon reaches tuned AdamW's final loss using 25% fewer training tokens, and achieves a lower loss over the full 10B-token run." style="display: block; width: 100%; max-width: 600px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; margin-top: 0.4rem;">On a 1.5B-parameter language model, Muon matches tuned AdamW’s final FineWeb validation loss with 25% fewer training tokens (green) and reaches a lower loss over the full 10B-token run (orange). <a href="https://kellerjordan.github.io/posts/muon/#results">Keller Jordan (2024), Figure 3</a>.</figcaption>
</figure>

## The Muon algorithm

<figure>
  <img src="/blog/post/20261229/muon-algorithm-2.png" alt="Algorithm 2 (Muon): accumulate momentum B_t = mu B_{t-1} + G_t, apply O_t = NewtonSchulz5(B_t), and update theta_t = theta_{t-1} - eta O_t." style="display: block; width: 100%; max-width: 520px; height: auto; margin: 0 auto; background: #fff; padding: 0.75rem; border-radius: 0.5rem;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; margin-top: 0.4rem;">Muon adds a five-step Newton–Schulz orthogonalization (line 5) between momentum accumulation and the parameter update. <a href="https://kellerjordan.github.io/posts/muon/#definition">Keller Jordan (2024), Algorithm 2</a>.</figcaption>
</figure>

Algorithm 2 shows [Keller Jordan’s original Muon algorithm](https://kellerjordan.github.io/posts/muon/#definition) for a 2D hidden-layer weight matrix $\theta$ (non-matrix parameters like biases and normalization scales—as well as the input embedding and output head—still use an optimizer such as AdamW). While lines 3 and 4 are a typical SGD step with momentum, Muon adds line 5, which pushes the momentum update’s nonzero singular values toward $1$. Intuitively, Muon uses only the directions of the update, ignoring their individual magnitudes.

## Why use only the directions?

Bernstein & Newhouse<sup class="cite">[<a href="#ref-3">3</a>]</sup> show that for a gradient $G = U \Sigma V^\top$ (compact SVD), steepest descent under a spectral-norm constraint ($\|\Delta W\|_2 \le \varepsilon$, bounding the largest singular value) is the orthogonalized update:

$$
\Delta W^\star = -\varepsilon U V^\top \in \arg\min_{\|\Delta W\|_2 \le \varepsilon} \langle G, \Delta W \rangle.
$$

For a linear layer $y = Wx$, both Frobenius ($\|\Delta W\|_F \le \varepsilon$) and spectral ($\|\Delta W\|_2 \le \varepsilon$) constraints keep $\|\Delta W x\|_2 \le \varepsilon$ for any unit input $x$. The difference is budget allocation: Frobenius shares $\varepsilon$ across all directions (recovering SGD along $-G$), whereas spectral gives each orthogonal direction its own cap $\varepsilon$.

<figure>
  <img src="/blog/post/20261229/why-directions-only.png" alt="Left: a 2D linear layer (y = Wx) mixes all input directions with worst-case output change ||Delta W||_2, whereas a vocabulary embedding table selects one row per one-hot token so tokens never mix. Right: for an ill-conditioned -G tilted 10 degrees off the dominant axis, SGD under a Frobenius ball (circle) barely moves along the weak direction, while Muon under a spectral ball (square) reaches the corner (epsilon, epsilon)." style="display: block; width: 100%; max-width: 760px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; margin-top: 0.4rem;">Left: a 2D hidden layer mixes all input directions, whereas an embedding table selects one row per token. Right: for an ill-conditioned gradient, SGD barely moves along the weak direction, while Muon amplifies it to ε.</figcaption>
</figure>

| Condition for spectral norm to pay off | In 2D Transformer hidden layers |
|---|---|
| **Linear-map structure** — $y = Wx$ | Attention projections and FFN weights are high-dimensional linear maps (unlike token embeddings, which are row lookups). |
| **High condition number** — large $\sigma_{\max}/\sigma_{\min}$, so the two constraints behave differently | Jordan<sup class="cite">[<a href="#ref-1">1</a>]</sup> observes that SGD-momentum and Adam updates are typically nearly low-rank with a very high condition number. |
| **Signal in weak directions** — weaker directions carry learning signal rather than pure noise | Jordan’s hypothesis<sup class="cite">[<a href="#ref-1">1</a>]</sup> is that these small, “rare” directions matter for learning; the geometry explains the update shape, while the speedup rests on experiments. |

## How Newton–Schulz works

We want $U V^\top$ from the momentum matrix $B_t = U \Sigma V^\top$, without paying for matrix operations that GPUs handle poorly<sup class="cite">[<a href="#ref-1">1</a>]</sup>:

- **SVD (matrix decomposition):** sequential and far too slow on GPUs.
- **Coupled Newton (matrix root/inverse, as in Shampoo):** requires at least `float32` for stability, losing Tensor Core speed.
- **Newton–Schulz (Muon):** uses only matrix multiplications and additions in `bfloat16`, keeping FLOP overhead under 1% for typical LLM training.

### Fixed-point intuition

<figure>
  <img src="/blog/post/20261229/ns-cubic-cobweb.png" alt="Cobweb trace of the 1D cubic phi_3(x) = 1.5x - 0.5x^3 showing small values pushed away from the repelling fixed point at 0 and captured at the attracting fixed point at 1." style="display: block; width: 100%; max-width: 500px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; margin-top: 0.4rem;">Cobweb trace of the 1D cubic φ<sub>3</sub>(<em>x</em>) = 1.5<em>x</em> − 0.5<em>x</em><sup>3</sup>, pushing small values away from 0 and capturing them at 1.</figcaption>
</figure>

Start in 1D. To push any number in $(0, 1]$ toward $1$ using only multiplications and additions, iterate the odd cubic $\varphi_3(x) = 1.5x - 0.5x^3$. Near $0$ the slope is steeper than $1$, pushing small values upward; near $1$ the curve flattens out, capturing them at $1$.

To apply the same scalar polynomial to a matrix without computing an SVD, first normalize $X = B_t / \|B_t\|_F$ so all singular values lie in $[0, 1]$. Because $X X^\top = U \Sigma^2 U^\top$, odd powers $(X X^\top)^k X = U \Sigma^{2k+1} V^\top$ preserve both the matrix shape and the singular vectors $U, V^\top$, so any odd polynomial $\varphi$ acts directly on each singular value: $U\,\varphi(\Sigma)\,V^\top$.

### Newton–Schulz iteration in Muon

<figure>
  <img src="/blog/post/20261229/ns-5step-comparison.png" alt="Five-step composition comparing the classic cubic against Muon's tuned quintic, which rises much more steeply near 0 (reaching 0.76 vs. 0.37 at x = 0.05) and lands roughly in the [0.7, 1.3] band." style="display: block; width: 100%; max-width: 500px; height: auto; margin: 0 auto;" />
  <figcaption style="font-size: 0.8rem; line-height: 1.5; margin-top: 0.4rem;">After 5 steps, Muon’s tuned quintic trades exact convergence to 1 for a much steeper rise near 0, lifting tiny singular values into roughly [0.7, 1.3].</figcaption>
</figure>

However, the cubic lifts very small values too slowly. To push small singular values toward $1$ much faster, Muon uses a degree-5 odd polynomial $\varphi(x) = a x + b x^3 + c x^5$ with tuned coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ for five iterations:

$$
X' = a X + b (X X^\top) X + c (X X^\top)^2 X = U\,\varphi(\Sigma)\,V^\top.
$$

Rather than converging to exact $1$, this polynomial lands nonzero singular values roughly in $[0.7, 1.3]$. Jordan<sup class="cite">[<a href="#ref-1">1</a>]</sup> empirically found that training loss barely changes within that band.

### Compute analysis

For an $m \times n$ matrix ($m \le n$), $T$ steps of an odd degree-$d$ polynomial cost

$$
\text{FLOPs}(m, n, d, T) = T \bigl(4 n m^2 + (d - 3) m^3\bigr).
$$

To lift a small singular value $\ell$ into $[1 - \varepsilon, 1 + \varepsilon]$, a tuned degree-$d$ polynomial with slope $a^\star(d, \varepsilon) = \varphi'(0)$ near $0$ needs roughly $T(d) \approx \log(1/\ell) / \log a^\star(d, \varepsilon)$ steps, so total FLOPs scale as

$$
\text{FLOPs}(d) \propto \frac{4 + (d - 3)(m/n)}{\log a^\star(d, \varepsilon)}.
$$

Evaluating the relative $\text{FLOPs}(d)$ factor $\frac{4 + (d - 3)(m/n)}{\ln a^\star(d, 0.3)}$ (lower is better):

| Degree $d$ | $a^\star(d, 0.3)$ | $\text{FLOPs}(d)$ ($m = n$) | $\text{FLOPs}(d)$ ($n = 4m$) |
|:---:|:---:|:---:|:---:|
| $3$ | $2.27$ | $4.88$ | $4.88$ |
| **$5$** | **$3.64$** | **$4.65$** | $3.49$ |
| $7$ | $5.03$ | $4.95$ | $3.10$ |

In practice, $d = 7$ suffers in `bfloat16` precision (its optimal coefficients reach $\pm 13$) and did not beat $d = 5$ in wallclock<sup class="cite">[<a href="#ref-1">1</a>]</sup>. With $d = 5$ and $T = 5$ (lifting singular values down to $\ell \approx 1.5 \times 10^{-3}$), the extra cost is at most $6 T n m^2$ versus $6 n m B$ for a forward–backward pass over $B$ tokens—an overhead of at most $T m / B$ ($\approx 0.7\%$ on NanoGPT and $0.5\%$ on Llama 405B)<sup class="cite">[<a href="#ref-1">1</a>]</sup>.

## References

<ol class="references">
  <li id="ref-1">Keller Jordan. <a href="https://kellerjordan.github.io/posts/muon/">Muon: An optimizer for hidden layers in neural networks</a>. 2024.</li>
  <li id="ref-2">Jingyuan Liu et al. <a href="https://arxiv.org/abs/2502.16982">Muon is Scalable for LLM Training</a>. 2025.</li>
  <li id="ref-3">Jeremy Bernstein and Laker Newhouse. <a href="https://arxiv.org/abs/2409.20325">Old Optimizer, New Norm: An Anthology</a>. arXiv:2409.20325, 2024.</li>
</ol>
