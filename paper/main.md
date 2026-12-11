# Functional Symmetries, Latent Basin Geometry, and Test-Time Symmetry Averaging in Weight-Space Foundation Models

**Satwik Srimath** · Independent Researcher · December 2026  
Code & Logs: [github.com/satwik-stp/theta-symmetry-merging](https://github.com/satwik-stp/theta-symmetry-merging) · Built on [Weight Space Labs' Theta](https://github.com/weightspacelabs/theta)

---

## Abstract

Neural networks admit exact function-preserving symmetries—both discrete hidden-channel permutations and continuous positive rescalings of ReLU layers—yet large weight-space foundation models such as [Weight Space Labs' Theta](https://weightspacelabs.ai/theta/) (200M–3B parameters) rely on non-equivariant transformer autoencoders. Across **Theta-200M**, **Theta-1B**, and **Theta-3B** on unseen CIFAR-10 ViT-S and CIFAR-10/100 ResNet-18 checkpoints, we report four findings:

1. **Weight-Space Test-Time Symmetry Averaging (`WS-TTA`):** Encoding and decoding $K$ exact random permutations $\pi_k(W)$ and inverting them back into $W$'s canonical basin—$\hat{W}_{\text{TTA}}(K) = \frac{1}{K}\sum_{k=1}^K \pi_k^{-1}(D(E(\pi_k(W))))$—yields **monotonic zero-data, zero-gradient accuracy gains across all 9/9 (scale × task) settings**: `+7.62 pp` on 200M ViT-S (`36.1% → 43.7%`, matching Theta-1B's weight $R^2=0.842$), `+2.79 pp` on 1B ViT-S (`64.7% → 67.5%`, $R^2=0.895$), and `+2.0–2.3 pp` on 3B (`73.3% → 75.3%` ViT-S, `61.7% → 63.9%` RN18-C100).
2. **Scaling Does Not Induce Equivariance:** Observed relative MSE ($1 - R^2$) matches the exact bias–variance law $B^2 + V/K$ to four decimal places, and the *fraction* of total MSE caused by permutation non-equivariance **grows** across 15× scale: **`34.2%` (200M) → `37.6%` (1B) → `39.5%` (3B)** on ViT-S (`12.1% → 24.3% → 22.5%` on ResNet-18).
3. **The Continuous ReLU Scaling Paradox:** While Theta tolerates 100% discrete channel+residual permutations on ResNet-18 with near-zero accuracy loss, exact function-preserving ReLU positive rescaling ($\max |\Delta\text{logits}| \le 6.7 \times 10^{-6}$, $\sigma = 1.0$) collapses accuracy by **−35 to −51 pp** across all three scales—even as global weight $R^2$ **increases monotonically** (`0.807 → 0.887` at 1B, `-0.75 → 0.907` at 3B).
4. **Zero Symmetry Quotienting & Hyperspherical Merging:** Unaligned latent interpolation (`LERP`, `SLERP`, `shell_lerp`) between two *identical* functions in different permutation basins ($W_0$ vs. $\pi(W_0)$) collapses to random chance even at 3B (`11.1%–12.6%` ViT-S, `1.2%` RN18-C100). Git Re-Basin alignment restores full latent midpoint accuracy (`73.3%`, `88.5%`, `61.7%`), and on independent ResNet-18 C100 pairs, hyperspherical `SLERP` beats linear latent `LERP` by **+5.1 pp** across all 3/3 pairs at 200M (and wins at 1B and 3B).

---

## 1. Weight-Space Test-Time Symmetry Averaging (`WS-TTA`)

![WS-TTA zero-data scaling across Theta-200M, 1B, and 3B](../docs/figures/fig1_ws_tta_scaling.png)

| Backbone | Task | $K=1$ Acc | $K=2$ Acc | $K=4$ Acc | $K=8$ Acc | $\Delta$ Acc | Weight $R^2$ ($K=1 \to 8$) |
|---|---|---:|---:|---:|---:|---:|---:|
| Theta-200M | ViT-S (C10) | 36.07% | 38.97% | 41.88% | **43.69%** | **+7.62 pp** | `0.7750 → 0.8419` |
| Theta-200M | ResNet-18 (C10) | 70.98% | 73.15% | 73.62% | **74.22%** | **+3.24 pp** | `0.7405 → 0.7679` |
| Theta-200M | ResNet-18 (C100) | 56.65% | 57.65% | 58.74% | **58.99%** | **+2.34 pp** | `0.8217 → 0.8469` |
| Theta-1B | ViT-S (C10) | 64.70% | 66.30% | **67.49%** | 67.38% | **+2.79 pp** | `0.8445 → 0.8954` |
| Theta-1B | ResNet-18 (C10) | 86.59% | 87.20% | 87.39% | **87.40%** | **+0.81 pp** | `0.8043 → 0.8463` |
| Theta-1B | ResNet-18 (C100) | 58.37% | 59.14% | 60.30% | **60.61%** | **+2.24 pp** | `0.8070 → 0.8598` |
| Theta-3B | ViT-S (C10) | 73.26% | 73.96% | 74.95% | **75.25%** | **+1.99 pp** | `0.9015 → 0.9353` |
| Theta-3B | ResNet-18 (C10) | 88.45% | 88.93% | 89.15% | **89.26%** | **+0.81 pp** | `0.8114 → 0.8472` |
| Theta-3B | ResNet-18 (C100) | 61.66% | 62.63% | 63.67% | **63.94%** | **+2.28 pp** | `-0.750 → -0.079` |

---

## 2. Exact $B^2 + V/K$ Law & Growing Non-Equivariance Share

![Exact bias-variance decomposition across 200M, 1B, and 3B](../docs/figures/fig2_bias_variance_law.png)

---

## 3. Discrete Permutations vs. The Continuous ReLU Scaling Paradox

![Continuous ReLU scaling paradox vs discrete permutations](../docs/figures/fig3_symmetry_asymmetry.png)

---

## 4. Zero Symmetry Quotienting & Hyperspherical Latent Merging

![Cross-basin midpoint test and independent-model merging](../docs/figures/fig4_basin_and_merging.png)

---

## References

- **Weight Space Labs (2026).** *Theta: A Foundation Model of Neural Networks.* Knyazev, Lutz, Falk, Jin, Asefaw, Meynent, Grävinghoff, Ettling, Tzevelekakis, Städeli, and Borth. [weightspacelabs.ai/theta](https://weightspacelabs.ai/theta/) · [github.com/weightspacelabs/theta](https://github.com/weightspacelabs/theta)
- **Ainsworth, Hayase, and Srinivasa (2023).** *Git Re-Basin: Merging Models modulo Permutation Symmetries.* ICLR.
- **Entezari, Sedghi, Saukh, and Neyshabur (2022).** *The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks.* ICLR.
- **Navon et al. (2023).** *Equivariant Architectures for Learning in Deep Weight Spaces.* ICML.
- **Han et al. (2026).** *A Survey of Weight Space Learning: Understanding, Representation, and Generation.* arXiv:2603.10090.
