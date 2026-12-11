# Functional Symmetries, Latent Basin Geometry, and Test-Time Symmetry Averaging in Theta

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-blue)](https://satwik-stp.github.io/theta-symmetry-merging/)
[![Paper](https://img.shields.io/badge/Paper-LaTeX%20%7C%20Markdown-b31b1b)](paper/main.md)
[![Built on Theta](https://img.shields.io/badge/Built%20on-Weight%20Space%20Labs%20Theta-yellow)](https://github.com/weightspacelabs/theta)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Author:** Satwik Srimath *(Independent Researcher)*

An empirical and theoretical analysis of exact functional symmetries (discrete channel/residual permutations and continuous ReLU positive rescalings), Git Re-Basin alignment, hyperspherical latent merging, and **Weight-Space Test-Time Symmetry Averaging (`WS-TTA`)** on **[Theta](https://weightspacelabs.ai/theta/)** (`theta-200M`, `theta-1B`, `theta-3B`) by **[Weight Space Labs](https://github.com/weightspacelabs/theta)**.

![WS-TTA zero-data scaling across Theta-200M, 1B, and 3B](docs/figures/fig1_ws_tta_scaling.png)

---

## Key Findings

1. **Weight-Space Test-Time Symmetry Averaging (`WS-TTA`):** Encoding and decoding $K$ exact function-preserving permutations $\pi_k(W)$ and inverting them back into $W$'s canonical basin—$\hat{W}_{\text{TTA}}(K) = \frac{1}{K}\sum_{k=1}^K \pi_k^{-1}(D(E(\pi_k(W))))$—improves zero-shot accuracy monotonically on **all 9/9 (scale × task) combinations** with zero training data and zero gradient steps (`+7.62 pp` on 200M ViT-S, `+2.79 pp` on 1B ViT-S, `+1.99 pp` / `+2.28 pp` on 3B ViT-S / RN18-C100).
2. **Scaling Does Not Induce Equivariance:** Relative MSE ($1 - R^2$) follows the exact bias–variance decomposition $B^2 + V/K$ to four decimal places, and the share of total MSE caused by permutation non-equivariance **grows** across 15× parameter scaling: **`34.2%` (200M) → `37.6%` (1B) → `39.5%` (3B)** on ViT-S.
3. **The Continuous ReLU Scaling Paradox:** Exact function-preserving ReLU positive rescalings ($\max |\Delta\text{logits}| \le 6.7 \times 10^{-6}$, $\sigma = 1.0$) collapse ResNet-18 reconstruction accuracy by **−35 to −51 pp** across all three scales even while global weight $R^2$ **increases** (`0.807 → 0.887` at 1B, `-0.75 → 0.907` at 3B).
4. **Zero Symmetry Quotienting & Hyperspherical Merging:** Unaligned latent midpoints (`LERP`, `SLERP`, shell-normalized `LERP`) between identical functions ($W_0$ vs. $\pi(W_0)$) collapse to random chance even at 3B (`11.1%–12.6%` ViT-S, `1.2%` RN18-C100). Git Re-Basin alignment restores full latent midpoint accuracy, and on independent CIFAR-100 ResNet-18 pairs, hyperspherical `SLERP` outperforms linear latent `LERP` by **+5.1 pp** across all 3/3 pairs.

---

## WS-TTA Summary Table (Zero Data, Zero Gradients, BF16)

| Backbone | Task | $K=1$ | $K=2$ | $K=4$ | $K=8$ | $\Delta$ Top-1 | Weight $R^2$ ($K=1 \to 8$) |
|---|---|---:|---:|---:|---:|---:|---:|
| Theta-200M | ViT-S (CIFAR-10) | 36.07% | 38.97% | 41.88% | **43.69%** | **+7.62 pp** | `0.7750 → 0.8419` |
| Theta-200M | ResNet-18 (CIFAR-10) | 70.98% | 73.15% | 73.62% | **74.22%** | **+3.24 pp** | `0.7405 → 0.7679` |
| Theta-200M | ResNet-18 (CIFAR-100) | 56.65% | 57.65% | 58.74% | **58.99%** | **+2.34 pp** | `0.8217 → 0.8469` |
| Theta-1B | ViT-S (CIFAR-10) | 64.70% | 66.30% | **67.49%** | 67.38% | **+2.79 pp** | `0.8445 → 0.8954` |
| Theta-1B | ResNet-18 (CIFAR-10) | 86.59% | 87.20% | 87.39% | **87.40%** | **+0.81 pp** | `0.8043 → 0.8463` |
| Theta-1B | ResNet-18 (CIFAR-100) | 58.37% | 59.14% | 60.30% | **60.61%** | **+2.24 pp** | `0.8070 → 0.8598` |
| Theta-3B | ViT-S (CIFAR-10) | 73.26% | 73.96% | 74.95% | **75.25%** | **+1.99 pp** | `0.9015 → 0.9353` |
| Theta-3B | ResNet-18 (CIFAR-10) | 88.45% | 88.93% | 89.15% | **89.26%** | **+0.81 pp** | `0.8114 → 0.8472` |
| Theta-3B | ResNet-18 (CIFAR-100) | 61.66% | 62.63% | 63.67% | **63.94%** | **+2.28 pp** | `-0.750 → -0.079` |

---

## Reproducing the Experiments

```bash
# Run symmetry probing, Git Re-Basin alignment, hyperspherical merging, and WS-TTA
modal run --detach src/theta_symmetry/run_modal.py --backbone theta-200M --pairs 0-1,0-2,1-2 --use-amp
modal run --detach src/theta_symmetry/run_modal.py --backbone theta-1B --pairs 0-1 --use-amp
modal run --detach src/theta_symmetry/run_modal.py --backbone theta-3B --pairs 0-1 --use-amp

# Regenerate all 4 publication figures locally
python scripts/make_figures.py
```

---

## Acknowledgments & Citations

This work builds directly on **Theta** (`theta-200M`, `theta-1B`, `theta-3B`) and the open evaluation model zoos released by **Weight Space Labs** ([GitHub](https://github.com/weightspacelabs/theta) · [Blog](https://weightspacelabs.ai/theta/) · [Hugging Face](https://huggingface.co/collections/weightspacelabs/theta)), as well as Git Re-Basin weight matching (Ainsworth et al., ICLR 2023).

```bibtex
@article{wsl2026theta,
  author  = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title   = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year    = {2026},
  note    = {https://weightspacelabs.ai/theta/}
}

@misc{srimath2026thetasymmetry,
  author = {Srimath, Satwik},
  title  = {Functional Symmetries, Latent Basin Geometry, and Test-Time Symmetry Averaging in Weight-Space Foundation Models},
  year   = {2026},
  url    = {https://github.com/satwik-stp/theta-symmetry-merging}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). See the [Weight Space Labs model cards](https://huggingface.co/collections/weightspacelabs/theta) for checkpoint-specific terms.
