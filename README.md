# Forgetful Networks

**Surgical Class Unlearning via Memory-Mapped Weight Analysis**

[![Paper](https://img.shields.io/badge/Paper-ICLR%202026-blue)](paper/)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)

## Overview

Forgetful Networks enables **488× faster** class unlearning compared to full retraining while maintaining 97% of original accuracy. Our method surgically identifies and removes class-specific weights using memory maps, achieving O(1) forgetting complexity.

### Key Results

| Metric | Value |
|--------|-------|
| **Speedup** | 488× vs full retraining |
| **Retained Accuracy** | 97% (91.6% vs 95.8%) |
| **Target Class Accuracy** | 0% (complete forgetting) |
| **Architectures Tested** | 7 (ResNet, VGG, DenseNet, ViT, etc.) |

## Key Contributions

1. **Memory Maps** — Novel technique to identify class-specific weights through gradient analysis
2. **488× Speedup** — O(1) forgetting vs O(n) retraining
3. **VGG Paradox** — Discovery that low overlap ≠ easy forgetting; architectural structure matters
4. **Three Conditions Theorem** — 100% accurate prediction of forgetting success
5. **Capacity Reallocation** — Bonus +2.34% improvement on remaining classes

## Repository Structure

```
forgetful-networks/
├── paper/                    # ICLR 2026 paper
│   ├── forgetful_networks.tex
│   ├── references.bib
│   ├── figures/              # All 10 paper figures (PDF)
│   └── generate_figures.py   # Script to regenerate figures
├── src/                      # Source code
│   ├── train_baseline.py     # Baseline training
│   ├── config.py             # Configuration
│   ├── data/                 # Data loaders
│   └── models/               # Model architectures
├── experiments/              # Experiment scripts
│   ├── Colab_Cells.py        # Google Colab experiments
│   └── Week2_Memory_Map_Colab.py
├── docs/                     # Documentation
│   ├── QUICK_START.md
│   ├── COLAB_GUIDE.md
│   └── Week2_GUIDE.md
├── requirements.txt
└── Forgetful_Networks_Presentation.pptx
```

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/forgetful-networks.git
cd forgetful-networks
pip install -r requirements.txt
```

### Run on Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `experiments/Colab_Cells.py`
3. Follow the step-by-step guide in `docs/COLAB_GUIDE.md`

### Local Training

```bash
cd src
python train_baseline.py
```

## Method Overview

```
┌─────────────┐    ┌─────────────────┐    ┌─────────────────────┐
│  Original   │ →  │  Memory Map     │ →  │  Surgical           │
│  Model      │    │  Analysis       │    │  Forgetting         │
│  (Cat: 75%) │    │  (Find weights) │    │  (Cat: 0% ✓)        │
└─────────────┘    └─────────────────┘    └─────────────────────┘
```

1. **Train baseline** — Standard classification model
2. **Compute memory map** — Identify class-specific weights via gradient analysis
3. **Surgical forgetting** — Reinitialize only the target class weights
4. **Verify** — Confirm forgetting while maintaining other class accuracy

## Theoretical Insights

### Gradient Concentration Theorem
Class-specific gradients are (K-1)× larger than average, enabling reliable weight identification.

### Three Conditions for Success
1. **C1: Concentrated Classifier** — Single-layer classifier head
2. **C2: Bounded Overlap** — Cross-class overlap < 40%
3. **C3: Gradient Separability** — Distinguishable class gradients

When all three conditions hold, surgical forgetting achieves complete unlearning.

### The VGG Paradox
VGG-16 has the **lowest** overlap (22%) but the **worst** forgetting (69.6% retention). Why? Its multi-layer classifier distributes class information across FC1, FC2, and FC3 — violating C1.

## Citation

```bibtex
@inproceedings{forgetful2026,
  title={Forgetful Networks: Surgical Class Unlearning via Memory-Mapped Weight Analysis},
  author={...},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

This research was developed iteratively over 10 weeks with assistance from Claude (Anthropic).
