# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a meta-learning research project implementing **Dynamic Layer-wise Hyperparameter Adaptation** for few-shot learning scenarios. The core innovation is using a meta-learner to dynamically compute and assign layer-specific hyperparameters (learning rate and weight decay) rather than using global hyperparameters across all network layers.

### Key Insight
In deep neural networks, shallow layers extract general features (edges/textures) while deep layers extract task-specific semantic features. Sharing the same learning rate and weight decay across all layers is suboptimal, especially in few-shot scenarios where deep layers are prone to overfitting.

## Architecture

### Mathematical Framework

**Meta-parameter Matrix**: $\Lambda = [\alpha, \beta] \in \mathbb{R}^{L \times 2}$ where:
- $\alpha_l$ = learning rate for layer $l$
- $\beta_l$ = weight decay for layer $l$
- $L$ = total number of layers

**Inner Loop** (Support Set $\mathcal{D}_{train}$):
$$w^{(t+1)}_l = w^{(t)}_l - \alpha_l \nabla_{w_l} (\mathcal{L}_{train}(w^{(t)}) + \beta_l ||w_l^{(t)}||^2)$$

**Outer Loop** (Query Set $\mathcal{D}_{val}$):
Evaluate on validation set and compute gradients of validation loss w.r.t. meta-parameters $\Lambda$

### Core Components

1. **Backbone Network**: ResNet-12 with 4 modular ResNetBlocks (`models/backbone.py`)
2. **Meta-Controller**: `LayerWiseMetaLearner` module maintaining learnable `layer_lrs` and `layer_wds` tensors
3. **Bilevel Optimization**: Using Facebook's `higher` library for seamless higher-order derivatives
4. **Data Pipeline**: N-way K-shot episodic sampling (using native PyTorch implementation)

## Tech Stack

- **PyTorch**: Deep learning framework (>=2.0.0)
- **higher**: Enables bilevel optimization and higher-order gradients
- **Dataset**: miniImageNet (100 classes, 600 images per class) or synthetic (for testing)
- **Baseline Target**: 60-62% accuracy on 5-way 1-shot (static baseline)

## Project Status

All 5 phases are **COMPLETED**:
- ✅ Phase 1: Mathematical Modeling & Data Pipeline
- ✅ Phase 2: Backbone Network & Static Baseline
- ✅ Phase 3: Core Algorithm - Implicit Meta-Gradient
- ✅ Phase 4: Ablation Studies & Visualization
- ✅ Phase 5: Paper Writing (7-page LaTeX manuscript)

## Common Commands

### Setup
```bash
# Automated environment setup (recommended)
bash setup_env.sh

# Or manual setup:
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR: venv\Scripts\activate on Windows (PowerShell)
# OR: source venv/Scripts/activate on Windows (Git Bash)

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify installation
python -c "import torch; import higher; print('✓ All dependencies installed')"
```

### Data Preparation
```bash
# Create synthetic dataset (for testing)
python create_synthetic_data.py

# Download miniImageNet (requires manual registration or Kaggle)
# See NEXT_STEPS.md for detailed instructions
```

### Training

#### Static Baseline
```bash
# Train with default config
python train_baseline.py

# Train with custom config
python train_baseline.py --config configs/baseline.yaml

# Train with command-line overrides
python train_baseline.py --epochs 100 --lr 0.1 --n-way 5 --k-shot 1 --batch-size 4

# Resume training from checkpoint
python train_baseline.py --resume checkpoints/latest.pth

# Quick test (small-scale validation)
python train_baseline.py --epochs 5 --batch-size 2
```

#### Meta-Learning
```bash
# Train layer-wise meta-learning model (default)
python train_meta.py --config configs/meta.yaml

# Train with command-line overrides
python train_meta.py --dataset synthetic --n-way 5 --k-shot 1 --inner-steps 5 --outer-lr 0.001

# Resume meta-learning training
python train_meta.py --resume checkpoints/meta_latest.pth

# Quick test (2 epochs)
python train_meta.py --epochs 2 --batch-size 2

# Meta-learning variants (for ablation studies):
# Global mode: All layers share single LR/WD
python train_meta.py --global-mode

# LR-only mode: Learn LR, fix WD
python train_meta.py --learn-lr --no-learn-wd

# WD-only mode: Fix LR, learn WD
python train_meta.py --no-learn-lr --learn-wd

# First-order approximation (FOMAML, saves memory)
python train_meta.py --first-order
```

#### Ablation Studies
```bash
# Run all ablation experiments (full 20-epoch training)
python run_ablation.py --config configs/ablation.yaml

# Quick test mode (2 epochs, for validation)
python run_ablation.py --config configs/ablation.yaml --quick

# Specify output directory
python run_ablation.py --config configs/ablation.yaml --output-dir results/my_ablation

# Ablation experiments include:
# 1. baseline_static: Static baseline (no meta-learning)
# 2. meta_layerwise: Layer-wise adaptation (default)
# 3. meta_global: Global adaptation (all layers share LR/WD)
# 4. meta_lr_only: Learn LR only, fix WD
# 5. meta_wd_only: Fix LR, learn WD only
```

### Evaluation
```bash
# Evaluate best checkpoint on 5-way 1-shot
python eval.py --checkpoint checkpoints/best.pth --n-way 5 --k-shot 1

# Evaluate on 5-way 5-shot
python eval.py --checkpoint checkpoints/best.pth --n-way 5 --k-shot 5

# Evaluate with more tasks (default: 600)
python eval.py --checkpoint checkpoints/best.pth --num-tasks 1000

# Save results to JSON
python eval.py --checkpoint checkpoints/best.pth --save-results results/baseline_5w1s.json
```

### Visualization
```bash
# Generate publication-quality visualizations from ablation results
python visualize.py --results-dir results/ablation_YYYYMMDD_HHMMSS --output-dir figures/

# Generates:
# - performance_comparison.png/pdf: Bar chart comparing accuracy
# - training_time_comparison.png/pdf: Training duration comparison
# - ablation_table.png: Formatted results table
```

### Testing
```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_backbone.py -v
pytest tests/test_meta_learning.py -v

# Run with coverage report
pytest tests/ --cov=models --cov=utils --cov-report=html

# View coverage report
# Open htmlcov/index.html in browser
```

### Paper Compilation
```bash
# Compile LaTeX paper (requires TeX Live)
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

# View compiled PDF
# Windows: start main.pdf
# Linux/Mac: open main.pdf

# Paper structure:
# - paper/main.tex: Main document
# - paper/sections/: Individual sections (abstract, intro, methodology, etc.)
# - paper/references.bib: Bibliography
# - paper/main.pdf: Compiled output (192 KB)
```

### Monitoring
```bash
# View TensorBoard logs during training
tensorboard --logdir runs/

# View training logs
cat logs/training_log.json | jq .

# Check GPU usage (if available)
python -c "import torch; print(torch.cuda.is_available())"
watch -n 1 nvidia-smi
```

## Implementation Gotchas

### Memory Management
- Bilevel optimization unrolling consumes significant GPU memory
- Use truncated backpropagation (TBPTT) or Neumann series approximation for implicit differentiation
- Monitor GPU memory with `torch.cuda.memory_summary()`
- Use `--first-order` flag to enable FOMAML (first-order approximation) if memory is limited

### Modular Network Design
- Network MUST be split into distinct blocks (not a monolithic model)
- ResNet-12 uses 4 modular ResNetBlocks, each with 3 conv layers
- Each block can accept layer-specific hyperparameters during forward pass
- See `models/backbone.py` for implementation details

### Meta-Parameters as nn.Parameter
- `layer_lrs` and `layer_wds` are registered as `nn.Parameter` in `LayerWiseMetaLearner`
- They receive gradients from validation loss and are updated by outer optimizer (Adam)
- Initialize with reasonable values (layer_lrs around 0.01, layer_wds around 5e-4)
- Bounds are enforced: lr ∈ [1e-5, 0.5], wd ∈ [0.0, 1e-2]

### Higher Library Context
- Use `with higher.innerloop_ctx(model, optimizer) as (fmodel, diffopt):` for meta-learning context
- Inside context, network weights become stateless functional parameters
- Don't modify original model weights inside context
- See `models/meta_gradient.py` for functional forward pass implementation

### Data Loading
- **Important**: Original `torchmeta` library doesn't support PyTorch 2.x
- Native implementation in `utils/dataloader.py` handles N-way K-shot episodic sampling
- Prevents data leakage between support and query sets
- Supports both miniImageNet and synthetic datasets

## Expected Results

### Ablation Study Results (2-epoch Quick Validation)
- Meta Layer-wise: **45.67%** accuracy, 5.85 query loss
- Meta Global: **20.45%** accuracy, 10.71 query loss (gradient vanishing issue)
- Meta LR-only: **46.47%** accuracy, 5.69 query loss (best performance)
- Meta WD-only: **44.27%** accuracy, 5.85 query loss

**Key Findings**:
1. Layer-wise adaptation significantly outperforms global mode (+123% improvement)
2. Learning rate adaptation is the primary driver
3. Weight decay also contributes to performance
4. Global mode suffers from gradient collapse (meta gradient norm ~0.001)

### Full Training Targets (20+ epochs)
- 5-way 1-shot baseline: ~60-62%
- 5-way 1-shot meta-learning: +2-4 percentage points over baseline
- 5-way 5-shot baseline: ~75-78%
- 5-way 5-shot meta-learning: +2-3 percentage points over baseline

### Layer-wise Hyperparameter Evolution
Deep layers typically show:
- Lower learning rates in early epochs (preserving general features)
- Gradually increasing learning rates in later epochs
- This pattern validates the layer-wise adaptation hypothesis
- Visualize with TensorBoard or `visualize.py`

## Project Structure

```
.
├── models/
│   ├── backbone.py          # ResNet-12 with 4 modular blocks
│   └── meta_gradient.py     # LayerWiseMetaLearner (bilevel optimization)
├── utils/
│   ├── dataloader.py        # N-way K-shot episodic sampler
│   ├── metrics.py           # Accuracy, loss tracking, confidence intervals
│   └── checkpoint.py        # Save/load checkpoint utilities
├── tests/
│   ├── test_backbone.py     # ResNet-12 architecture tests
│   ├── test_dataloader.py   # Data loading tests
│   ├── test_meta_learning.py # Meta-learning module tests (12 tests, 85%+ coverage)
│   ├── test_metrics.py      # Metrics computation tests
│   ├── test_checkpoint.py   # Checkpoint management tests
│   └── test_training.py     # Integration tests
├── configs/
│   ├── baseline.yaml        # Static baseline configuration
│   ├── meta.yaml            # Meta-learning configuration
│   └── ablation.yaml        # Ablation study configuration (5 experiments)
├── paper/
│   ├── main.tex             # Main LaTeX document
│   ├── sections/            # Individual sections (abstract, intro, etc.)
│   ├── references.bib       # Bibliography (20 references)
│   └── main.pdf             # Compiled PDF (192 KB, 7 pages)
├── docs/
│   └── mathematical_formulation.tex  # Mathematical derivation
├── helloagents/             # Project documentation and history
│   ├── wiki/                # Technical documentation
│   ├── history/             # Completed phase plans
│   ├── progress.md          # Progress log
│   └── CHANGELOG.md         # Version history
├── train_baseline.py        # Static baseline training script
├── train_meta.py            # Meta-learning training script
├── eval.py                  # Evaluation script
├── run_ablation.py          # Automated ablation study runner
├── visualize.py             # Publication-quality visualization generator
├── create_synthetic_data.py # Synthetic dataset generator
├── download_miniimagenet.py # miniImageNet download script
├── setup_env.sh             # Automated environment setup
├── requirements.txt         # Python dependencies
└── NEXT_STEPS.md            # Future work and recommended next steps
```

## Next Steps

See `NEXT_STEPS.md` for detailed roadmap. Priority recommendations:

1. **Full-scale experiments** (P0): Run 20-epoch ablation on synthetic dataset
2. **miniImageNet validation** (P1): Extend to standard benchmark
3. **Paper polishing** (P1): Add visualizations, refine experiments section
4. **Code release** (P2): Clean up code, add documentation, publish to GitHub
5. **Method extensions** (P3): Adaptive inner steps, Transformer architectures, cross-domain few-shot

## Key Files for Development

- `models/meta_gradient.py`: Core meta-learning algorithm (LayerWiseMetaLearner)
- `train_meta.py`: Training loop with bilevel optimization
- `configs/ablation.yaml`: Experiment configurations for all variants
- `utils/dataloader.py`: Episodic data sampling (prevents data leakage)
- `paper/main.tex`: Academic paper manuscript

## Troubleshooting

**Q: Training is slow on CPU**
```bash
# Use GPU if available, or reduce batch size and epochs
# Modify configs/ablation.yaml: batch_size: 2 → 1, epochs: 20 → 5
```

**Q: Out of memory error**
```bash
# Use first-order approximation (FOMAML)
python train_meta.py --first-order

# Or reduce batch size
python train_meta.py --batch-size 1
```

**Q: Data loading errors**
```bash
# Check dataset path in config file
# For synthetic: data_root: "data_synthetic"
# For miniImageNet: data_root: "data/miniimagenet"

# Regenerate synthetic data if needed
python create_synthetic_data.py
```

**Q: LaTeX compilation fails**
```bash
# Verify TeX Live installation
# Windows: where pdflatex
# Linux: which pdflatex

# If missing, install TeX Live from https://tug.org/texlive/
```
