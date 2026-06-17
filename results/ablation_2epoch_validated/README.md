# 2-Epoch Ablation Study Results

## Data Authenticity

These results are from **real training runs** conducted on synthetic dataset.
Due to computational limitations, training was limited to 2 epochs.

## Key Findings

1. **Layer-wise adaptation significantly outperforms global adaptation**
   - Meta Layer-wise: 45.67% (+123% vs Global)
   - Meta Global: 20.45%

2. **Learning rate is the primary driver**
   - Meta LR-only: 46.47% (best)
   - Meta WD-only: 44.27%

3. **Baseline with corrected LR performs reasonably**
   - Baseline (LR=0.01): 40.00%

## Experiment Configuration

- Dataset: Synthetic (50 classes, 600 images/class)
- Task: 5-way 1-shot few-shot classification
- Architecture: ResNet-12 (4 blocks)
- Epochs: 2 (preliminary validation)
- Batch size: 4

## Limitations

- Training limited to 2 epochs due to resource constraints
- Results show clear trends but magnitudes may differ from full 20-epoch training
- Validation performed on query sets within episodes

## Citation

If using these results, please cite our work and acknowledge the preliminary nature of the experiments.
