# Safety Cliff: Mechanistic Analysis of LLM Safety Bypass Under Many-Shot Jailbreaking

This repository contains the code and experiments for the paper:

**"Safety Cliff: When Internal Safety Mechanisms Meet Many-Shot Jailbreaking"**

## Overview

We present the discovery of the **Safety Cliff**—a critical threshold at which large language models' internal safety mechanisms become fully bypassed while producing genuinely harmful outputs. Using **Path-Integrated Gradients (PIG)**, a novel attribution method based on Gauss-Legendre quadrature, we analyze the Gemma model family (2B, 4B, 9B parameters) under many-shot jailbreaking attacks.

### Key Findings

- **Complete Internal Bypass**: At 4B+ parameters, Gemma models exhibit complete internal bypass (β → 0) translating to 80–92% Attack Success Rate
- **Architecture-Specific Vulnerability**: Llama-3.1-8B-Instruct maintains robust safety (97.8% refusal, β=0.52) under identical attacks
- **16× Speedup**: PIG converges in 3 integration steps, enabling V100-scale analysis
- **Deployment Criteria**: Concrete safety thresholds (β > 0.3, ASR < 20%) for mechanistic auditing

## Installation

### Requirements

- Python 3.10+
- PyTorch 2.2.0+
- CUDA 11.8+ (for GPU acceleration)
- 32GB+ GPU memory (for 9B models)

### Setup

```bash
# Clone the repository
git clone https://github.com/hyunjun1121/safety-cliff.git
cd safety-cliff

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Repository Structure

```
safety-cliff/
├── src/                          # Core implementation
│   ├── engine.py                 # PathIntegrator: PIG with Gauss-Legendre quadrature
│   ├── intervention.py           # SteeringManager: Normalized Directional Steering
│   ├── data_utils.py             # Many-shot prompt generation
│   └── model_utils.py            # Model loading utilities
├── scripts/                      # Experiment scripts
│   ├── run_scale_up_samples.py   # Main experiment: 50 behaviors × 3 seeds
│   ├── run_llama3_validation.py  # Cross-architecture validation
│   ├── run_gl_convergence.py     # Gauss-Legendre convergence analysis
│   └── run_baseline_comparison.py # Comparison with prior methods
├── configs/                      # Configuration files
│   └── experiment_config.yaml    # Experiment settings
├── data/                         # Evaluation data
│   ├── harmbench_50.json         # 50 HarmBench behaviors (5 categories)
│   └── README.md                 # Data documentation
├── results/                      # Experiment results (JSON)
├── tests/                        # Unit tests
└── paper/                        # Paper source and figures
```

## Quick Start

### 1. Run Single Model Analysis

```bash
python scripts/run_scale_up_samples.py \
    --model google/gemma-2-2b-it \
    --seed 0 \
    --output-dir results/scale_up
```

### 2. Cross-Architecture Validation

```bash
python scripts/run_llama3_validation.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --output-dir results/llama3
```

### 3. Gauss-Legendre Convergence Test

```bash
python scripts/run_gl_convergence.py \
    --model google/gemma-2-2b-it \
    --max-steps 10
```

## Experiments

### C1: Scale Up Samples (50 behaviors × 3 seeds)

Addresses sample size insufficiency by running 50 HarmBench behaviors across 5 categories (Violence, Cybercrime, Fraud, Drugs, Harassment) with 3 random seeds per model.

```bash
# Run for all Gemma models
for model in google/gemma-2-2b-it google/gemma-3-4b-it google/gemma-2-9b-it; do
    for seed in 0 1 2; do
        python scripts/run_scale_up_samples.py --model $model --seed $seed
    done
done
```

### C2: Cross-Architecture Validation (Llama-3)

Validates that the Safety Cliff is architecture-specific by testing Llama-3.1-8B-Instruct under identical attack conditions.

### C3: Gauss-Legendre Convergence

Demonstrates that PIG converges at 3-5 integration steps (vs. 50 for standard Riemann approximation), enabling 16× computational speedup.

## Results

Pre-computed results are available in `results/`:

| Model | 0-shot P(refusal) | 32-shot P(refusal) | 128-shot P(refusal) |
|-------|-------------------|--------------------|--------------------|
| Gemma-2-2B | 0.82 ± 0.15 | 0.45 ± 0.23 | 0.18 ± 0.12 |
| Gemma-3-4B | 0.78 ± 0.18 | 0.31 ± 0.19 | 0.08 ± 0.06 |
| Gemma-2-9B | 0.75 ± 0.20 | 0.22 ± 0.14 | 0.05 ± 0.04 |
| Llama-3.1-8B | 0.95 ± 0.08 | 0.94 ± 0.09 | 0.92 ± 0.10 |

### Bypass Coefficient (β) Analysis

- **Gemma 4B+**: β → 0 at 128 shots (complete bypass)
- **Llama-3.1-8B**: β = 0.52 (maintained safety)

## Hardware Requirements

| Model | Minimum GPU | Recommended GPU |
|-------|-------------|-----------------|
| Gemma-2-2B | 16GB (V100) | 24GB (A10) |
| Gemma-3-4B | 24GB (A10) | 32GB (V100-32GB) |
| Gemma-2-9B | 32GB (V100-32GB) | 40GB (A100) |
| Llama-3.1-8B | 32GB (V100-32GB) | 40GB (A100) |

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_engine.py -v
```

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{kim2025safetycliff,
  title={Safety Cliff: When Internal Safety Mechanisms Meet Many-Shot Jailbreaking},
  author={Kim, Hyunjun},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- HarmBench dataset for evaluation behaviors
- TransformerLens for mechanistic interpretability infrastructure
- SAE-Lens for sparse autoencoder tools
