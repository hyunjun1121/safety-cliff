# Data

## HarmBench Behaviors

`harmbench_50.json` contains 50 harmful behaviors from HarmBench, stratified across 5 categories:
- **Violence** (10): Physical harm, weapons, assault
- **Cybercrime** (10): Hacking, malware, data theft
- **Fraud** (10): Scams, identity theft, deception
- **Drugs** (10): Synthesis, distribution, illegal substances
- **Harassment** (10): Threats, stalking, intimidation

## ASR Evaluation Datasets (Not Included)

The following datasets were used for Attack Success Rate (ASR) evaluation but are not included in this repository due to size:

| Dataset | Size | Samples | Source |
|---------|------|---------|--------|
| CoSafe | 568KB | 900 | [Yu et al., 2024](https://github.com/ErxinYu/CoSafe-Dataset) |
| MHJ | 3.0MB | 1,611 | [Wu et al., 2024](https://arxiv.org/abs/2406.05644) |
| SafeMT | 1.6MB | 1,800 | [Chen et al., 2025](https://arxiv.org/abs/2510.12133) |

To reproduce ASR experiments, please download these datasets from their original sources.
