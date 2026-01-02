# arXiv Submission Metadata

## 1. Title

```
The Safety Cliff: Rapid Saturation of Functional Bypass in Large Language Models
```

## 2. Author(s)

```
Hyunjun Kim
```

## 3. Abstract

```
We present the discovery of the Safety Cliff -- a critical threshold at which large language models' internal safety mechanisms become fully bypassed while producing genuinely harmful outputs. Using Path-Integrated Gradients (PIG), a novel attribution method based on Gauss-Legendre quadrature, we analyze the Gemma model family (2B, 4B, 9B parameters) under many-shot jailbreaking attacks. We demonstrate that at 4B+ parameters, Gemma models exhibit complete internal bypass ($\beta \to 0$) that translates to 80-92% Attack Success Rate -- validated by three independent LLM evaluators across 4,311 samples. This finding reveals a critical limitation of behavioral safety evaluation: models that appear safe on standard benchmarks may be internally configured for full compliance with harmful requests. Cross-architecture validation on Llama-3.1-8B-Instruct reveals this vulnerability is architecture-specific: Llama-3 maintains robust safety (97.8% refusal, $\beta=0.52$) under identical attacks, while Gemma models collapse completely. Our contributions include: (1) PIG, which converges in 3 integration steps -- a 16x speedup enabling V100-scale analysis, (2) discovery of the Safety Cliff as a training-methodology-dependent vulnerability, and (3) concrete deployment criteria ($\beta > 0.3$, ASR < 20%) for mechanistic safety auditing.
```

---

## Notes for arXiv Submission

- **Primary Category**: cs.LG (Machine Learning)
- **Cross-list Categories**: cs.CL (Computation and Language), cs.AI (Artificial Intelligence)
- **Comments**: 10 pages, 6 tables, 1 figure. Preprint.
- **License**: CC BY 4.0 (recommended for open science)

## Character Count

Abstract length: ~1,450 characters (within 1,920 limit)
