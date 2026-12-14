# BLHS System-Level Baseline Comparison

- Comparator version: `1.1-system-level-paired-audited-comparison`
- Reference method: `full_legal_scm`
- Shared end-to-end quality metrics include every gold sample; a missing or failed prediction receives zero.
- Retrieval/path cells are `N/A` when a method does not expose that component.
- Top-1 path is computed only on samples with a linear gold path; branch/convergence samples are excluded.

## Main comparison

| Method | Success | Decision Acc. | Balanced Acc. | Macro-F1 | Answer F1 | ROUGE-L | Citation F1 | Article R@5 | Rule R@5 | Event R@5 | Top-1 Path | Avg. sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_only | 100.00% | 50.00% | 62.10% | 47.67% | 7.99% | 7.14% | 0.74% | N/A | N/A | N/A | N/A | 1.459 |
| llm_only_no_abstain | 100.00% | 50.52% | 49.30% | 46.07% | 6.32% | 5.45% | 1.43% | N/A | N/A | N/A | N/A | 1.560 |
| vanilla_rag | 100.00% | 68.49% | 70.94% | 72.35% | 9.67% | 9.54% | 72.40% | 83.46% | N/A | N/A | N/A | 2.927 |
| causal_path_rag | 100.00% | 63.02% | 62.33% | 63.16% | 9.10% | 8.91% | 53.52% | 64.89% | 26.03% | 21.03% | 1.58% | 2.048 |
| full_legal_scm | 100.00% | 78.91% | 81.69% | 80.12% | 10.66% | 10.41% | 53.26% | 64.89% | 26.03% | 21.03% | 1.58% | 6.726 |
| full_legal_scm_seed | 100.00% | 58.33% | 53.15% | 55.48% | 8.33% | 8.11% | 52.57% | 64.89% | 26.03% | 21.03% | 1.58% | 7.985 |

## Decision and verification audit

| Method | Non-abstain coverage | Abstain | Factual route | Direct-edge route | do() requested | do() executed | Committed | Step-3 fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_only | 61.98% | 146 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_only_no_abstain | 89.32% | 41 | 0 | 0 | 0 | 0 | 0 | 0 |
| vanilla_rag | 89.06% | 42 | 0 | 0 | 0 | 0 | 0 | 0 |
| causal_path_rag | 90.10% | 38 | 0 | 0 | 0 | 0 | 0 | 0 |
| full_legal_scm | 85.94% | 54 | 0 | 0 | 89 | 88 | 185 | 199 |
| full_legal_scm_seed | 92.97% | 27 | 288 | 7 | 89 | 30 | 177 | 207 |

## Paired significance against the reference

Positive delta means the reference method scores higher.

| Comparator | Metric | Delta | 95% CI | Test | p | Holm p |
|---|---|---:|---:|---|---:|---:|
| llm_only | decision_accuracy | 0.2891 | [0.2317, 0.3464] | exact_mcnemar | 0.0000 | 0.0000 |
| llm_only | answer_token_f1 | 0.0268 | [0.0178, 0.0361] | paired_randomization | 0.0002 | 0.0032 |
| llm_only | answer_rouge_l_f1 | 0.0327 | [0.0225, 0.0435] | paired_randomization | 0.0002 | 0.0032 |
| llm_only | citation_f1 | 0.5253 | [0.4864, 0.5638] | paired_randomization | 0.0002 | 0.0032 |
| llm_only_no_abstain | decision_accuracy | 0.2839 | [0.2292, 0.3385] | exact_mcnemar | 0.0000 | 0.0000 |
| llm_only_no_abstain | answer_token_f1 | 0.0434 | [0.0334, 0.0537] | paired_randomization | 0.0002 | 0.0032 |
| llm_only_no_abstain | answer_rouge_l_f1 | 0.0496 | [0.0385, 0.0619] | paired_randomization | 0.0002 | 0.0032 |
| llm_only_no_abstain | citation_f1 | 0.5183 | [0.4781, 0.5578] | paired_randomization | 0.0002 | 0.0032 |
| vanilla_rag | decision_accuracy | 0.1042 | [0.0495, 0.1589] | exact_mcnemar | 0.0003 | 0.0032 |
| vanilla_rag | answer_token_f1 | 0.0100 | [0.0027, 0.0174] | paired_randomization | 0.0076 | 0.0304 |
| vanilla_rag | answer_rouge_l_f1 | 0.0086 | [0.0010, 0.0163] | paired_randomization | 0.0222 | 0.0666 |
| vanilla_rag | citation_f1 | -0.1913 | [-0.2379, -0.1455] | paired_randomization | 0.0002 | 0.0032 |
| causal_path_rag | decision_accuracy | 0.1589 | [0.1224, 0.2005] | exact_mcnemar | 0.0000 | 0.0000 |
| causal_path_rag | answer_token_f1 | 0.0156 | [0.0101, 0.0216] | paired_randomization | 0.0002 | 0.0032 |
| causal_path_rag | answer_rouge_l_f1 | 0.0149 | [0.0097, 0.0208] | paired_randomization | 0.0002 | 0.0032 |
| causal_path_rag | citation_f1 | -0.0025 | [-0.0102, 0.0050] | paired_randomization | 0.5399 | 0.5399 |
| full_legal_scm_seed | decision_accuracy | 0.2057 | [0.1536, 0.2552] | exact_mcnemar | 0.0000 | 0.0000 |
| full_legal_scm_seed | answer_token_f1 | 0.0233 | [0.0168, 0.0302] | paired_randomization | 0.0002 | 0.0032 |
| full_legal_scm_seed | answer_rouge_l_f1 | 0.0229 | [0.0163, 0.0301] | paired_randomization | 0.0002 | 0.0032 |
| full_legal_scm_seed | citation_f1 | 0.0069 | [-0.0016, 0.0161] | paired_randomization | 0.1050 | 0.2100 |

## Contract warnings

- Generation contract mismatch llm_only vs llm_only_no_abstain: {'decision_policy': ('abstain_allowed', 'no_abstention')}
