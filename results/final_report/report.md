# Test results

## Retrieval

NDCG@10 per dataset and query language. The pipeline is the visual ranking merged with the reranker's order of its top 20 pages.

| Group | BM25 | Dense | Text RRF | Visual | Reranker order | Pipeline |
|---|---|---|---|---|---|---|
| v3_computer_science/en | 0.655 | 0.744 | 0.720 | 0.771 | 0.802 | 0.799 |
| v3_computer_science/fr | 0.254 | 0.725 | 0.528 | 0.746 | 0.789 | 0.789 |
| v3_energy/en | 0.058 | 0.591 | 0.431 | 0.652 | 0.699 | 0.686 |
| v3_energy/fr | 0.559 | 0.620 | 0.638 | 0.683 | 0.723 | 0.713 |
| v3_finance_en/en | 0.496 | 0.542 | 0.566 | 0.698 | 0.715 | 0.725 |
| v3_finance_en/fr | 0.123 | 0.458 | 0.365 | 0.607 | 0.658 | 0.660 |
| v3_finance_fr/en | 0.085 | 0.340 | 0.236 | 0.461 | 0.508 | 0.498 |
| v3_finance_fr/fr | 0.336 | 0.350 | 0.393 | 0.474 | 0.524 | 0.517 |
| v3_hr/en | 0.514 | 0.551 | 0.580 | 0.641 | 0.676 | 0.680 |
| v3_hr/fr | 0.054 | 0.484 | 0.294 | 0.589 | 0.640 | 0.636 |
| v3_industrial/en | 0.458 | 0.460 | 0.502 | 0.586 | 0.593 | 0.607 |
| v3_industrial/fr | 0.142 | 0.388 | 0.323 | 0.515 | 0.552 | 0.558 |
| v3_pharmaceuticals/en | 0.578 | 0.616 | 0.619 | 0.682 | 0.697 | 0.691 |
| v3_pharmaceuticals/fr | 0.250 | 0.584 | 0.468 | 0.650 | 0.674 | 0.681 |
| v3_physics/en | 0.059 | 0.472 | 0.319 | 0.488 | 0.514 | 0.516 |
| v3_physics/fr | 0.397 | 0.468 | 0.458 | 0.494 | 0.518 | 0.512 |
| **Mean, test** | **0.314** | **0.525** | **0.465** | **0.609** | **0.643** | **0.642** |
| Mean, dev | 0.420 | 0.575 | 0.538 | 0.708 | 0.701 | 0.723 |

Pipeline minus each baseline, over all test queries, with 95% bootstrap intervals:

| Baseline | Difference | 95% interval |
|---|---|---|
| BM25 | +0.327 | [+0.318, +0.337] |
| Dense | +0.119 | [+0.110, +0.128] |
| Text RRF | +0.177 | [+0.168, +0.186] |
| Visual | +0.033 | [+0.029, +0.037] |
| Reranker order | -0.001 | [-0.005, +0.003] |

## Answer accuracy

Share of answers the judge grades correct, in %. Both = the mean of the two languages. C or P = correct or partially correct. Relevant page = a relevant page was among the pages the answer model read. The means average the datasets, with 95% bootstrap intervals.

| Dataset | English | French | Both | C or P | Relevant page | Paper |
|---|---|---|---|---|---|---|
| v3_computer_science | 87.0 | 78.0 | **82.5** | 93.5 | 99.0 | 85.1 |
| v3_energy | 72.7 | 69.1 | **70.9** | 83.2 | 93.2 | 62.7 |
| v3_finance_en | 67.6 | 52.4 | **60.0** | 70.5 | 94.3 | 65.0 |
| v3_finance_fr | 64.1 | 62.1 | **63.1** | 75.2 | 82.5 | 52.8 |
| v3_hr | 55.3 | 48.5 | **51.9** | 65.1 | 88.3 | 64.8 |
| v3_industrial | 58.2 | 54.4 | **56.3** | 74.3 | 79.1 | 59.4 |
| v3_pharmaceuticals | 66.7 | 61.8 | **64.2** | 79.9 | 90.2 | 65.9 |
| v3_physics | 82.2 | 82.2 | **82.2** | 93.6 | 84.2 | 69.9 |
| **Mean, test** | 69.2 [66.1, 72.3] | 63.6 [60.3, 66.7] | **66.4 [63.6, 69.2]** |  |  | **65.7** |
| Mean, dev | 69.2 [63.4, 74.7] | 70.8 [65.8, 75.7] | 70.0 [65.7, 74.2] |  |  |  |

## Visual retriever check

nDCG@5 of the visual ranking for English queries, next to the retriever's model card. Close values mean the retriever runs as its authors ran it.

| Dataset | Queries | Ours | Model card | Difference |
|---|---|---|---|---|
| v3_computer_science | 215 | 0.740 | 0.742 | -0.002 |
| v3_energy | 308 | 0.606 | 0.602 | +0.004 |
| v3_finance_en | 309 | 0.676 | 0.675 | +0.000 |
| v3_finance_fr | 320 | 0.423 | 0.420 | +0.003 |
| v3_hr | 318 | 0.609 | 0.604 | +0.006 |
| v3_industrial | 283 | 0.575 | 0.579 | -0.004 |
| v3_pharmaceuticals | 364 | 0.661 | 0.661 | +0.000 |
| v3_physics | 302 | 0.461 | 0.464 | -0.003 |
| **Mean** |  | 0.594 | 0.593 | +0.000 |

## How these numbers differ from the paper's

- Our pipeline answers with Qwen3-VL-8B from the top 5 pages, each as an image with its text. The paper's hybrid pipeline uses Gemini 3 Pro with the top 5 page images plus the top 5 texts from a text retriever.
- Gemma 4 31B judges our answers and only "correct" counts. GPT 5.2 judges the paper's. The paper doesn't say how it counts a partially correct answer, so the C or P column shows the most lenient reading.
- We grade a fixed random sample of about 100 questions per dataset, each in English and French. The paper grades every question and doesn't say in which languages.
- The paper's 54.7% covers only its hard queries, which the dataset doesn't flag. The table uses its accuracy over all queries.
- Test page text is the text ViDoRe V3 ships with each page. Dev page text came from OCR.
