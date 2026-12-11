# Retrieval-Augmented Generation — Project Summary

## 1. Objective

Implement and evaluate a compact Retrieval-Augmented Generation system for knowledge-intensive question answering.

The objective is to investigate whether retrieving external evidence improves answer quality compared with a generator operating without retrieval, and how retrieval depth affects accuracy and latency.

## 2. Implementation

| Component | Details |
|---|---|
| Dataset | SQuAD 1.1 |
| Retriever | SentenceTransformer — all-MiniLM-L6-v2 |
| Vector search | FAISS IndexFlatIP |
| Generator | Google FLAN-T5-base |
| Training examples | 5,000 |
| Evaluation sample | 200 |
| Unique retrieval passages | 20,958 |
| Epochs | 1 |
| Batch size | 1 |
| Optimization steps | 5,000 |
| Final epoch loss | 8.0623 |

The retriever and vector index are frozen. The generator is fine-tuned using a RAG-Sequence-style marginal likelihood objective, with retrieval probabilities approximated using temperature-scaled cosine similarity.

## 3. Evaluation Results

### Answer Generation

| Configuration | Exact Match | F1 |
|---|---:|---:|
| No Retrieval | 0.0350 | 0.0840 |
| Top-1 RAG | 0.4750 | 0.5257 |
| Top-3 RAG | **0.6050** | **0.6550** |
| Top-5 RAG | 0.5950 | 0.6433 |

Top-3 RAG produced the strongest observed answer-generation performance.

Relative F1 improvement over the no-retrieval baseline: **679.76%**.

Absolute F1 improvement: **57.10 percentage points**.

### Retrieval Quality

| Metric | Result |
|---|---:|
| Recall@1 | 0.4900 |
| Recall@3 | 0.7200 |
| Recall@5 | 0.7700 |
| MRR | 0.6051 |

Top-3 retrieval failures: **56 out of 200 questions**.

### Inference Latency

| Configuration | Seconds / Query |
|---|---:|
| No Retrieval | 0.2367 |
| Top-1 RAG | 0.2865 |
| Top-3 RAG | 0.5659 |
| Top-5 RAG | 0.8898 |

## 4. Key Findings

1. Retrieval significantly improved question-answering performance over the no-retrieval baseline.
2. Top-3 retrieval provided the best observed balance between answer quality and computational cost.
3. Increasing K from 3 to 5 did not improve EM or F1.
4. Retrieval errors remain an important limitation: 28% of evaluation questions did not retrieve their original context within the Top-3 passages.
5. Greater retrieval depth increased inference latency.

## 5. Qualitative Failure Analysis

Observed retrieval failures included:

- Scientific questions retrieving passages about related but incorrect concepts.
- Historical questions retrieving passages associated with unrelated people or events.
- Location-based questions retrieving geographically unrelated passages.
- Relevant source contexts not appearing among the highest-ranked passages.

These cases highlight the limitations of dense similarity retrieval without additional reranking or retriever optimization.

## 6. RAG Formulations

**RAG-Sequence:** Implemented through sequence-level marginalization over the retrieved passages.

**RAG-Token:** Demonstrated mathematically through token-level marginalization. It is not implemented as a complete trained RAG-Token architecture.

## 7. Limitations

- Frozen retriever and FAISS index.
- Similarity-derived rather than learned retrieval probabilities.
- One training epoch on a 5,000-example subset.
- Evaluation on a 200-question sample.
- Validation contexts are available in the retrieval corpus, although validation answer supervision is held out.
- Approximate candidate-based sequence decoding.
- No full RAG-Token training or generation.

## 8. Conclusion

The experiment demonstrates that external passage retrieval can substantially improve the answer quality of a fine-tuned sequence-to-sequence generator.
Top-3 RAG achieved 60.50% Exact Match and 65.50% F1, outperforming both the no-retrieval baseline and the other tested retrieval configurations.

The results also show that retrieval depth must be selected carefully: additional passages increase computational cost and do not necessarily improve generation quality.

**Final takeaway:** Retrieval quality, evidence selection, and generation must be evaluated together when designing practical RAG systems.
