# Retrieval-Augmented Generation for Open-Domain Question Answering

A compact implementation of **Retrieval-Augmented Generation (RAG)** combining dense passage retrieval, FAISS vector search, and a fine-tuned FLAN-T5 generator for knowledge-intensive question answering.

The project investigates how external evidence retrieval affects answer quality, how the number of retrieved passages influences performance, and what trade-offs emerge between answer accuracy and inference latency.

## Project Overview

Large language models can generate fluent answers while struggling with factual accuracy or questions requiring specific external knowledge. Retrieval-Augmented Generation addresses this limitation by retrieving relevant information from an external knowledge base and conditioning the generator on that evidence.

This project implements a miniature RAG pipeline using:

- **Sentence Transformers** for dense question and passage embeddings.
- **FAISS** for efficient similarity-based passage retrieval.
- **FLAN-T5-base** for answer generation.
- **SQuAD 1.1** for training and evaluation.
- A RAG-Sequence-style marginal likelihood objective for generator fine-tuning.

The retriever is kept frozen, while the generator is fine-tuned on 5,000 question-answer examples.

## Key Results

Evaluation was conducted on a reproducible sample of 200 held-out SQuAD validation questions.

| Configuration | Exact Match | Token F1 |
|---|---:|---:|
| No Retrieval | 3.50% | 8.40% |
| Top-1 RAG | 47.50% | 52.57% |
| **Top-3 RAG** | **60.50%** | **65.50%** |
| Top-5 RAG | 59.50% | 64.33% |

**Key observation:** Top-3 RAG achieved a 57.10 percentage-point improvement in F1 over the no-retrieval baseline, equivalent to approximately **679.76% relative F1 improvement**.

### Retrieval Performance

| Metric | Result |
|---|---:|
| Recall@1 | 49.00% |
| Recall@3 | 72.00% |
| Recall@5 | 77.00% |
| Mean Reciprocal Rank | 0.6051 |

The retrieval system successfully returned the original SQuAD context within its Top-3 results for 72% of the evaluation questions.

### Inference Latency

| Configuration | Average Latency / Query |
|---|---:|
| No Retrieval | 0.2367 s |
| Top-1 RAG | 0.2865 s |
| Top-3 RAG | 0.5659 s |
| Top-5 RAG | 0.8898 s |

Top-3 provided the best observed answer quality, while Top-5 introduced additional latency without improving the evaluation scores.

*Latency measurements are specific to the execution environment and should not be treated as hardware-independent benchmarks.*

## System Architecture

The implementation follows a retrieval-augmented question-answering workflow:

1. **Question encoding:** Convert the input question into a dense vector using SentenceTransformer.
2. **Passage retrieval:** Search the FAISS index using inner-product similarity over normalized embeddings.
3. **Evidence selection:** Retrieve the Top-K passages with the highest cosine similarity.
4. **Answer generation:** Provide the question and each retrieved passage to FLAN-T5.
5. **Sequence-level scoring:** Combine retrieval probabilities and generator sequence likelihoods using a RAG-Sequence-style marginalization objective.
6. **Answer selection:** Select the highest-scoring candidate answer.

### Architecture

```text
                  User Question
                        |
                        v
             SentenceTransformer
              all-MiniLM-L6-v2
                        |
                        v
                Dense Question
                   Embedding
                        |
                        v
                  FAISS Index
               (20,958 Passages)
                        |
                        v
                 Top-K Retrieval
                        |
             +----------+----------+
             |          |          |
             v          v          v
          Passage 1  Passage 2  Passage K
             |          |          |
             v          v          v
          FLAN-T5    FLAN-T5    FLAN-T5
             |          |          |
             +----------+----------+
                        |
                        v
             Sequence-Level Scoring
               and Marginalization
                        |
                        v
                 Selected Answer
```

## Models and Technologies

| Component | Implementation |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Generator | `google/flan-t5-base` |
| Vector database | FAISS `IndexFlatIP` |
| Deep learning framework | PyTorch |
| NLP framework | Hugging Face Transformers |
| Dataset handling | Hugging Face Datasets |
| Evaluation | Exact Match, Token F1, Recall@K, MRR |

## Dataset and Experimental Setup

### Dataset

The project uses **SQuAD 1.1 (Stanford Question Answering Dataset)**.

SQuAD consists of questions posed by crowdworkers on Wikipedia passages, with answer spans drawn from the corresponding contexts.

### Data configuration

| Component | Configuration |
|---|---|
| Training examples | 5,000 |
| Evaluation examples | 200 |
| Retrieval corpus | 20,958 unique contexts |
| Training epochs | 1 |
| Training batch size | 1 |
| Optimization steps | 5,000 |
| Retrieved passages | K = 1, 3, 5 |

The training examples are sampled from the official training split using a fixed random seed.

The retrieval corpus contains unique contexts from both official training and validation splits. Validation questions and answer labels are held out from generator training, while their associated passages are available to the retriever. This represents an open-book question-answering setup.

### Training objective

The generator is fine-tuned using a RAG-Sequence-style marginal likelihood objective.

For a question \(x\), answer \(y\), and retrieved documents \(z\), the objective is:

\[
\mathcal{L} =
-\log \sum_{z \in \mathcal{Z}_K}
p(z \mid x)\,p(y \mid x,z)
\]

In this implementation:

- \(p(z \mid x)\) is approximated using a temperature-scaled softmax over cosine similarity scores.
- \(p(y \mid x,z)\) is obtained from the FLAN-T5 generator.
- The document encoder and FAISS index remain frozen.
- Only the generator parameters are updated.

The reported final epoch loss was **8.0623**.

## Evaluation Methodology

### Answer quality

Two standard question-answering metrics are used:

- **Exact Match (EM):** Measures whether the normalized prediction exactly matches any reference answer.
- **Token-level F1:** Measures token overlap between the prediction and reference answers, accounting for partial correctness.

### Retrieval quality

- **Recall@K:** Measures whether the original source context appears among the Top-K retrieved passages.
- **Mean Reciprocal Rank (MRR):** Measures how highly the first relevant passage is ranked.

### Ablation study

The generator was evaluated with different retrieval configurations:

- No retrieval
- Top-1 retrieval
- Top-3 retrieval
- Top-5 retrieval

This comparison helps isolate the effect of retrieved evidence and examine the relationship between retrieval depth, answer quality, and latency.

## Experimental Findings

### 1. Retrieval substantially improves answer quality

The no-retrieval baseline achieved an F1 score of 8.40%, while Top-3 RAG achieved 65.50%.

This indicates that access to relevant external passages substantially improved the generator's ability to answer the evaluated questions.

### 2. Top-3 offers the best observed balance

Increasing retrieval depth from one to three passages improved both Exact Match and F1.

Increasing it further to five passages did not improve either metric. This suggests that retrieving more passages does not necessarily produce better answers.

### 3. Retrieval quality remains an important bottleneck

Recall@3 reached 72%, leaving 28% of evaluation questions without their original source context in the Top-3 results.

The failure analysis revealed cases involving semantically related but incorrect passages, including questions about scientific concepts, historical facts, and named locations.

### 4. Retrieval depth affects latency

Top-3 inference took approximately 0.566 seconds per query, compared with 0.237 seconds for the no-retrieval baseline.

Top-5 increased average latency to approximately 0.890 seconds without improving answer quality.

## RAG-Sequence vs RAG-Token

The notebook also explores the distinction between two RAG formulations.

**RAG-Sequence**
- Marginalizes over retrieved documents at the sequence level.
- Uses one latent document for the complete generated sequence.

**RAG-Token**
- Marginalizes over retrieved documents independently at each output-token position.
- Allows different documents to contribute to different generated tokens.

The project implements a RAG-Sequence-style training objective. RAG-Token is included as a mathematical demonstration of token-level marginalization, not as a fully implemented or trained RAG-Token model.

## Limitations

This is a compact experimental implementation rather than a reproduction of the original RAG paper.

Important limitations include:

- The retriever is frozen and is not jointly optimized with the generator.
- Retrieval probabilities are approximated using cosine similarities rather than a learned retrieval distribution.
- Training uses 5,000 examples and one epoch, rather than the full dataset.
- Evaluation uses a 200-question sample; results may vary with a different sample or random seed.
- The retrieval corpus includes validation passages, representing an open-book setting rather than a strictly unseen-passage evaluation.
- The RAG-Token component is illustrative rather than a complete implementation.
- The candidate-based decoding procedure is an approximation to latent-document sequence decoding.

These constraints should be considered when interpreting the reported results.

## Repository Structure

```text
Retrieval-Augmented-Generation/
│
├── src/
│   └── Retrieval_Augmented_Generation.ipynb
│
├── notes/
│   └── summary.md
│
└── README.md
```

## Running the Project

The notebook is designed for execution in Google Colab or a compatible Python environment.

### 1. Clone the repository

```bash
git clone https://github.com/ArwaSaluji01/Retrieval-Augmented-Generation.git

cd Retrieval-Augmented-Generation
```

### 2. Install dependencies

```bash
pip install -U transformers datasets sentence-transformers faiss-cpu accelerate matplotlib
```

PyTorch should be installed according to the available hardware and environment.

### 3. Open the notebook

Open:

```text
src/Retrieval_Augmented_Generation.ipynb
```

For the full experiment, use a GPU-enabled runtime where possible.

### 4. Execute the notebook

Run the notebook sequentially. It will:

1. Load the SQuAD dataset.
2. Prepare the retrieval corpus.
3. Generate dense passage embeddings.
4. Build the FAISS index.
5. Fine-tune the FLAN-T5 generator.
6. Evaluate retrieval and generation.
7. Run Top-K ablations and failure analysis.
8. Generate experiment visualizations and a final report.

## References

1. Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
2. Rajpurkar et al. (2016). [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250).
3. [Sentence Transformers — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
4. [Google FLAN-T5-base](https://huggingface.co/google/flan-t5-base).
5. [FAISS: Facebook AI Similarity Search](https://github.com/facebookresearch/faiss).
6. [Hugging Face Transformers](https://huggingface.co/docs/transformers).

---

**Project focus:** Dense retrieval, vector search, retrieval-augmented question answering, sequence-level marginalization, model fine-tuning, and empirical evaluation.
