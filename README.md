# 🛡️ X-RAG — Explainable Retrieval-Augmented Intelligence & Insurance Policy Auditing System

> An explainability-driven document intelligence framework integrating structure-aware document ingestion, hypothetical document embeddings, multi-stage semantic retrieval, neural reranking and automated faithfulness assessment.

## 📖 Project Overview

**X-RAG** is an advanced Retrieval-Augmented Generation (RAG) framework engineered to facilitate evidence-grounded interpretation and contextual analysis of complex insurance policy documents.

Conventional Large Language Models (LLMs) frequently exhibit factual inconsistencies, contextual ambiguity and hallucinations when interpreting domain-specific regulatory and contractual documentation.

X-RAG addresses these limitations through a multi-stage information retrieval architecture that combines semantic document representation, hypothetical query expansion, dense vector similarity search, cross-encoder relevance optimization and Natural Language Inference (NLI)-based response evaluation.

The system transforms unstructured insurance documentation into a semantically searchable knowledge repository, enabling transparent, contextually grounded and evidence-attributed responses.

### Core Engineering Objectives

- Mitigate hallucination risks through evidence-grounded inference.
- Enhance contextual retrieval through hypothetical document embeddings.
- Improve semantic relevance using multi-stage neural retrieval.
- Preserve hierarchical document structures during ingestion.
- Enable transparent source attribution and response explainability.
- Quantify response faithfulness through automated evaluation mechanisms.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Insurance Policy PDF] --> B[Structure-Aware Document Parsing]
    B --> C[Markdown Transformation]
    C --> D[Semantic Document Chunking]
    D --> E[BGE Embedding Generation]
    E --> F[(FAISS Vector Index)]

    G[User Query] --> H[HyDE Query Expansion]
    H --> I[Dense Semantic Retrieval]
    F --> I
    I --> J[Top-K Candidate Evidence]
    J --> K[Cross-Encoder Reranking]
    K --> L[Contextual Evidence Selection]
    L --> M[Llama 3.3 70B Inference]
    M --> N[Evidence-Grounded Response]
    L --> O[NLI-Based Faithfulness Evaluation]
    N --> O
    O --> P[Explainable Response Interface]
    L --> P
```

The architecture follows a modular retrieval-generation-evaluation paradigm, separating document preprocessing, semantic indexing, contextual retrieval, response synthesis and explainability assessment into specialized processing stages.

---

## 🚀 Core Capabilities

| Capability | Technical Implementation |
|---|---|
| Document Intelligence | Structure-aware PDF-to-Markdown transformation using PyMuPDF4LLM |
| Semantic Segmentation | Context-preserving document chunking |
| Query Augmentation | Hypothetical Document Embeddings (HyDE) |
| Dense Retrieval | BGE embeddings and FAISS vector similarity search |
| Neural Reranking | MiniLM Cross-Encoder relevance optimization |
| Contextual Inference | Llama 3.3 70B through Groq API |
| Explainable AI | Source evidence visualization and contextual attribution |
| Automated Evaluation | NLI-based faithfulness and semantic similarity assessment |
| Interactive Interface | Streamlit with configurable retrieval parameters |

---

## ⚙️ End-to-End Execution Pipeline

### 01 — Structure-Aware Document Ingestion

Insurance policy PDFs are transformed into structured Markdown representations using PyMuPDF4LLM.

The ingestion mechanism is designed to preserve:

- Hierarchical section headings
- Policy clauses and subclauses
- Tabular information
- Contextual relationships
- Document formatting semantics

The transformed content is subsequently segmented into semantic chunks to facilitate context-preserving information retrieval.

### 02 — Semantic Representation and Vector Indexing

Document chunks are encoded into dense vector representations using the BAAI/bge-small-en-v1.5 embedding model.

The resulting embeddings are indexed within FAISS, enabling efficient similarity-based retrieval across the document corpus.

This representation allows the retrieval system to identify semantically relevant passages beyond conventional exact-keyword matching.

### 03 — Hypothetical Document Embeddings (HyDE)

Insurance terminology frequently introduces semantic discrepancies between natural-language user queries and formal contractual language.

X-RAG incorporates HyDE-based query augmentation to bridge this representational gap.

Instead of relying exclusively on the original query, the system generates a hypothetical response and utilizes its semantic representation to improve contextual retrieval.

```mermaid
flowchart LR
    A[User Query] --> B[Hypothetical Document Generation]
    B --> C[Embedding Transformation]
    C --> D[Semantic Similarity Search]
    D --> E[Candidate Evidence]
```

This mechanism is intended to improve semantic alignment between user intent and domain-specific documentation.

### 04 — Multi-Stage Neural Retrieval

The retrieval architecture combines two complementary information retrieval mechanisms.

#### Stage I: Bi-Encoder Retrieval

- Independent query and document encoding.
- Dense vector similarity computation.
- FAISS-based candidate retrieval.
- Top-K contextual evidence selection.

#### Stage II: Cross-Encoder Reranking

The initially retrieved candidates are subsequently evaluated using a MiniLM-based Cross-Encoder.

Unlike independent embedding comparisons, the Cross-Encoder jointly evaluates query-document pairs to produce contextual relevance scores.

This enables finer-grained discrimination between potentially relevant passages.

### 05 — Context-Grounded Response Synthesis

The reranked evidence is supplied to Llama 3.3 70B through the Groq inference API.

The generation stage is designed to:

- Synthesize contextually relevant responses.
- Interpret contractual terminology.
- Identify applicable policy clauses.
- Communicate coverage conditions and exclusions.
- Restrict unsupported extrapolation.

Response generation is conditioned on retrieved evidence rather than relying exclusively on the model's parametric knowledge.

### 06 — Automated Faithfulness Assessment

Generated responses undergo an additional evaluation stage based on Natural Language Inference and semantic similarity.

The evaluation mechanism estimates the degree of consistency between the generated response and its supporting document evidence.

The resulting faithfulness score provides an interpretable indicator of contextual grounding.

A high faithfulness score indicates stronger estimated consistency with the supplied evidence, but does not constitute a guarantee of factual or legal correctness.

### 07 — Explainability and Evidence Attribution

The Streamlit interface exposes the supporting document chunks associated with the generated response.

Users can inspect:

- Retrieved contextual evidence
- Relevant insurance policy passages
- Generated responses
- Faithfulness scores
- Configurable retrieval parameters

This evidence-oriented interface facilitates transparency, interpretability and independent verification.

---

## 🧠 Technical Design Principles

### Modular Architecture

Document ingestion, retrieval, reranking, generation and evaluation are organized into distinct processing responsibilities.

This separation facilitates maintainability, component-level experimentation and future architectural extensibility.

### Retrieval-Generation Decoupling

The retrieval pipeline operates independently from the response generation stage, allowing retrieval mechanisms and language models to evolve separately.

### Explainability-First Design

The system prioritizes contextual evidence attribution alongside response generation, enabling users to examine the information underlying generated interpretations.

### Evaluation-Oriented Inference

Automated faithfulness assessment introduces an additional verification signal for identifying potentially unsupported or weakly grounded responses.

---

## 🛠️ Technology Stack

| Architectural Layer | Technology |
|---|---|
| Programming Language | Python |
| LLM Orchestration | LangChain |
| Foundation Model | Llama 3.3 70B |
| Inference Provider | Groq API |
| Embedding Architecture | BAAI/bge-small-en-v1.5 |
| Vector Indexing | FAISS |
| Neural Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Query Expansion | HyDE |
| Document Intelligence | PyMuPDF4LLM |
| Evaluation | Natural Language Inference, Cosine Similarity |
| Application Interface | Streamlit |
| Version Control | Git and GitHub |

---

## 📂 Repository Structure

```text
X-RAG-Auditor/
│
├── src/
│   ├── ingestion.py
│   │   # Structure-aware document preprocessing
│   │
│   ├── retrieval.py
│   │   # HyDE augmentation and semantic retrieval
│   │
│   ├── reranker.py
│   │   # Cross-Encoder relevance optimization
│   │
│   └── evaluation.py
│       # Faithfulness and semantic consistency assessment
│
├── data/
│   └── policy_docs/
│       # Insurance policy document repository
│
├── app.py
│   # Streamlit application and pipeline integration
│
├── requirements.txt
│   # Python dependencies
│
└── README.md
    # Architecture and technical documentation
```

---

## 📊 Evaluation Framework

The existing evaluation pipeline focuses on contextual faithfulness and semantic consistency.

| Evaluation Dimension | Purpose |
|---|---|
| Faithfulness | Estimates response consistency with retrieved evidence |
| Semantic Similarity | Measures semantic alignment between textual representations |
| Cross-Encoder Relevance | Estimates contextual relevance of retrieved passages |
| Evidence Attribution | Enables inspection of supporting document chunks |

### Illustrative Response Assessment

The following examples demonstrate how response evaluation can be interpreted. Scores are illustrative and are not independently validated benchmark results.

| Query | Example Faithfulness | Interpretation |
|---|---:|---|
| What is the waiting period for hypertension? | 0.94 | Strong contextual grounding |
| Does the policy cover dental surgery in the USA? | 0.88 | Relevant exclusion evidence |
| Can I claim for a pre-existing broken leg? | 0.42 | Insufficient supporting evidence |

### Evaluation Limitations

- Faithfulness scores do not guarantee factual correctness.
- Retrieval quality depends on document segmentation and embedding relevance.
- Ambiguous policy clauses may require human interpretation.
- Generated responses should not replace professional insurance or legal advice.

---

## 💡 Application Scenarios

The current implementation focuses on insurance policy auditing, with potential architectural applicability to:

- Insurance policy interpretation
- Coverage and exclusion analysis
- Contractual document intelligence
- Regulatory documentation retrieval
- Compliance-oriented knowledge systems
- Enterprise knowledge assistants
- Legal document question answering

---

## ⚙️ Installation and Configuration

### Prerequisites

- Python
- Git
- Groq API key
- Internet connectivity for model dependencies

### 1. Clone the Repository

```bash
git clone https://github.com/SoumyaDhole/X-RAG-Auditor.git
cd X-RAG-Auditor
```

### 2. Initialize Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Windows Command Prompt:

```cmd
set GROQ_API_KEY=your_api_key
```

Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_api_key"
```

Linux / macOS:

```bash
export GROQ_API_KEY="your_api_key"
```

Never commit API credentials or other sensitive configuration values to version control.

### 5. Launch the Application

```bash
streamlit run app.py
```

Access the application through the local URL displayed in the terminal.

---

## 🔬 Future Research and Engineering Roadmap

The following capabilities are proposed extensions and are not represented as currently implemented.

### Advanced Information Retrieval

- [ ] BM25-based sparse retrieval
- [ ] Hybrid dense-sparse retrieval
- [ ] Reciprocal Rank Fusion (RRF)
- [ ] Contextual compression
- [ ] Graph-enhanced retrieval

### Agentic Intelligence

- [ ] LangGraph-based orchestration
- [ ] Autonomous query reformulation
- [ ] Iterative evidence retrieval
- [ ] Faithfulness-driven self-correction
- [ ] Adaptive retrieval strategies

### Evaluation and Observability

- [ ] Recall@K and Precision@K
- [ ] Mean Reciprocal Rank (MRR)
- [ ] Normalized Discounted Cumulative Gain (NDCG)
- [ ] Retrieval latency benchmarking
- [ ] Comparative reranking evaluation
- [ ] Langfuse-based observability

### Production Engineering

- [ ] FastAPI-based service architecture
- [ ] Docker containerization
- [ ] Automated Pytest test suites
- [ ] GitHub Actions CI/CD
- [ ] Persistent vector storage
- [ ] Structured logging and exception handling

### Document Intelligence Extensions

- [ ] Multi-policy comparative analysis
- [ ] OCR-based scanned document ingestion
- [ ] Multimodal document understanding
- [ ] Advanced table interpretation
- [ ] Cross-document evidence aggregation

---

## 👥 Project Collaboration and Attribution

X-RAG originated as a collaborative academic engineering project exploring advanced Retrieval-Augmented Generation, explainable AI and domain-specific document intelligence.

This repository preserves the original collaborative development history and serves as a personal portfolio and continued engineering workspace.

### Repository Maintainer

**Soumya Dhole**

B.Tech — Computer Science and Engineering (Data Science)

- GitHub: [SoumyaDhole](https://github.com/SoumyaDhole)
- LinkedIn: [Soumya Dhole](https://www.linkedin.com/in/soumya-dhole-63629228a/)

### Original Collaborative Repository

[Shashwat Deshpande — X-RAG Auditor](https://github.com/Shashwat-Deshpande/X-RAG-Auditor)

Original development contributions remain attributed to their respective authors through the repository's Git history.

---

## 📚 Technical References

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)
- Sentence Transformers and Cross-Encoder architectures
- BAAI General Embedding models
- FAISS similarity search
- Natural Language Inference and textual entailment
- LangChain documentation
- PyMuPDF4LLM documentation

---

## 📜 Usage and Disclaimer

This project was developed for academic, educational and experimental research purposes.

The system is intended to assist document exploration and contextual information retrieval. It does not provide authoritative legal, financial or insurance advice.

Original source code and third-party components remain subject to their respective ownership and licensing terms.

---

<p align="center">
  <b>X-RAG</b><br>
  Explainability · Semantic Intelligence · Evidence-Grounded Inference
</p>

<p align="center">
  Transforming complex documentation into interpretable intelligence.
</p>
