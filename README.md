# 🛡️ X-RAG: Explainable Insurance Policy Auditor

A sophisticated **Retrieval-Augmented Generation (RAG)** system designed to audit complex insurance documents (Star Health Assure). It uses **HyDE (Hypothetical Document Embeddings)** and **Cross-Encoder Reranking** to provide verifiable, hallucination-free answers.

Unlike standard LLMs that "guess" answers, this system fetches the exact legal clause from the PDF, reranks it for precision, and provides a **Faithfulness Score** to ensure zero hallucinations.

## 🚀 Features

* **Structure-Aware Parsing:** Converts PDFs to Markdown via `PyMuPDF4LLM` to preserve tables and headers.
* **HyDE Query Expansion:** Generates hypothetical answers to bridge the gap between user questions and legal jargon.
* **Two-Stage Retrieval:** Combines fast Bi-Encoder search with deep Cross-Encoder reranking.
* **Explainable AI (XAI):** Displays the exact "Source Evidence" chunks used to generate every answer.
* **Automated Evaluation:** Real-time **Faithfulness Scoring** based on NLI (Natural Language Inference) logic.
* **Interactive UI:** Modern Streamlit interface with adjustable retrieval parameters.

## 🧠 How It Works

1.  **Ingestion:** Policy PDF is converted to Markdown and split into **Semantic Chunks**.
2.  **Expansion:** User query is expanded using **HyDE** to improve retrieval relevance.
3.  **Retrieval:** **FAISS** finds the top-k most similar chunks using `BGE-Small` embeddings.
4.  **Reranking:** A **Cross-Encoder (MiniLM)** re-scores chunks to prioritize the most "truthful" evidence.
5.  **Generation:** **Llama-3.3-70B** synthesizes an answer strictly grounded in the reranked context.
6.  **Audit:** The system calculates a **Faithfulness Score** (0.0 - 1.0) to verify the answer against the source.



## 🛠️ Tech Stack

| **Component** | **Technology** |
| :--- | :--- |
| **LLM** | Llama-3.3-70B (via Groq API) |
| **Framework** | LangChain |
| **Vector DB** | FAISS (Facebook AI Similarity Search) |
| **Embeddings** | BAAI/bge-small-en-v1.5 |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| **Parsing** | PyMuPDF4LLM |
| **UI** | Streamlit |

## 📂 Project Structure

```text
X-RAG-Insurance/
│
├── src/
│   ├── ingestion.py      # PDF parsing & Markdown conversion
│   ├── retrieval.py      # HyDE & FAISS vector search
│   ├── reranker.py       # Cross-Encoder logic
│   └── evaluation.py     # Faithfulness & Cosine Similarity scoring
│
├── data/
│   └── policy_docs/      # Star Health Assure PDF storage
│
├── app.py                # Streamlit UI & Main Logic
├── requirements.txt      # Dependency list
└── README.md             # Project documentation
```

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ShashwatDeshpande/X-RAG-Insurance.git
   cd X-RAG-Insurance
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Running the Project

1. **Set your API Key:**
   ```cmd
   set GROQ_API_KEY=your_key_here
   ```

2. **Start the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

## 📄 Example Output

| User Question | Faithfulness | Status |
| :--- | :--- | :--- |
| "What is the waiting period for Hypertension?" | 0.94 | ✅ Verified |
| "Does this cover dental surgery in the USA?" | 0.88 | ✅ Exclusion Found |
| "Can I claim for a pre-existing broken leg?" | 0.42 | ⚠️ Low Evidence |

## 📌 Future Improvements

* **Multi-Policy Comparison:** Compare Star Health vs. HDFC Ergo side-by-side.
* **Agentic LangGraph:** Add a self-correction loop if the Faithfulness score is < 0.5.
* **OCR Integration:** Support for scanned/handwritten policy notes.

## 📜 License

This project is developed for academic and educational purposes.
