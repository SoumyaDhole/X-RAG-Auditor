🔍 X-RAG Auditor
X-RAG Auditor is an open-source evaluation framework built with Streamlit to audit, visualize, and stress-test RAG (Retrieval-Augmented Generation) pipelines. It helps developers identify "groundedness" issues, context leakage, and retrieval failures in their AI applications.

🚀 Key Features
Faithfulness Auditing: Checks if the answer is derived strictly from the retrieved context (no hallucinations).

Retrieval Precision: Evaluates if the top-K chunks provided to the LLM actually contain the answer.

Context Relevancy: Measures how much "noise" or irrelevant information is being fed into the prompt.

Interactive Dashboard: A clean Streamlit UI to upload datasets (JSONL/CSV) and visualize performance metrics.

Automated Testing: Support for "LLM-as-a-judge" to automatically score responses based on custom rubrics.

🛠️ Tech Stack
Frontend: Streamlit (for the interactive dashboard)

Orchestration: LangChain / LlamaIndex

Evaluation Core: Ragas / DeepEval

LLMs: OpenAI GPT-4o, Anthropic Claude 3.5, or local models via Ollama

Data Handling: Pandas & NumPy

Visualizations: Plotly / Altair

📋 Architecture
The auditor follows a three-step process to ensure your RAG pipeline is production-ready:

Input: Ingests your RAG system's logs (Query, Context, and Response).

Evaluation: Runs mathematical and LLM-based heuristics to calculate scores like Faithfulness and Answer Relevancy.

Audit Report: Generates a detailed breakdown of where the system failed (e.g., "Retrieved context was correct, but LLM ignored it").

⚙️ Installation
Clone the repository:

Bash

git clone https://github.com/yourusername/x-rag-auditor.git
cd x-rag-auditor
Create a virtual environment:

Bash

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install dependencies:

Bash

pip install -r requirements.txt
Set up environment variables:
Create a .env file and add your API keys:

Code snippet

OPENAI_API_KEY=your_key_here
🏃 Getting Started
To launch the auditor locally, run:

Bash

streamlit run app.py
📊 Evaluation Metrics
Groundedness: Does the response stay true to the source?

Answer Relevance: Does the response actually answer the user's question?

Context Recall: Did the search engine find all the necessary information?
