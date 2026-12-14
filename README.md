# AI-Driven Healthcare Knowledge Retrieval System

A local Streamlit application for document-grounded medical knowledge retrieval using RAG, LangGraph, LangChain, FAISS and API-based LLMs (Groq, OpenAI or Gemini). No Ollama/local LLM required.

## Setup (Conda)

```bash
conda env create -f "E:\INTTRVU\downloaded from LLMs\AI_Driven_Healthcare_RAG_Streamlit_Project\environment.yml"
conda activate healthcare_rag
```

Or in an existing Python 3.11 environment:

```bash
pip install -r requirements.txt
```

## API keys

Copy `.env.example` to `.env`, then add keys for whichever providers you use. The app also accepts a key in the sidebar.

- Groq: `GROQ_API_KEY`
- OpenAI: `OPENAI_API_KEY`
- Gemini: `GOOGLE_API_KEY`

## Run
From the project root:

```bash
streamlit run app.py
```

## Use

1. Select a provider/model in the sidebar.
2. Upload medical PDFs, DOCX or TXT documents.
3. Click **Index uploaded documents**.
4. Ask a question and review the answer and retrieved source snippets.

Uploaded documents persist in `data/documents/`, and the FAISS index persists in `data/vectorstore/`. Existing PDF, DOCX and TXT files in these document folders are listed in the sidebar. The app preserves the existing index if it cannot be loaded; indexing errors are shown rather than silently replacing it. The first indexing run downloads the small sentence-transformer embedding model to your local Hugging Face cache. This is an embedding model, not a generative LLM.

## Suggested initial data

Add documents you are authorized to use and ensure they are current and authoritative (e.g., public clinical guidelines, permitted textbook excerpts, approved pharmacology references). Copyrighted textbooks may have restrictions on uploading, indexing or distributing their contents.

## Safety and limitations

- Educational knowledge retrieval only, not diagnosis, prescribing, emergency triage, or individualized clinical advice.
- RAG accuracy depends on source quality, document coverage, chunking, retrieval and model behavior. Validate clinically important claims against original sources.
- No documents are bundled; add the data later.
- This starter implementation does not crawl websites or automatically update medical guidelines.
