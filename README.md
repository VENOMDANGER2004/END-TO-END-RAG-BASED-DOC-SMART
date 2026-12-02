# Document Smart – RAG-Based Document Q&A with OCR

An end-to-end Retrieval-Augmented Generation (RAG) system that reads mixed and scanned financial PDFs, splits them into logical documents, and answers questions with **page-level citations**, so every answer can be traced back to its source page.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Highlights

- Reads digital PDFs with **PyMuPDF** and falls back to **OCR (Tesseract)** for scanned pages.
- Uses an LLM to **classify each page** and detect where one document ends and the next begins. A 7-page mixed PDF was split into **6 logical documents**.
- A **confidence-scored query router** predicts which document type a question is about and searches a type-specific **FAISS** index when confidence is above **0.7**, otherwise the full index.
- Answers include the source document and page number.
- Retrieval was evaluated across **3 embedding models** and **3 retrieval setups**. Chunking, top-k, similarity threshold and reranker were tuned, and **BM25 hybrid search** was added.
- Served a **4-bit quantized Mistral 7B** on a T4 GPU (Transformers + BitsAndBytes) as a local LLM option.
- **Gradio** interface for uploading PDFs and chatting with them.

---

## How It Works

```
PDF upload
   │
   ▼
Text extraction (PyMuPDF) ──► OCR fallback (pytesseract) for scanned pages
   │
   ▼
LLM page classification + document-boundary detection ──► logical documents
   │
   ▼
Chunking with metadata (document type, page number)
   │
   ▼
Embeddings (all-MiniLM-L6-v2) ──► FAISS: one full index + one index per document type
   │
   ▼
Query router: predict document type + confidence
   ├── confidence > 0.7 ──► search the type-specific index
   └── otherwise        ──► search the full index
   │
   ▼
LLM answer generation with source document and page citations
```

---

## Tech Stack

| Area | Tools |
|------|-------|
| PDF and OCR | PyMuPDF (fitz), PyPDF2, pdfplumber, pytesseract, EasyOCR, PaddleOCR, OpenCV, pdf2image |
| RAG framework | LlamaIndex, LangChain text splitters |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2), BAAI/bge-small-en-v1.5 |
| Vector search | FAISS, ChromaDB, BM25 retriever |
| Reranking | SentenceTransformer reranker |
| LLMs | Google Gemini 2.0 Flash; Mistral 7B Instruct (4-bit via Transformers + BitsAndBytes, and GGUF Q4_K_M via llama.cpp); Phi-2 |
| Interface | Gradio |
| Runtime | Python, PyTorch, Google Colab (T4 GPU) |

---

## Repository Structure

The repository is a set of Jupyter notebooks that build the system step by step.

**Main application**

| Notebook | Purpose |
|----------|---------|
| `Enhanced_Document_Q&A_System_with_Intelligent_RAG_Pipeline (1).ipynb` | Complete system: extraction, OCR fallback, page classification, chunking, FAISS indices, query routing, cited answers and the Gradio UI |

**PDF extraction and OCR**

| Notebook | Purpose |
|----------|---------|
| `Python_Libraries_for_Data_Extraction (1).ipynb`, `PDFTEXTEXTRACT.ipynb` | Comparing PyPDF2, pdfplumber and PyMuPDF |
| `PDFSTRUCTUREDATA.ipynb`, `STRUCTUREDPARSEDDATA.ipynb` | Structured text and layout extraction with PyMuPDF |
| `OCR_based_PDF_Text_Detection_and_Extraction.ipynb`, `OCR_Based_PDF_Text_Extraction (1).ipynb`, `OCRBASEDPDFTEXTEXTRACTION2 (1).ipynb`, `PADDLEOCRTECHNIQUE.ipynb`, `BASICCV.ipynb` | OCR with Tesseract, EasyOCR and PaddleOCR, plus OpenCV pre-processing |
| `Resume_Parser_with_PyMuPDF (1).ipynb`, `RESUMEPARSERipynb.ipynb` | Applying the extraction pipeline to resumes |
| `CLEANTEXTCONTENT.ipynb`, `Data_Preprocessing.ipynb`, `DATA.ipynb`, `DATA (1).ipynb` | Text cleaning and data preparation |

**Classification and routing**

| Notebook | Purpose |
|----------|---------|
| `Designing_a_Page_Level_Detection_Strategy_Using_RAG (1).ipynb` | Page-level document-type detection |
| `RAGCLASSIFY ROUTING AND TEST.ipynb`, `Route_Queries.ipynb` | Classifying queries and routing them to the right documents |
| `RAGFORPDFPROCESSING.ipynb` | Page metadata classification with 4-bit Mistral 7B |

**Indexing, retrieval and evaluation**

| Notebook | Purpose |
|----------|---------|
| `CHUNKINGFORRETRIEVAL.ipynb`, `VECTORINDEXANDREAD FOR DOCUMENT.ipynb`, `INDEXFORCHATBOTDOCUMENT.ipynb`, `RAG BASED DOCUMENT SMART.ipynb` | Chunking strategies and vector indexing with LlamaIndex |
| `Advanced PDF Retrieval & Optimization with LlamaIndex` | Query expansion, BM25 hybrid retrieval and reranking |
| `RERANKINGFORPDFINFO (1).ipynb` | Reranking experiments |
| `RAGCONFIGEXP.ipynb` | Retrieval configuration experiments (top-k, similarity threshold, reranker) |
| `RAGEVALSANDCHAT (1).ipynb`, `TOKENIZATIONANDEVALRAGPDF.ipynb` | Retrieval evaluation and chatting with local models |
| `RAGPROMPTING.ipynb` | Prompt design for grounded answers |

**Local LLMs and chat interfaces**

| Notebook | Purpose |
|----------|---------|
| `GPUBASEDRAGPDF.ipynb` | Running Mistral 7B (GGUF, Q4_K_M) on GPU with llama.cpp |
| `CHATBOT.ipynb`, `GradioChatbot.ipynb` | Chat interfaces |

---

## Getting Started

1. Open `Enhanced_Document_Q&A_System_with_Intelligent_RAG_Pipeline (1).ipynb` in **Google Colab** (a GPU runtime is recommended).
2. Run the setup cells to install the dependencies (FAISS, LlamaIndex, sentence-transformers, Gradio, PyMuPDF, pytesseract and others). For OCR, Tesseract must also be available on the system (`apt-get install tesseract-ocr` in Colab).
3. Replace the placeholder `GEMINI_API_KEY = "URKEY"` with your own Gemini API key. Do not commit real keys.
4. Run all cells. The last cell starts the Gradio app and prints a public link.
5. Upload a PDF, wait for processing, then ask questions. Answers show the source document and page.

To try the local 4-bit Mistral 7B instead of Gemini, run `RAGFORPDFPROCESSING.ipynb` on a GPU runtime (T4 or better).

---

## Results

- Page classification split a 7-page mixed PDF into **6 logical documents**.
- Confidence-scored routing searches a type-specific index above **0.7 confidence**, so every answer traces to its source page.
- Retrieval tuning covered **3 embedding models** and **3 retrieval setups**, which led to BM25 hybrid search plus reranking.

---

## License

See [`LICENSE`](LICENSE).
