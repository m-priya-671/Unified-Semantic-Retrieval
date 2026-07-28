# Unified Offline Multimodal RAG System

An offline, production-ready Multimodal Retrieval-Augmented Generation (RAG) system running entirely on Windows. This application enables ingestion, parsing, OCR, audio transcription, vector indexing, hybrid semantic search, context reranking, and local LLM generation across heterogeneous documents (PDFs, Word documents, Images, Audios) with zero cloud dependencies, prioritizing complete privacy and local performance.

---

## 🚀 Features

- **Multimodal Document Ingestion**: Ingests PDFs, DOCX, TXT, Images (PNG/JPG/WEBP), and Audio files (MP3/WAV/M4A).
- **OCR Engine Coordinator**: Routes images and scanned PDFs through Tesseract OCR and EasyOCR with automatic image preprocessing (CLAHE contrast correction, noise reduction, auto-rotation).
- **Audio Transcription Pipeline**: Local Whisper transcription for audio files.
- **Hierarchical Text Chunking**: Semantic sentence splitter (`500` char target chunk size, `100` char overlap) with document owner and page reference preservation.
- **FAISS Vector Index & SQLite Metadata**: Local vector search index (`IndexFlatIP`) backed by SQLite metadata storage.
- **Multi-Signal Hybrid Ranking**: Combines MiniLM embedding cosine similarity (`0.40`), keyword BM25 frequency (`0.20`), section relevance (`0.20`), and document ownership score (`0.20`) with cross-document contamination filtering.
- **Local LLM Integration**: Grounded generation using Ollama (`phi3:mini` or `llama3`) running locally.
- **Intent-Aware Structured Prompts**: Specialized prompt templates for Fact Lookups (Phone, Email, CGPA), Bulleted Lists (Projects, Skills, Certifications), Balanced 6-Section Summaries, and 9-Category Markdown Comparison Tables.
- **Source Attribution & Anti-Hallucination**: Grouped and deduplicated source citations (`Resume.pdf (Page 1)`) with strict proper noun grounding validation.
- **Developer Mode Telemetry**: Real-time pipeline stage telemetry displaying stage reached, fallback trigger stage, fallback reason, intent, thresholding, prompt budgeting, and full final retrieval ranking tables.

---

## 🛠️ Technology Stack

- **UI Dashboard**: Streamlit, Custom Vanilla CSS
- **Vector Search & Storage**: FAISS (`faiss-cpu`), SQLite
- **Embedding Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Local PyTorch)
- **Local LLM Engine**: Ollama (`phi3:mini` / `llama3.2`)
- **Document Extractor**: PyMuPDF (`fitz`), `python-docx`
- **OCR & Computer Vision**: Tesseract OCR (`pytesseract`), EasyOCR, OpenCV, Pillow
- **Audio Processing**: OpenAI Whisper (`whisper`)
- **System OS**: Windows 11 (100% Offline Capable)

---

## 📁 Project Architecture

```
                                [ Streamlit Dashboard (app.py) ]
                                                │
                                  ┌─────────────┴─────────────┐
                                  ▼                           ▼
                        [ Ingestion Pipeline ]     [ Semantic Search & LLM ]
                                  │                           │
                    ┌─────────────┼─────────────┐             ├── Intent Classification & Query Parsing
                    ▼             ▼             ▼             ├── FAISS Vector Search & Metadata Store
               [ Document ]   [ Image OCR ]  [ Audio ]        ├── Hybrid Ranking & Contamination Filter
               (PDF/DOCX)      (Tesseract)   (Whisper)        ├── Context Builder & Sentence Dedup
                                                              ├── Prompt Builder & Budgeting
                                                              ├── Ollama Local LLM Inference
                                                              └── Response Validator & Attribution
```

---

## ⚙️ Installation & Setup

### Minimum Requirements

• Windows 10/11
• Python 3.12
• 8 GB RAM (16 GB recommended)
• 10 GB free storage
• Ollama installed
• Tesseract OCR installed

### Prerequisites
1. **Python 3.12** on Windows.
2. **Tesseract OCR** installed on Windows with `tesseract.exe` in system `PATH`.
3. **Ollama for Windows** installed with `phi3:mini` model downloaded (`ollama pull phi3:mini`).

### Setup Instructions
1. Clone repository:
   ```powershell
   git clone https://github.com/rupeshkumar006/Unified-Multi-Retrieval-System.git
   cd Unified-Multi-Retrieval-System
   ```
2. Activate virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 🖥️ Running the Application

1. Ensure Ollama service is active:
   ```powershell
   ollama serve
   ```
2. Launch Streamlit app:
   ```powershell
   .\venv\Scripts\streamlit run app.py
   ```
3. Open browser at `http://localhost:8501`.

---

## 🔧 Developer Mode

Toggle **Developer Mode** in the Streamlit sidebar to view comprehensive pipeline telemetry:
- **Pipeline Stage Reached**: Stage where execution completed or fallback triggered.
- **Fallback Trigger Stage & Reason**: Precise diagnostic reason if fallback occurs.
- **Intent & Retrieval Analysis**: Detected intent, candidate entities, document owners, similarity scores, and similarity thresholds.
- **Final Retrieval Ranking Table**: Interactive table showing Rank #, Source File, Chunk ID, Hybrid Score, Embedding Score, Entity Boost, and Document Score.
- **Response Validation**: Grounding check decision, unsupported proper noun count, and semantic overlap score.

---

## 📄 License

This project is licensed under the MIT License.
