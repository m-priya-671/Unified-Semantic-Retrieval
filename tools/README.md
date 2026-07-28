# 🛠️ Developer Toolkit — Offline Multimodal RAG System

A complete developer automation suite designed for project startup, end-to-end Playwright UI testing, screenshot generation, benchmarking, telemetry collection, and HTML report generation.

---

## 📁 Directory Structure

```text
tools/
├── launch_project.py       # Automatic service launcher (Ollama + Streamlit)
├── automated_ui_test.py    # Playwright end-to-end UI testing & screenshot capture
├── benchmark_app.py        # System benchmarking (CPU, RAM, Ingestion, Embedding, FAISS, LLM)
├── generate_report.py      # HTML dashboard & summary text report generator
├── cleanup.py              # Process cleanup, temp file removal & report archiving
└── README.md               # Toolkit documentation & user manual

reports/
├── screenshots/            # 15+ high-resolution automated test screenshots
├── logs/                   # Collected application and toolkit logs
├── performance.json        # Detailed execution & startup latency metrics
├── benchmark_results.json  # Comprehensive system benchmark telemetry
├── ui_test_report.html     # Interactive dark-themed HTML report dashboard
└── summary.txt             # Plain-text developer summary report
```

---

## 🚀 Key Features

1. **Automatic Project Launcher (`launch_project.py`)**:
   - Detects whether Ollama API is active (`http://localhost:11434`). Starts `ollama serve` automatically if offline.
   - Verifies local model installation (`phi3:mini`).
   - Launches Streamlit application (`app.py`) on `http://localhost:8501`.
   - Opens the default browser automatically.

2. **Automatic Test File Discovery**:
   - Recursively scans `data/uploads/` for sample files across PDF, DOCX, Image (PNG/JPG/BMP/TIFF), and Audio (WAV/MP3/M4A/FLAC).
   - Selects one file per format family for automated testing; skips missing types gracefully.

3. **Automated Playwright UI Testing (`automated_ui_test.py`)**:
   - Executes full browser workflow: Homepage load $\rightarrow$ Sidebar Control Center $\rightarrow$ Multi-format File Ingestion (PDF, DOCX, OCR Image, Whisper Audio) $\rightarrow$ Document Library Verification $\rightarrow$ Grounded Chat Q&A $\rightarrow$ Predefined Questions $\rightarrow$ Source Citations Expansion $\rightarrow$ Developer Telemetry Mode.
   - Captures 15+ step-by-step screenshots in `reports/screenshots/`.

4. **System Benchmarking (`benchmark_app.py`)**:
   - Measures CPU usage (%) and Memory consumption (MB) using `psutil`.
   - Measures indexing speeds per format, embedding model latency (`ms/chunk`), FAISS search latency (`ms`), and LLM answer generation time.

5. **HTML & Telemetry Reports (`generate_report.py`)**:
   - Produces `reports/ui_test_report.html` featuring interactive test status cards, embedded screenshot thumbnails with modal zoom, and hardware telemetry tables.
   - Produces `reports/summary.txt` and `reports/performance.json`.

6. **Cleanup Routine (`cleanup.py`)**:
   - Terminates Playwright processes, removes temporary files, and archives previous reports on demand.

---

## 💻 Quick Start Guide

### 1. Launch Project

To start Ollama, verify model status, launch Streamlit, and open the browser:

```bash
python tools/launch_project.py
```

*Flags:*
- `--no-browser`: Prevents opening default browser (useful for headless servers).
- `--port 8501`: Customizes Streamlit port.

---

### 2. Run Automated UI Tests & Screenshot Capture

To execute the automated Playwright test suite and capture all 15 screenshots:

```bash
python tools/automated_ui_test.py
```

*Flags:*
- `--headed`: Displays browser window during automated execution.

---

### 3. Run System Benchmarks

To benchmark resource utilization and pipeline latencies:

```bash
python tools/benchmark_app.py
```

---

### 4. Generate Reports & Consolidate Logs

To compile the HTML dashboard and text summary:

```bash
python tools/generate_report.py
```

---

### 5. Cleanup & Archive Reports

To remove temporary test files and clean up background processes:

```bash
python tools/cleanup.py
```

*Flags:*
- `--archive`: Archives existing `reports/` folder into `reports/archives/archive_YYYYMMDD_HHMMSS/`.

---

## 📊 Sample Output Reports

- **HTML Report**: Open `reports/ui_test_report.html` in any browser to view the interactive test execution dashboard.
- **Screenshots**: View individual step captures in `reports/screenshots/`:
  - `01_homepage.png`
  - `02_sidebar.png`
  - `03_pdf_upload.png`
  - `04_pdf_processed.png`
  - `05_docx_processed.png`
  - `06_image_ocr.png`
  - `07_audio_transcription.png`
  - `08_document_library.png`
  - `09_chat.png`
  - `10_question_answer.png`
  - `11_summary.png`
  - `12_overview.png`
  - `13_source_citations.png`
  - `14_developer_mode.png`
  - `15_final_dashboard.png`

---

## 🛡️ Implementation Guarantees

- **Production Independence**: All toolkit components reside strictly inside `tools/` and `reports/` without altering core production codebase (`src/` or `app.py`).
- **Pipeline Integrity**: Zero modifications to FAISS, Sentence Transformers, Ollama client, or RAG retrieval logic.
