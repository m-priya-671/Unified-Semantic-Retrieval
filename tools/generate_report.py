import os
import sys
import time
import json
import shutil
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Safe UTF-8 stdout on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.utils.logger import logger

REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
LOGS_DIR = REPORTS_DIR / "logs"

for d in [REPORTS_DIR, SCREENSHOTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def collect_logs():
    """Collects application, runtime, and system logs into reports/logs/."""
    src_logs = PROJECT_ROOT / "logs"
    if src_logs.exists():
        for log_file in src_logs.glob("*.log"):
            try:
                shutil.copy2(log_file, LOGS_DIR / log_file.name)
            except Exception:
                pass
                
    # Create an summary runtime log entry
    summary_log = LOGS_DIR / "toolkit_execution.log"
    with open(summary_log, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Report generation executed.\n")

def generate_summary_text(ui_data: Dict[str, Any], bench_data: Dict[str, Any]) -> str:
    """Generates plain text summary file (reports/summary.txt)."""
    summary = ui_data.get("summary", {})
    perf = ui_data.get("performance", {})
    res_usage = bench_data.get("resource_usage", {})
    idx_perf = bench_data.get("indexing_performance", {})
    emb_perf = bench_data.get("embedding_performance", {})
    faiss_perf = bench_data.get("retrieval_performance", {})
    llm_perf = bench_data.get("llm_performance", {})

    lines = [
        "=" * 70,
        "OFFLINE MULTIMODAL RAG SYSTEM — DEVELOPER TOOLKIT SUMMARY REPORT",
        "=" * 70,
        f"Generated At: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "1. AUTOMATED UI TEST SUMMARY",
        "----------------------------------------------------------------------",
        f"Total Test Steps:     {summary.get('total_steps', 0)}",
        f"Passed Steps:         {summary.get('passed_steps', 0)} 🟢",
        f"Skipped Steps:        {summary.get('skipped_steps', 0)} 🟡",
        f"Failed Steps:         {summary.get('failed_steps', 0)} 🔴",
        f"Total Test Duration:  {summary.get('total_duration_seconds', 0.0):.2f} seconds",
        "",
        "2. SYSTEM BENCHMARK & LATENCY TELEMETRY",
        "----------------------------------------------------------------------",
        f"CPU Usage:            {res_usage.get('cpu_usage_percent', 0.0)}%",
        f"Process Memory:       {res_usage.get('process_memory_mb', 0.0)} MB",
        f"System Memory:        {res_usage.get('system_memory_used_mb', 0.0)} MB / {res_usage.get('system_memory_total_mb', 0.0)} MB ({res_usage.get('system_memory_percent', 0.0)}%)",
        "",
        "Processing & Ingestion Speeds:",
        f"  • PDF Ingestion:     {idx_perf.get('avg_pdf_indexing_seconds', 'N/A')} s",
        f"  • DOCX Ingestion:    {idx_perf.get('avg_docx_indexing_seconds', 'N/A')} s",
        f"  • Image OCR:         {idx_perf.get('avg_image_indexing_seconds', 'N/A')} s",
        f"  • Audio Whisper:     {idx_perf.get('avg_audio_indexing_seconds', 'N/A')} s",
        "",
        "AI Pipeline Latencies:",
        f"  • Embedding Model:   {emb_perf.get('avg_embedding_latency_per_chunk_ms', 'N/A')} ms/chunk",
        f"  • FAISS Retrieval:   {faiss_perf.get('avg_faiss_retrieval_latency_ms', 'N/A')} ms",
        f"  • LLM Grounded Ans:  {llm_perf.get('answer_generation_seconds', 'N/A')} s ({llm_perf.get('inference_latency_ms', 'N/A')} ms inference)",
        "",
        "3. TEST STEPS BREAKDOWN",
        "----------------------------------------------------------------------"
    ]

    for idx, s in enumerate(ui_data.get("steps", []), 1):
        status = s.get("status", "UNKNOWN")
        badge = "🟢 PASSED" if status == "PASSED" else ("🟡 SKIPPED" if status == "SKIPPED" else "🔴 FAILED")
        name = s.get("step_name", "")
        dur = s.get("duration_seconds", 0.0)
        shot = s.get("screenshot", "None")
        lines.append(f" Step {idx:02d}: [{badge}] {name:<35} ({dur:5.2f}s) | Shot: {shot}")
        if s.get("error"):
            lines.append(f"          Error: {s.get('error')}")

    lines.extend([
        "",
        "=" * 70,
        "END OF SUMMARY REPORT",
        "=" * 70
    ])

    text_content = "\n".join(lines)
    summary_path = REPORTS_DIR / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(text_content)

    return text_content

def generate_html_report(ui_data: Dict[str, Any], bench_data: Dict[str, Any]) -> str:
    """Generates modern glassmorphic HTML test report (reports/ui_test_report.html)."""
    summary = ui_data.get("summary", {})
    steps = ui_data.get("steps", [])
    res_usage = bench_data.get("resource_usage", {})
    idx_perf = bench_data.get("indexing_performance", {})
    emb_perf = bench_data.get("embedding_performance", {})
    faiss_perf = bench_data.get("retrieval_performance", {})
    llm_perf = bench_data.get("llm_performance", {})

    passed = summary.get("passed_steps", 0)
    skipped = summary.get("skipped_steps", 0)
    failed = summary.get("failed_steps", 0)
    total = summary.get("total_steps", 0)
    duration = summary.get("total_duration_seconds", 0.0)

    # Build steps HTML rows
    step_rows = []
    for idx, s in enumerate(steps, 1):
        status = s.get("status", "UNKNOWN")
        name = s.get("step_name", "")
        dur = s.get("duration_seconds", 0.0)
        timestamp = s.get("timestamp", "")
        shot_filename = s.get("screenshot")
        err = s.get("error", "")

        if status == "PASSED":
            badge_class = "badge-passed"
            status_label = "PASSED ✓"
        elif status == "SKIPPED":
            badge_class = "badge-skipped"
            status_label = "SKIPPED ⚠️"
        else:
            badge_class = "badge-failed"
            status_label = "FAILED ❌"

        shot_html = ""
        if shot_filename:
            shot_rel_path = f"screenshots/{shot_filename}"
            shot_html = f"""
            <a href="{shot_rel_path}" target="_blank">
                <img src="{shot_rel_path}" class="step-thumb" alt="{name}" loading="lazy" />
            </a>
            """
        else:
            shot_html = "<span class='no-shot'>N/A</span>"

        err_html = f"<div class='error-box'>{err}</div>" if err else ""

        row = f"""
        <div class="step-card">
            <div class="step-header">
                <div class="step-title">
                    <span class="step-num">#{idx:02d}</span> {name}
                </div>
                <span class="badge {badge_class}">{status_label}</span>
            </div>
            <div class="step-meta">
                <span>⏱️ Duration: <strong>{dur:.2f}s</strong></span>
                <span>📅 Timestamp: <strong>{timestamp}</strong></span>
            </div>
            {err_html}
            <div class="step-shot-container">
                {shot_html}
            </div>
        </div>
        """
        step_rows.append(row)

    steps_html = "\n".join(step_rows)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Offline RAG — Developer Toolkit & UI Test Report</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --border-color: rgba(255, 255, 255, 0.1);
            --accent-purple: #8b5cf6;
            --accent-indigo: #6366f1;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            padding: 40px 20px;
            line-height: 1.6;
        }}

        .container {{
            max-width: 1300px;
            margin: 0 auto;
        }}

        header {{
            margin-bottom: 40px;
            text-align: center;
        }}

        h1 {{
            font-family: 'Outfit', sans-serif;
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #a855f7 0%, #6366f1 50%, #ec4899 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }}

        .subtitle {{
            color: var(--text-secondary);
            font-size: 1.1rem;
        }}

        /* Summary Stats Cards */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}

        .stat-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
            transition: transform 0.2s ease;
        }}

        .stat-card:hover {{
            transform: translateY(-3px);
        }}

        .stat-val {{
            font-family: 'Outfit', sans-serif;
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 4px;
        }}

        .stat-lbl {{
            color: var(--text-secondary);
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
        }}

        .val-passed {{ color: var(--success); }}
        .val-skipped {{ color: var(--warning); }}
        .val-failed {{ color: var(--danger); }}
        .val-duration {{ color: #38bdf8; }}

        /* Telemetry Section */
        .section-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 20px;
            border-bottom: 2px solid var(--border-color);
            padding-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .telemetry-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}

        .telemetry-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 24px;
        }}

        .telemetry-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}

        .telemetry-table td {{
            padding: 10px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 0.95rem;
        }}

        .telemetry-table td:last-child {{
            text-align: right;
            font-weight: 700;
            color: #e2e8f0;
        }}

        /* Steps List Grid */
        .steps-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
            gap: 24px;
            margin-bottom: 40px;
        }}

        .step-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 20px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}

        .step-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }}

        .step-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.1rem;
            font-weight: 700;
        }}

        .step-num {{
            color: var(--accent-purple);
            margin-right: 6px;
        }}

        .badge {{
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
        }}

        .badge-passed {{ background: rgba(16, 185, 129, 0.2); color: var(--success); border: 1px solid var(--success); }}
        .badge-skipped {{ background: rgba(245, 158, 11, 0.2); color: var(--warning); border: 1px solid var(--warning); }}
        .badge-failed {{ background: rgba(239, 68, 68, 0.2); color: var(--danger); border: 1px solid var(--danger); }}

        .step-meta {{
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin-bottom: 14px;
        }}

        .step-shot-container {{
            margin-top: 10px;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid var(--border-color);
            background: #000;
        }}

        .step-thumb {{
            width: 100%;
            height: 220px;
            object-fit: cover;
            object-position: top;
            display: block;
            transition: transform 0.3s ease;
            cursor: pointer;
        }}

        .step-thumb:hover {{
            transform: scale(1.03);
        }}

        .error-box {{
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid var(--danger);
            color: #fca5a5;
            padding: 10px;
            border-radius: 8px;
            font-size: 0.85rem;
            margin-bottom: 12px;
            word-break: break-word;
        }}

        footer {{
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-top: 60px;
            border-top: 1px solid var(--border-color);
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Offline Multimodal RAG — Developer Toolkit</h1>
            <p class="subtitle">Automated Playwright UI Test & System Benchmark Report | {time.strftime('%Y-%m-%d %H:%M:%S')}</p>
        </header>

        <!-- Executive Summary Cards -->
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-val">{total}</div>
                <div class="stat-lbl">Total Test Steps</div>
            </div>
            <div class="stat-card">
                <div class="stat-val val-passed">{passed}</div>
                <div class="stat-lbl">Passed Steps</div>
            </div>
            <div class="stat-card">
                <div class="stat-val val-skipped">{skipped}</div>
                <div class="stat-lbl">Skipped Steps</div>
            </div>
            <div class="stat-card">
                <div class="stat-val val-failed">{failed}</div>
                <div class="stat-lbl">Failed Steps</div>
            </div>
            <div class="stat-card">
                <div class="stat-val val-duration">{duration:.2f}s</div>
                <div class="stat-lbl">Total Execution Time</div>
            </div>
        </div>

        <!-- Telemetry Breakdown -->
        <div class="section-title">⚡ System Performance & Benchmark Telemetry</div>
        <div class="telemetry-grid">
            <div class="telemetry-card">
                <h3>🖥️ Hardware & Memory Utilization</h3>
                <table class="telemetry-table">
                    <tr><td>CPU Usage</td><td>{res_usage.get('cpu_usage_percent', 0.0)}%</td></tr>
                    <tr><td>Process Memory (RSS)</td><td>{res_usage.get('process_memory_mb', 0.0)} MB</td></tr>
                    <tr><td>System Memory Used</td><td>{res_usage.get('system_memory_used_mb', 0.0)} MB</td></tr>
                    <tr><td>Total System Memory</td><td>{res_usage.get('system_memory_total_mb', 0.0)} MB</td></tr>
                </table>
            </div>

            <div class="telemetry-card">
                <h3>📁 Multi-Format Ingestion Speeds</h3>
                <table class="telemetry-table">
                    <tr><td>PDF Document Ingestion</td><td>{idx_perf.get('avg_pdf_indexing_seconds', 'N/A')} s</td></tr>
                    <tr><td>DOCX Document Ingestion</td><td>{idx_perf.get('avg_docx_indexing_seconds', 'N/A')} s</td></tr>
                    <tr><td>Image EasyOCR Processing</td><td>{idx_perf.get('avg_image_indexing_seconds', 'N/A')} s</td></tr>
                    <tr><td>Audio Whisper Transcription</td><td>{idx_perf.get('avg_audio_indexing_seconds', 'N/A')} s</td></tr>
                </table>
            </div>

            <div class="telemetry-card">
                <h3>🧠 Vector Store & AI Pipeline</h3>
                <table class="telemetry-table">
                    <tr><td>Embedding Model Latency</td><td>{emb_perf.get('avg_embedding_latency_per_chunk_ms', 'N/A')} ms/chunk</td></tr>
                    <tr><td>FAISS Search Latency</td><td>{faiss_perf.get('avg_faiss_retrieval_latency_ms', 'N/A')} ms</td></tr>
                    <tr><td>Ollama Server Status</td><td>{llm_perf.get('ollama_status', 'N/A')}</td></tr>
                    <tr><td>LLM Answer Generation Time</td><td>{llm_perf.get('answer_generation_seconds', 'N/A')} s</td></tr>
                </table>
            </div>
        </div>

        <!-- Test Steps Breakdown -->
        <div class="section-title">📸 Playwright Automated Test Flow & Screenshots</div>
        <div class="steps-grid">
            {steps_html}
        </div>

        <footer>
            Offline Multimodal RAG System — Developer Toolkit Automation Suite | Independent Verification Suite
        </footer>
    </div>
</body>
</html>
"""

    html_path = REPORTS_DIR / "ui_test_report.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return str(html_path)

def generate_report():
    """Generates both summary.txt and ui_test_report.html."""
    print("=" * 80)
    print("📊 GENERATING DEVELOPER TOOLKIT REPORTS")
    print("=" * 80)

    collect_logs()

    ui_data_path = REPORTS_DIR / "ui_test_data.json"
    bench_data_path = REPORTS_DIR / "benchmark_results.json"

    ui_data = {}
    if ui_data_path.exists():
        with open(ui_data_path, "r", encoding="utf-8") as f:
            ui_data = json.load(f)

    bench_data = {}
    if bench_data_path.exists():
        with open(bench_data_path, "r", encoding="utf-8") as f:
            bench_data = json.load(f)

    summary_text = generate_summary_text(ui_data, bench_data)
    html_report_path = generate_html_report(ui_data, bench_data)

    print(f"\n✅ Plain text summary generated: {REPORTS_DIR / 'summary.txt'}")
    print(f"✅ HTML Report generated:       {html_report_path}")
    print(f"✅ Logs collected into:        {LOGS_DIR}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    generate_report()
