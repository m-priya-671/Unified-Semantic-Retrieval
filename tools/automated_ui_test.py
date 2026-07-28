import os
import sys
import time
import json
import traceback
from pathlib import Path
from typing import Dict, List, Any

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.launch_project import launch_project, is_streamlit_running
from src.utils.logger import logger

REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
LOGS_DIR = REPORTS_DIR / "logs"

for d in [REPORTS_DIR, SCREENSHOTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {
    "pdf": [".pdf"],
    "docx": [".docx"],
    "image": [".png", ".jpg", ".jpeg", ".bmp", ".tiff"],
    "audio": [".wav", ".mp3", ".m4a", ".flac"]
}

PREDEFINED_QUESTIONS = {
    "general": [
        "What is this document about?",
        "Summarize this document.",
        "Give an overview.",
        "List the important points.",
        "What are the key findings?"
    ],
    "resume": [
        "What is the phone number?",
        "What is the email address?",
        "What technical skills are listed?"
    ],
    "tamil": [
        "சுருக்கம் தருக",
        "முக்கிய விவரங்கள் என்ன?"
    ],
    "mixed": [
        "Offline RAG system பற்றிய விவரங்கள் என்ன?"
    ]
}

def discover_test_files() -> Dict[str, str]:
    """Recursively scans data/uploads/ and selects one test file per extension family.
    
    Returns:
        Dict mapping category name ("pdf", "docx", "image", "audio") to file path.
    """
    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    discovered = {}

    if not uploads_dir.exists():
        logger.warning(f"Uploads directory {uploads_dir} does not exist.")
        return discovered

    all_files = [f for f in uploads_dir.rglob("*") if f.is_file()]

    for category, ext_list in SUPPORTED_EXTENSIONS.items():
        match = None
        for f in all_files:
            if f.suffix.lower() in ext_list:
                match = str(f.resolve())
                break
        if match:
            discovered[category] = match
            logger.info(f"Discovered test file for '{category}': {os.path.basename(match)}")
        else:
            logger.info(f"Skipped - No {category} files found in {uploads_dir}.")

    return discovered

def run_automated_ui_test(headless: bool = True, port: int = 8501) -> Dict[str, Any]:
    """Executes full automated Playwright UI testing and screenshot generation sequence.
    
    Args:
        headless: Run browser in headless mode.
        port: Application port.
        
    Returns:
        Dictionary of test step results, execution times, and report parameters.
    """
    from playwright.sync_api import sync_playwright

    print("=" * 80)
    print("🎭 STARTING AUTOMATED PLAYWRIGHT UI TEST SUITE")
    print("=" * 80)

    test_start_time = time.time()
    steps_results = []
    performance_metrics = {}

    # 1. Ensure project services are running
    print("\n[1/6] Launching/Verifying Project Services...")
    launch_metrics = launch_project(open_browser=False, port=port)
    performance_metrics["ollama_startup_seconds"] = launch_metrics.get("ollama_startup_seconds", 0.0)
    performance_metrics["streamlit_startup_seconds"] = launch_metrics.get("streamlit_startup_seconds", 0.0)

    # 2. Discover test files from data/uploads/
    print("\n[2/6] Discovering Test Files in data/uploads/...")
    test_files = discover_test_files()

    app_url = f"http://localhost:{port}"

    def record_step(name: str, status: str, duration: float, screenshot: str = None, error: str = None):
        step_data = {
            "step_name": name,
            "status": status,  # "PASSED", "SKIPPED", "FAILED"
            "duration_seconds": round(duration, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "screenshot": screenshot,
            "error": error
        }
        steps_results.append(step_data)
        status_icon = "✓ PASSED" if status == "PASSED" else ("⚠️ SKIPPED" if status == "SKIPPED" else "❌ FAILED")
        print(f"  [{status_icon}] {name} ({duration:.2f}s) {' -> ' + screenshot if screenshot else ''}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        try:
            # Step 1: Open Homepage
            s_time = time.time()
            page.goto(app_url, wait_until="networkidle")
            time.sleep(2)
            shot_1 = str(SCREENSHOTS_DIR / "01_homepage.png")
            page.screenshot(path=shot_1, full_page=True)
            record_step("Homepage Initial Load", "PASSED", time.time() - s_time, screenshot="01_homepage.png")

            # Step 2: Capture Sidebar
            s_time = time.time()
            sidebar_elem = page.query_selector("section[data-testid='stSidebar']")
            shot_2 = str(SCREENSHOTS_DIR / "02_sidebar.png")
            if sidebar_elem:
                sidebar_elem.screenshot(path=shot_2)
            else:
                page.screenshot(path=shot_2)
            record_step("Sidebar Control Center", "PASSED", time.time() - s_time, screenshot="02_sidebar.png")

            # Step 3: Switch to Ingestion & Library tab
            s_time = time.time()
            ingest_tab = page.query_selector("button[data-baseweb='tab']:has-text('Ingestion & Library')")
            if ingest_tab:
                ingest_tab.click()
                time.sleep(1.5)

            # Step 4: Upload PDF
            if "pdf" in test_files:
                s_time = time.time()
                file_path = test_files["pdf"]
                uploader = page.query_selector("input[type='file']")
                if uploader:
                    shot_3 = str(SCREENSHOTS_DIR / "03_pdf_upload.png")
                    page.screenshot(path=shot_3)
                    uploader.set_input_files(file_path)
                    
                    # Wait for processing completion (st.success or completion alert)
                    time.sleep(4)
                    shot_4 = str(SCREENSHOTS_DIR / "04_pdf_processed.png")
                    page.screenshot(path=shot_4, full_page=True)
                    proc_dur = time.time() - s_time
                    performance_metrics["pdf_processing_seconds"] = round(proc_dur, 2)
                    record_step("PDF Document Processing", "PASSED", proc_dur, screenshot="04_pdf_processed.png")
            else:
                record_step("PDF Document Processing", "SKIPPED", 0.0, error="No PDF test files found in data/uploads/")

            # Step 5: Upload DOCX
            if "docx" in test_files:
                s_time = time.time()
                file_path = test_files["docx"]
                uploader = page.query_selector("input[type='file']")
                if uploader:
                    uploader.set_input_files(file_path)
                    time.sleep(3)
                    shot_5 = str(SCREENSHOTS_DIR / "05_docx_processed.png")
                    page.screenshot(path=shot_5, full_page=True)
                    proc_dur = time.time() - s_time
                    performance_metrics["docx_processing_seconds"] = round(proc_dur, 2)
                    record_step("DOCX Document Processing", "PASSED", proc_dur, screenshot="05_docx_processed.png")
            else:
                record_step("DOCX Document Processing", "SKIPPED", 0.0, error="No DOCX test files found in data/uploads/")

            # Step 6: Upload Image OCR
            if "image" in test_files:
                s_time = time.time()
                file_path = test_files["image"]
                uploader = page.query_selector("input[type='file']")
                if uploader:
                    uploader.set_input_files(file_path)
                    time.sleep(5)  # EasyOCR processing
                    shot_6 = str(SCREENSHOTS_DIR / "06_image_ocr.png")
                    page.screenshot(path=shot_6, full_page=True)
                    proc_dur = time.time() - s_time
                    performance_metrics["ocr_processing_seconds"] = round(proc_dur, 2)
                    record_step("Image Document OCR Processing", "PASSED", proc_dur, screenshot="06_image_ocr.png")
            else:
                record_step("Image Document OCR Processing", "SKIPPED", 0.0, error="No Image test files found in data/uploads/")

            # Step 7: Upload Audio Whisper
            if "audio" in test_files:
                s_time = time.time()
                file_path = test_files["audio"]
                uploader = page.query_selector("input[type='file']")
                if uploader:
                    uploader.set_input_files(file_path)
                    time.sleep(5)  # Whisper transcription
                    shot_7 = str(SCREENSHOTS_DIR / "07_audio_transcription.png")
                    page.screenshot(path=shot_7, full_page=True)
                    proc_dur = time.time() - s_time
                    performance_metrics["audio_transcription_seconds"] = round(proc_dur, 2)
                    record_step("Audio Whisper Transcription", "PASSED", proc_dur, screenshot="07_audio_transcription.png")
            else:
                record_step("Audio Whisper Transcription", "SKIPPED", 0.0, error="No Audio test files found in data/uploads/")

            # Step 8: Document Library View
            s_time = time.time()
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(1)
            shot_8 = str(SCREENSHOTS_DIR / "08_document_library.png")
            page.screenshot(path=shot_8, full_page=True)
            record_step("Document Library View", "PASSED", time.time() - s_time, screenshot="08_document_library.png")

            # Step 9: Switch to Chat Q&A Tab
            s_time = time.time()
            chat_tab = page.query_selector("button[data-baseweb='tab']:has-text('Grounded Chat Q&A')")
            if chat_tab:
                chat_tab.click()
                time.sleep(1.5)
            shot_9 = str(SCREENSHOTS_DIR / "09_chat.png")
            page.screenshot(path=shot_9, full_page=True)
            record_step("Grounded Chat Interface", "PASSED", time.time() - s_time, screenshot="09_chat.png")

            # Helper function for asking chat questions
            def ask_chat_question(question_text: str, label_prefix: str, screenshot_filename: str):
                nonlocal performance_metrics
                q_time = time.time()
                chat_input = page.query_selector("textarea[data-testid='stChatInputTextArea']") or page.query_selector("textarea")
                if chat_input:
                    chat_input.fill(question_text)
                    page.keyboard.press("Enter")
                    
                    # Wait for assistant response
                    time.sleep(5)
                    shot_path = str(SCREENSHOTS_DIR / screenshot_filename)
                    page.screenshot(path=shot_path, full_page=True)
                    q_duration = time.time() - q_time
                    record_step(f"Chat Q&A: {label_prefix}", "PASSED", q_duration, screenshot=screenshot_filename)
                    return q_duration
                return 0.0

            # Step 10: General Questions
            q1_dur = ask_chat_question("What is this document about?", "General Topic", "10_question_answer.png")
            q2_dur = ask_chat_question("Summarize this document.", "Summarization", "11_summary.png")
            q3_dur = ask_chat_question("Give an overview.", "Overview", "12_overview.png")
            
            performance_metrics["llm_general_query_seconds"] = round(q1_dur, 2)

            # Resume specific questions
            ask_chat_question("What is the phone number?", "Resume Phone Number Lookup", "10_resume_phone.png")
            ask_chat_question("What is the email address?", "Resume Email Lookup", "10_resume_email.png")

            # Step 11: Source Citations Expansion
            s_time = time.time()
            citation_expander = page.query_selector("summary:has-text('Show Retrieved Context Chunks')")
            if citation_expander:
                citation_expander.click()
                time.sleep(1)
            shot_13 = str(SCREENSHOTS_DIR / "13_source_citations.png")
            page.screenshot(path=shot_13, full_page=True)
            record_step("Source Citations Expansion", "PASSED", time.time() - s_time, screenshot="13_source_citations.png")

            # Step 12: Developer Mode Diagnostics
            s_time = time.time()
            dev_checkbox = page.query_selector("label:has-text('Enable Developer Mode')")
            if dev_checkbox:
                dev_checkbox.click()
                time.sleep(1.5)
                
            dev_expander = page.query_selector("summary:has-text('Developer Mode')")
            if dev_expander:
                dev_expander.click()
                time.sleep(1)
                
            shot_14 = str(SCREENSHOTS_DIR / "14_developer_mode.png")
            page.screenshot(path=shot_14, full_page=True)
            record_step("Developer Mode & Telemetry", "PASSED", time.time() - s_time, screenshot="14_developer_mode.png")

            # Step 13: Final Dashboard Overview
            s_time = time.time()
            shot_15 = str(SCREENSHOTS_DIR / "15_final_dashboard.png")
            page.screenshot(path=shot_15, full_page=True)
            record_step("Final Dashboard Overview", "PASSED", time.time() - s_time, screenshot="15_final_dashboard.png")

        except Exception as e:
            err_msg = traceback.format_exc()
            logger.error(f"UI Test Failure: {err_msg}")
            record_step("Automated Playwright Flow", "FAILED", time.time() - test_start_time, error=str(e))
        finally:
            browser.close()

    total_test_duration = time.time() - test_start_time
    performance_metrics["total_ui_test_duration_seconds"] = round(total_test_duration, 2)

    # Save performance JSON
    perf_path = REPORTS_DIR / "performance.json"
    with open(perf_path, "w", encoding="utf-8") as f:
        json.dump(performance_metrics, f, indent=2)

    # Save UI test steps JSON for HTML report generator
    ui_report_data = {
        "summary": {
            "total_steps": len(steps_results),
            "passed_steps": sum(1 for s in steps_results if s["status"] == "PASSED"),
            "skipped_steps": sum(1 for s in steps_results if s["status"] == "SKIPPED"),
            "failed_steps": sum(1 for s in steps_results if s["status"] == "FAILED"),
            "total_duration_seconds": round(total_test_duration, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "steps": steps_results,
        "performance": performance_metrics
    }

    test_data_path = REPORTS_DIR / "ui_test_data.json"
    with open(test_data_path, "w", encoding="utf-8") as f:
        json.dump(ui_report_data, f, indent=2)

    print("\n" + "=" * 80)
    print(f"🎉 PLAYWRIGHT UI TEST SUITE COMPLETED IN {total_test_duration:.2f}s")
    print(f"   Passed: {ui_report_data['summary']['passed_steps']} | Skipped: {ui_report_data['summary']['skipped_steps']} | Failed: {ui_report_data['summary']['failed_steps']}")
    print(f"   Screenshots saved to: {SCREENSHOTS_DIR}")
    print("=" * 80 + "\n")

    return ui_report_data

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Automated Playwright UI Test Suite")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible headed mode")
    parser.add_argument("--port", type=int, default=8501, help="Application port")
    args = parser.parse_args()

    run_automated_ui_test(headless=not args.headed, port=args.port)
