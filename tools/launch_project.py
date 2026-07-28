import os
import sys
import time
import subprocess
import webbrowser
import requests
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import LLM_MODEL_NAME, BASE_DIR
from src.utils.logger import logger

OLLAMA_URL = "http://localhost:11434"
STREAMLIT_PORT = 8501
STREAMLIT_URL = f"http://localhost:{STREAMLIT_PORT}"

def is_ollama_running() -> bool:
    """Checks if the Ollama API server is responsive on localhost:11434."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/version", timeout=2)
        return response.status_code == 200
    except Exception:
        return False

def start_ollama() -> float:
    """Launches Ollama server automatically if not already running.
    
    Returns:
        Startup duration in seconds.
    """
    if is_ollama_running():
        logger.info("Ollama server is already running.")
        return 0.0

    logger.info("Ollama server is not running. Starting Ollama automatically...")
    start_time = time.time()
    
    # Try launching ollama serve in background
    try:
        if sys.platform == "win32":
            subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        logger.error(f"Failed to start Ollama subprocess: {str(e)}")
        raise RuntimeError(f"Could not start Ollama: {str(e)}")

    # Wait for Ollama to become responsive
    max_wait = 30
    poll_interval = 0.5
    elapsed = 0.0

    while elapsed < max_wait:
        if is_ollama_running():
            duration = time.time() - start_time
            logger.info(f"Ollama server started successfully in {duration:.2f}s.")
            return duration
        time.sleep(poll_interval)
        elapsed += poll_interval

    raise TimeoutError(f"Ollama server failed to start within {max_wait} seconds.")

def verify_ollama_model(model_name: str = None) -> bool:
    """Verifies whether the target LLM model exists in local Ollama registry.
    
    Args:
        model_name: Model tag string (defaults to settings configuration).
        
    Returns:
        True if model exists and is ready, False otherwise.
    """
    if model_name is None:
        model_name = LLM_MODEL_NAME

    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            models_data = resp.json().get("models", [])
            installed_names = [m.get("name", "") for m in models_data]
            
            # Check exact or partial model tag match
            match_found = any(model_name in name or name in model_name for name in installed_names)
            if match_found:
                logger.info(f"Ollama model '{model_name}' verified in local registry.")
                return True
            else:
                logger.warning(f"Ollama model '{model_name}' not found in installed models: {installed_names}")
                return False
    except Exception as e:
        logger.error(f"Failed to verify Ollama model status: {str(e)}")
        return False
    return False

def is_streamlit_running(port: int = STREAMLIT_PORT) -> bool:
    """Checks if Streamlit application server is running."""
    try:
        url = f"http://localhost:{port}/_stcore/health"
        resp = requests.get(url, timeout=2)
        return resp.status_code == 200
    except Exception:
        try:
            resp = requests.get(f"http://localhost:{port}", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

def launch_streamlit(port: int = STREAMLIT_PORT) -> float:
    """Launches the Streamlit application server.
    
    Returns:
        Startup duration in seconds.
    """
    if is_streamlit_running(port):
        logger.info(f"Streamlit app is already running on http://localhost:{port}.")
        return 0.0

    logger.info(f"Launching Streamlit application on port {port}...")
    start_time = time.time()
    
    venv_python = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    python_bin = str(venv_python) if venv_python.exists() else sys.executable

    app_path = str(PROJECT_ROOT / "app.py")
    cmd = [
        python_bin, "-m", "streamlit", "run", app_path,
        "--server.headless=true",
        f"--server.port={port}"
    ]
    
    try:
        subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
    except Exception as e:
        logger.error(f"Failed to start Streamlit process: {str(e)}")
        raise RuntimeError(f"Could not start Streamlit: {str(e)}")

    # Wait for Streamlit health endpoint
    max_wait = 30
    poll_interval = 0.5
    elapsed = 0.0

    while elapsed < max_wait:
        if is_streamlit_running(port):
            duration = time.time() - start_time
            logger.info(f"Streamlit app launched successfully in {duration:.2f}s.")
            return duration
        time.sleep(poll_interval)
        elapsed += poll_interval

    raise TimeoutError(f"Streamlit app failed to launch within {max_wait} seconds.")

def launch_project(open_browser: bool = True, port: int = STREAMLIT_PORT) -> dict:
    """Complete automated launcher sequence.
    
    Args:
        open_browser: Set True to automatically open default browser.
        port: Streamlit port number.
        
    Returns:
        Dictionary of launcher performance metrics and health status.
    """
    print("=" * 70)
    print("🚀 AUTOMATIC PROJECT LAUNCHER — Offline Multimodal RAG System")
    print("=" * 70)

    # 1. Start / Verify Ollama
    ollama_start_time = start_ollama()
    ollama_healthy = is_ollama_running()
    model_verified = verify_ollama_model()

    # 2. Start / Verify Streamlit
    streamlit_start_time = launch_streamlit(port=port)
    streamlit_healthy = is_streamlit_running(port=port)

    url = f"http://localhost:{port}"

    # 3. Open Browser if requested
    if open_browser and streamlit_healthy:
        logger.info(f"Opening default web browser at {url}...")
        webbrowser.open(url)

    metrics = {
        "ollama_running": ollama_healthy,
        "ollama_startup_seconds": round(ollama_start_time, 2),
        "ollama_model_verified": model_verified,
        "streamlit_running": streamlit_healthy,
        "streamlit_startup_seconds": round(streamlit_start_time, 2),
        "application_url": url,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    print("\n" + "-" * 70)
    print(f"✅ Ollama Server: {'Connected 🟢' if ollama_healthy else 'Disconnected 🔴'} (Startup: {ollama_start_time:.2f}s)")
    print(f"✅ Ollama Model:  {'Verified 🟢' if model_verified else 'Warning ⚠️'}")
    print(f"✅ Streamlit App: {'Running 🟢' if streamlit_healthy else 'Failed 🔴'} (Startup: {streamlit_start_time:.2f}s)")
    print(f"🔗 Application URL: {url}")
    print("-" * 70 + "\n")

    return metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Automated Project Launcher")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--port", type=int, default=8501, help="Streamlit server port")
    args = parser.parse_args()

    launch_project(open_browser=not args.no_browser, port=args.port)
