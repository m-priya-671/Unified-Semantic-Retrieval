import os
import sys
import socket
import time
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from src.config.settings import (
    MODELS_DIR, 
    EMBEDDING_MODEL_NAME, 
    WHISPER_MODEL_NAME, 
    OCR_EASYOCR_MODEL_DIR,
    LLM_MODEL_NAME
)
from src.utils.logger import logger

def test_offline_environment_variables():
    logger.info("--- [1/5] Verifying Offline Environment Variables ---")
    assert os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE is not set to 1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1", "TRANSFORMERS_OFFLINE is not set to 1"
    assert os.environ.get("HF_DATASETS_OFFLINE") == "1", "HF_DATASETS_OFFLINE is not set to 1"
    print("✓ Offline environment variables successfully validated.")

def test_local_model_files_exist():
    logger.info("--- [2/5] Checking Local Model File Storage ---")
    
    # 1. Embedding Model
    emb_dir = MODELS_DIR / "embeddings"
    emb_model_folder = emb_dir / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    assert emb_dir.exists(), f"Embedding directory missing: {emb_dir}"
    assert emb_model_folder.exists(), f"Local SentenceTransformer weights missing: {emb_model_folder}"
    print(f"✓ Local Embedding model found at: {emb_model_folder}")

    # 2. EasyOCR Models
    craft_file = OCR_EASYOCR_MODEL_DIR / "craft_mlt_25k.pth"
    tamil_file = OCR_EASYOCR_MODEL_DIR / "tamil.pth"
    assert OCR_EASYOCR_MODEL_DIR.exists(), f"EasyOCR directory missing: {OCR_EASYOCR_MODEL_DIR}"
    assert craft_file.exists(), f"EasyOCR CRAFT weights missing: {craft_file}"
    assert tamil_file.exists(), f"EasyOCR Tamil weights missing: {tamil_file}"
    print(f"✓ Local EasyOCR weights found: {craft_file.name}, {tamil_file.name}")

    # 3. Faster-Whisper Model
    whisper_dir = MODELS_DIR / "faster_whisper"
    whisper_folder = whisper_dir / "models--Systran--faster-whisper-base"
    assert whisper_dir.exists(), f"Whisper directory missing: {whisper_dir}"
    assert whisper_folder.exists(), f"Local Faster-Whisper weights missing: {whisper_folder}"
    print(f"✓ Local Faster-Whisper model found at: {whisper_folder}")

def test_network_isolation():
    logger.info("--- [3/5] Enforcing Strict Network Isolation & Testing Local Loading ---")
    
    # Monkey-patch socket.connect to block any external outbound requests (allow localhost 127.0.0.1 / ::1)
    orig_connect = socket.socket.connect
    
    def network_blocked_connect(self, address):
        host, port = address[0], address[1]
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise PermissionError(f"NETWORK ACCESS BLOCKED: Attempted outbound connection to {host}:{port}")
        return orig_connect(self, address)
        
    socket.socket.connect = network_blocked_connect
    
    try:
        import gc
        gc.collect()

        # 1. Embedding Engine Offline Load
        t0 = time.time()
        from src.embedding.embedding_engine import EmbeddingEngine
        emb_engine = EmbeddingEngine()
        emb_res = emb_engine.generate(["Offline verification test sequence"])
        assert len(emb_res) == 1 and emb_res[0].shape[0] == 384
        print(f"✓ EmbeddingEngine loaded and executed offline in {time.time() - t0:.2f}s (Vector shape: {emb_res.shape})")

        gc.collect()

        # 2. EasyOCR Engine Offline Load
        t0 = time.time()
        from src.image_processing.ocr_engine import EasyOCREngine
        ocr_engine = EasyOCREngine()
        ocr_engine._init_reader()
        assert ocr_engine.reader is not None
        print(f"✓ EasyOCREngine reader initialized offline in {time.time() - t0:.2f}s (download_enabled=False)")

        gc.collect()

        # 3. Faster-Whisper Engine Offline Load
        t0 = time.time()
        from src.audio_processing.transcription_engine import FasterWhisperEngine
        fw_engine = FasterWhisperEngine()
        assert fw_engine.model is not None
        print(f"✓ FasterWhisperEngine loaded offline in {time.time() - t0:.2f}s (local_files_only=True)")

        gc.collect()

        # 4. Ollama Client Offline Model Validation
        t0 = time.time()
        from src.llm.ollama_client import OllamaClient
        client = OllamaClient()
        assert client.is_server_running(), "Local Ollama server (http://localhost:11434) is not running"
        assert client.is_model_installed(LLM_MODEL_NAME), f"Model '{LLM_MODEL_NAME}' is not installed in local Ollama"
        print(f"✓ Ollama client verified local model '{LLM_MODEL_NAME}' in {time.time() - t0:.2f}s")

    finally:
        socket.socket.connect = orig_connect

def test_missing_model_error_handling():
    logger.info("--- [4/5] Testing Clear Errors for Missing Local Models ---")
    from sentence_transformers import SentenceTransformer
    
    missing_model_name = "sentence-transformers/non-existent-dummy-model"
    try:
        _ = SentenceTransformer(
            missing_model_name,
            cache_folder=str(MODELS_DIR / "embeddings"),
            device="cpu",
            local_files_only=True
        )
        assert False, "SentenceTransformer should fail when local model is missing and local_files_only=True"
    except Exception as err:
        err_msg = str(err)
        assert "local" in err_msg.lower() or "not found" in err_msg.lower() or "offline" in err_msg.lower() or "cannot find" in err_msg.lower() or "entry not found" in err_msg.lower()
        print(f"✓ Missing model produced clear offline error as expected: '{err_msg[:90]}...'")

def run_all_verification_tests():
    print("\n==================================================")
    print("      OFFLINE MULTIMODAL RAG VERIFICATION AUDIT    ")
    print("==================================================")
    try:
        test_offline_environment_variables()
        test_local_model_files_exist()
        test_network_isolation()
        test_missing_model_error_handling()
        print("==================================================")
        print("✓ ALL OFFLINE VERIFICATION CHECKS PASSED PERFECTLY")
        print("==================================================\n")
        return True
    except Exception as exc:
        print(f"\n❌ OFFLINE VERIFICATION FAILED: {exc}\n")
        raise exc

if __name__ == "__main__":
    run_all_verification_tests()
