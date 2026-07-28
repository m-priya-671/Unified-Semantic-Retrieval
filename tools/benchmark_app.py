import os
import sys
import time
import json
import psutil
import numpy as np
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

from src.ingestion.parser_factory import ParserFactory
from src.text_processing import DocumentConverter, ChunkingEngine
from src.embedding import EmbeddingManager
from src.vector_store import IndexManager
from src.retrieval import RetrievalManager, RetrievalConfig
from src.llm import LLMManager
from src.utils.logger import logger

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def get_system_resource_usage() -> Dict[str, Any]:
    """Measures current CPU usage, total memory, and memory consumed by python process."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    sys_mem = psutil.virtual_memory()
    
    return {
        "process_memory_mb": round(mem_info.rss / (1024 * 1024), 2),
        "system_memory_used_mb": round(sys_mem.used / (1024 * 1024), 2),
        "system_memory_total_mb": round(sys_mem.total / (1024 * 1024), 2),
        "system_memory_percent": sys_mem.percent,
        "cpu_usage_percent": psutil.cpu_percent(interval=0.1)
    }

def benchmark_indexing() -> Dict[str, Any]:
    """Benchmarks indexing pipeline across sample files in data/uploads/."""
    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    results = {}
    
    if not uploads_dir.exists():
        return results
        
    sample_files = [f for f in uploads_dir.glob("*") if f.is_file() and not f.name.startswith(".")]
    
    cat_times = {}
    for f_path in sample_files:
        ext = f_path.suffix.lower().lstrip(".")
        cat = "image" if ext in ["png", "jpg", "jpeg", "bmp", "tiff"] else ("audio" if ext in ["mp3", "wav", "m4a", "flac"] else ext)
        
        try:
            start = time.time()
            parser = ParserFactory.get_parser(ext)
            docs = parser.parse(str(f_path))
            dur = time.time() - start
            
            if cat not in cat_times:
                cat_times[cat] = []
            cat_times[cat].append(dur)
        except BaseException as e:
            logger.warning(f"Benchmark parse skipped for {f_path.name}: {str(e)}")
            
    for cat, times in cat_times.items():
        results[f"avg_{cat}_indexing_seconds"] = round(sum(times) / len(times), 3) if times else 0.0
        
    return results

def benchmark_embedding() -> Dict[str, Any]:
    """Benchmarks embedding generation latency across synthetic text batches."""
    sample_texts = [
        "Offline Retrieval Augmented Generation system with local vector storage.",
        "Tamil language text extraction and multilingual embedding alignment.",
        "Deep Learning based OCR and speech transcription pipeline benchmark.",
        "High performance similarity search using FAISS and sentence transformers.",
        "Structured chunking, citation mapping, and LLM grounded response validation."
    ] * 4  # 20 samples
    
    emb_mgr = EmbeddingManager()
    
    # Warmup
    emb_mgr.embed_chunks([])
    
    from src.text_processing.chunk import Chunk
    dummy_chunks = [
        Chunk(
            chunk_id=f"chk_{i}",
            document_id="doc_bm",
            chunk_index=i,
            text=t,
            metadata={},
            token_estimate=len(t)//4,
            character_count=len(t)
        ) for i, t in enumerate(sample_texts)
    ]
    vectors, _ = emb_mgr.embed_chunks(dummy_chunks, batch_size=32)
    dur_ms = (time.time() - start) * 1000.0
    
    return {
        "sample_chunks_count": len(sample_texts),
        "total_embedding_latency_ms": round(dur_ms, 2),
        "avg_embedding_latency_per_chunk_ms": round(dur_ms / len(sample_texts), 2)
    }

def benchmark_retrieval() -> Dict[str, Any]:
    """Benchmarks FAISS vector retrieval latency."""
    idx_mgr = IndexManager()
    if idx_mgr.engine.total == 0:
        # Create dummy vector if index empty
        dummy_vec = np.random.randn(1, 384).astype(np.float32)
        dummy_vec /= np.linalg.norm(dummy_vec)
    else:
        dummy_vec = np.random.randn(1, 384).astype(np.float32)
        dummy_vec /= np.linalg.norm(dummy_vec)

    latencies = []
    for _ in range(10):
        start = time.time()
        sims, ids = idx_mgr.raw_search(dummy_vec[0], top_k=5)
        latencies.append((time.time() - start) * 1000.0)
        
    return {
        "retrieval_iterations": len(latencies),
        "avg_faiss_retrieval_latency_ms": round(sum(latencies) / len(latencies), 3),
        "min_faiss_retrieval_latency_ms": round(min(latencies), 3),
        "max_faiss_retrieval_latency_ms": round(max(latencies), 3)
    }

def benchmark_llm() -> Dict[str, Any]:
    """Benchmarks local Ollama generation time."""
    llm_mgr = LLMManager()
    if not llm_mgr.client.is_server_running():
        return {"ollama_status": "Disconnected", "avg_answer_generation_seconds": 0.0}
        
    query = "What is the core purpose of an offline RAG system?"
    start = time.time()
    try:
        ret_mgr = RetrievalManager()
        search_res = ret_mgr.search(query, config=RetrievalConfig(top_k=2))
        ans_res = llm_mgr.generate_grounded_answer(search_res)
        dur = time.time() - start
        
        return {
            "ollama_status": "Connected 🟢",
            "model_name": llm_mgr.model_name,
            "answer_generation_seconds": round(dur, 2),
            "inference_latency_ms": round(ans_res.latency_metrics.get("inference_time_ms", 0.0), 2)
        }
    except Exception as e:
        return {"ollama_status": "Error", "error": str(e), "answer_generation_seconds": 0.0}

def run_benchmark() -> Dict[str, Any]:
    """Executes full benchmark suite and saves benchmark_results.json."""
    print("=" * 80)
    print("⚡ SYSTEM BENCHMARKING SUITE — Offline Multimodal RAG")
    print("=" * 80)

    start_bench = time.time()
    
    print("\n[1/5] Measuring System Resource Utilization...")
    res_usage = get_system_resource_usage()
    print(f"   CPU Usage: {res_usage['cpu_usage_percent']}% | Memory Used: {res_usage['process_memory_mb']} MB (Process) / {res_usage['system_memory_used_mb']} MB (System)")
    
    print("\n[2/5] Benchmarking Multi-Format Ingestion Parsers...")
    idx_bench = benchmark_indexing()
    for k, v in idx_bench.items():
        print(f"   {k}: {v}s")

    print("\n[3/5] Benchmarking Multilingual Embedding Model...")
    emb_bench = benchmark_embedding()
    print(f"   Avg Embedding Latency: {emb_bench['avg_embedding_latency_per_chunk_ms']} ms/chunk")

    print("\n[4/5] Benchmarking FAISS Vector Nearest-Neighbor Search...")
    faiss_bench = benchmark_retrieval()
    print(f"   Avg FAISS Search Latency: {faiss_bench['avg_faiss_retrieval_latency_ms']} ms")

    print("\n[5/5] Benchmarking LLM Grounded Generation...")
    llm_bench = benchmark_llm()
    print(f"   LLM Status: {llm_bench.get('ollama_status')} | Answer Generation: {llm_bench.get('answer_generation_seconds')}s")

    total_bench_duration = time.time() - start_bench

    benchmark_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_duration_seconds": round(total_bench_duration, 2),
        "resource_usage": res_usage,
        "indexing_performance": idx_bench,
        "embedding_performance": emb_bench,
        "retrieval_performance": faiss_bench,
        "llm_performance": llm_bench
    }

    output_path = REPORTS_DIR / "benchmark_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)

    print("\n" + "=" * 80)
    print(f"🎉 BENCHMARK SUITE COMPLETED IN {total_bench_duration:.2f}s")
    print(f"   Results saved to: {output_path}")
    print("=" * 80 + "\n")

    return benchmark_data

if __name__ == "__main__":
    run_benchmark()
