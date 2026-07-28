import os
import sys
import time
import numpy as np
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from src.config.settings import LLM_MODEL_NAME
from src.utils.logger import logger
from src.text_processing import UnifiedDocument, ChunkingEngine
from src.embedding import EmbeddingEngine, EmbeddingManager
from src.vector_store import IndexManager
from src.retrieval import RetrievalManager
from src.llm import LLMManager
from src.llm.prompt_builder import PromptBuilder

def run_system_benchmark():
    print("\n==================================================")
    print("      OFFLINE MULTIMODAL RAG PERFORMANCE BENCHMARK ")
    print("==================================================")
    
    metrics = {}
    
    # 1. Application Startup & Model Warmup
    t0 = time.time()
    idx_manager = IndexManager()
    emb_manager = EmbeddingManager()
    ret_manager = RetrievalManager(embedding_manager=emb_manager, index_manager=idx_manager)
    llm_manager = LLMManager()
    startup_latency = (time.time() - t0) * 1000.0
    metrics["application_startup_ms"] = startup_latency
    print(f"1. Application Startup / Manager Cache Setup: {startup_latency:.2f} ms")

    # 2. Embedding Model Load & Preload Time
    t0 = time.time()
    emb_engine = EmbeddingEngine()
    emb_load_latency = (time.time() - t0) * 1000.0
    metrics["embedding_model_load_ms"] = emb_load_latency
    print(f"2. Embedding Model Initial Load Latency:      {emb_load_latency:.2f} ms")

    # 3. Document Chunking & Ingestion
    t0 = time.time()
    sample_text = (
        "The Offline Multimodal RAG System enables high-performance vector retrieval "
        "and grounded question answering across PDF documents, DOCX files, image OCR extractions, "
        "and Whisper audio transcriptions. It processes query embeddings using local sentence transformer "
        "models without sending data over external internet connections. "
        "The FAISS index facilitates fast exact nearest neighbor vector search."
    )
    doc = UnifiedDocument(
        document_id="bench_doc_01",
        source_file="system_architecture.pdf",
        source_type="pdf",
        text=sample_text,
        metadata={"sentences": [{"text": s.strip(), "page_number": 1} for s in sample_text.split(".") if s.strip()]},
        languages=[{"language": "en", "probability": 1.0}],
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        processing_time=0.01
    )
    chunks = ChunkingEngine.chunk_document(doc, chunk_size=500, chunk_overlap=100)
    chunking_latency = (time.time() - t0) * 1000.0
    metrics["document_ingestion_ms"] = chunking_latency
    print(f"3. Document Ingestion & Chunking Latency:    {chunking_latency:.2f} ms ({len(chunks)} chunks)")

    # 4. Embedding Generation
    t0 = time.time()
    vectors, updated_chunks = emb_manager.embed_chunks(chunks)
    idx_manager.add_vectors_and_metadata(vectors, updated_chunks)
    emb_gen_latency = (time.time() - t0) * 1000.0
    metrics["embedding_generation_ms"] = emb_gen_latency
    print(f"4. Batch Embedding Generation Latency:       {emb_gen_latency:.2f} ms")

    # 5. FAISS Vector Search & Retrieval
    query = "How does the offline system process query embeddings?"
    t0 = time.time()
    ret_res = ret_manager.search(query)
    retrieval_latency = (time.time() - t0) * 1000.0
    metrics["faiss_search_ms"] = ret_res.latency_metrics.get("faiss_search_time_ms", 0.0)
    metrics["total_retrieval_ms"] = retrieval_latency
    print(f"5. FAISS Vector Search Latency:               {metrics['faiss_search_ms']:.2f} ms")
    print(f"   Total Retrieval Pipeline Latency:           {retrieval_latency:.2f} ms (Hits: {len(ret_res.retrieved_chunks)})")

    # 6. Prompt Building
    t0 = time.time()
    prompt = PromptBuilder.build(
        query=query,
        chunks=ret_res.retrieved_chunks,
        intent=ret_res.intent
    )
    prompt_building_latency = (time.time() - t0) * 1000.0
    metrics["prompt_building_ms"] = prompt_building_latency
    print(f"6. Prompt Construction Latency:              {prompt_building_latency:.2f} ms")

    # 7. LLM Inference (Ollama)
    t0 = time.time()
    ans = llm_manager.generate_grounded_answer(ret_res)
    total_pipeline_latency = (time.time() - t0) * 1000.0 + retrieval_latency
    metrics["llm_inference_ms"] = ans.latency_metrics.get("inference_time_ms", 0.0)
    metrics["total_response_time_ms"] = total_pipeline_latency
    print(f"7. Ollama LLM Inference Latency ({llm_manager.model_name}):  {metrics['llm_inference_ms']:.2f} ms")
    print("--------------------------------------------------")
    print(f"   TOTAL END-TO-END RESPONSE TIME:            {total_pipeline_latency:.2f} ms")
    print("==================================================\n")
    
    # Save benchmark report artifact
    report_content = f"""# System Performance Benchmark Report

- **Date / Timestamp**: {time.strftime("%Y-%m-%d %H:%M:%S")}
- **Target Hardware OS**: Windows
- **Embedding Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM Model**: `{llm_manager.model_name}`

## Benchmark Results

| Metric Phase | Measured Latency |
| :--- | :--- |
| **Application Startup / Manager Warmup** | `{metrics['application_startup_ms']:.2f} ms` |
| **Embedding Model Load Time** | `{metrics['embedding_model_load_ms']:.2f} ms` |
| **Document Ingestion & Chunking** | `{metrics['document_ingestion_ms']:.2f} ms` |
| **Batch Embedding Generation** | `{metrics['embedding_generation_ms']:.2f} ms` |
| **FAISS Vector Search** | `{metrics['faiss_search_ms']:.2f} ms` |
| **Total Retrieval Pipeline** | `{metrics['total_retrieval_ms']:.2f} ms` |
| **Prompt Construction** | `{metrics['prompt_building_ms']:.2f} ms` |
| **LLM Inference ({llm_manager.model_name})** | `{metrics['llm_inference_ms']:.2f} ms` |
| **TOTAL END-TO-END RESPONSE TIME** | `{metrics['total_response_time_ms']:.2f} ms` |

"""
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "performance_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(report_content)
        
    print(f"Benchmark report generated at: reports/performance_benchmark_report.md")
    return metrics

if __name__ == "__main__":
    run_system_benchmark()
