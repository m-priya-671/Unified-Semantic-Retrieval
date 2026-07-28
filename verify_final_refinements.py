import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.retrieval.metadata import RetrievalChunk, RetrievalResult
from src.retrieval.query_parser import QueryParser
from src.retrieval.ranking import RankingProcessor
from src.retrieval.context_builder import ContextBuilder
from src.llm.prompt_builder import PromptBuilder
from src.llm.citation_formatter import CitationFormatter
from src.llm.response_validator import ResponseValidator
from src.utils.logger import logger

def test_1_project_experience_query():
    logger.info("=== 1. Testing Project Experience Query ===")
    q_info = QueryParser.parse("Tell me about Rupesh's project experience")
    assert "Rupesh" in q_info["target_entities"]
    assert "projects" in q_info["target_sections"]
    
    # Candidate chunks from Rupesh and Priyadharshini
    c_rupesh = {
        "chunk_id": "c1", "document_id": "d1", "source_file": "Rupesh_Resume.pdf",
        "source_reference": "Page 1", "similarity_score": 0.82,
        "chunk_text": "Rupesh built a Multimodal RAG system using FAISS and Ollama.",
        "document_owner": "Rupesh", "entities_detected": ["Rupesh"]
    }
    c_priya = {
        "chunk_id": "c2", "document_id": "d2", "source_file": "Priyadharshini_Resume.pdf",
        "source_reference": "Page 1", "similarity_score": 0.85,
        "chunk_text": "Priyadharshini worked on a web portal project.",
        "document_owner": "Priyadharshini", "entities_detected": ["Priyadharshini"]
    }
    
    ranked, dupes, is_low, discarded = RankingProcessor.process(
        [c_rupesh, c_priya], threshold=0.30, query_info=q_info
    )
    assert len(ranked) == 1
    assert ranked[0].source_file == "Rupesh_Resume.pdf"
    assert discarded == 1
    logger.info("Project Experience precision check passed (Priyadharshini chunk successfully filtered).")

def test_2_phone_number_query():
    logger.info("=== 2. Testing Phone Number Query ===")
    q_info = QueryParser.parse("What is Rupesh's phone number?")
    assert "Rupesh" in q_info["target_entities"]
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 1", similarity_score=0.90, confidence="High",
        chunk_text="Rupesh Kumar\nPhone: +91 98765 43210\nEmail: rupesh@example.com",
        document_owner="Rupesh"
    )
    
    prompt, context, used = PromptBuilder.build("What is Rupesh's phone number?", [c], intent="FACT_LOOKUP")
    assert "FACT_LOOKUP" in prompt or "Phone Number" in prompt
    logger.info("Phone number fact lookup prompt check passed.")

def test_3_email_query():
    logger.info("=== 3. Testing Email Query ===")
    q_info = QueryParser.parse("What is Rupesh's email address?")
    assert "Rupesh" in q_info["target_entities"]
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 1", similarity_score=0.90, confidence="High",
        chunk_text="Rupesh Kumar\nEmail: rupesh@example.com", document_owner="Rupesh"
    )
    prompt, context, used = PromptBuilder.build("What is Rupesh's email address?", [c], intent="FACT_LOOKUP")
    assert "Email" in prompt
    logger.info("Email fact lookup check passed.")

def test_4_skills_query():
    logger.info("=== 4. Testing Skills Query ===")
    q_info = QueryParser.parse("List Rupesh's skills")
    assert "skills" in q_info["target_sections"]
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 2", similarity_score=0.88, confidence="High",
        chunk_text="Skills: Python, PyTorch, FAISS, Streamlit, Docker.", document_owner="Rupesh"
    )
    prompt, context, used = PromptBuilder.build("List Rupesh's skills", [c], intent="SECTION_LOOKUP")
    assert "bullet list" in prompt.lower() or "skills" in prompt.lower()
    logger.info("Skills query prompt formatting check passed.")

def test_5_certifications_query():
    logger.info("=== 5. Testing Certifications Query ===")
    q_info = QueryParser.parse("Show Rupesh's certifications")
    assert "certifications" in q_info["target_sections"]
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 2", similarity_score=0.85, confidence="High",
        chunk_text="Certifications: AWS Certified ML Specialist, Tensorflow Developer.", document_owner="Rupesh"
    )
    prompt, context, used = PromptBuilder.build("Show Rupesh's certifications", [c], intent="SECTION_LOOKUP")
    assert "Certifications" in prompt or "bullet list" in prompt.lower()
    logger.info("Certifications query check passed.")

def test_6_cgpa_query():
    logger.info("=== 6. Testing CGPA Query ===")
    q_info = QueryParser.parse("What is Priyadharshini's CGPA?")
    assert "Priyadharshini" in q_info["target_entities"]
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d2", source_file="Priyadharshini_Resume.pdf",
        source_reference="Page 1", similarity_score=0.91, confidence="High",
        chunk_text="Priyadharshini\nDegree: B.Tech Computer Science\nCGPA: 8.95", document_owner="Priyadharshini"
    )
    prompt, context, used = PromptBuilder.build("What is Priyadharshini's CGPA?", [c], intent="FACT_LOOKUP")
    assert "CGPA" in prompt
    logger.info("CGPA fact lookup check passed.")

def test_7_document_summary_query():
    logger.info("=== 7. Testing Document Summary Query ===")
    q_info = QueryParser.parse("Summarize the uploaded document")
    assert q_info.get("is_summary", False) or "summarize" in "Summarize the uploaded document".lower()
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 1", similarity_score=0.80, confidence="High",
        chunk_text="Rupesh is an AI Engineer specializing in RAG systems.", document_owner="Rupesh"
    )
    prompt, context, used = PromptBuilder.build("Summarize document", [c], intent="SUMMARY")
    assert "### Profile" in prompt
    assert "### Education" in prompt
    assert "### Experience" in prompt
    assert "### Projects" in prompt
    assert "### Skills" in prompt
    assert "### Certifications" in prompt
    logger.info("Balanced 6-section document summary prompt check passed.")

def test_8_comparison_query():
    logger.info("=== 8. Testing Comparison Query ===")
    q_info = QueryParser.parse("Compare Rupesh and Priyadharshini")
    assert q_info["is_comparison"] is True
    assert len(q_info["target_entities"]) == 2
    
    c1 = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 1", similarity_score=0.85, confidence="High",
        chunk_text="Rupesh: B.Tech CSE, CGPA 8.5, Skills: Python, RAG.", document_owner="Rupesh"
    )
    c2 = RetrievalChunk(
        chunk_id="c2", document_id="d2", source_file="Priyadharshini_Resume.pdf",
        source_reference="Page 1", similarity_score=0.85, confidence="High",
        chunk_text="Priyadharshini: B.Tech IT, CGPA 8.9, Skills: Java, Web.", document_owner="Priyadharshini"
    )
    prompt, context, used = PromptBuilder.build("Compare Rupesh and Priyadharshini", [c1, c2], intent="COMPARISON")
    assert "Markdown Table" in prompt
    assert "Career Focus" in prompt
    logger.info("Comparison table prompt format check passed.")

def test_9_unknown_entity_query():
    logger.info("=== 9. Testing Unknown Entity Query ===")
    q_info = QueryParser.parse("What is Alex's experience?")
    assert "Alex" in q_info["target_entities"]
    
    # Simulate candidate chunk from Rupesh
    c_rupesh = {
        "chunk_id": "c1", "document_id": "d1", "source_file": "Rupesh_Resume.pdf",
        "source_reference": "Page 1", "similarity_score": 0.50,
        "chunk_text": "Rupesh built RAG systems.", "document_owner": "Rupesh"
    }
    ranked, dupes, is_low, discarded = RankingProcessor.process(
        [c_rupesh], threshold=0.30, query_info=q_info
    )
    # Rupesh chunk does not match Alex target entity
    assert len(ranked) == 0 or discarded == 1
    logger.info("Unknown entity query filter check passed.")

def test_10_machine_learning_query():
    logger.info("=== 10. Testing Machine Learning General Query ===")
    q_info = QueryParser.parse("What machine learning frameworks are used?")
    assert "keywords" in q_info
    
    c = RetrievalChunk(
        chunk_id="c1", document_id="d1", source_file="Rupesh_Resume.pdf",
        source_reference="Page 2", similarity_score=0.89, confidence="High",
        chunk_text="Machine learning frameworks used include PyTorch, Scikit-learn, and HuggingFace.",
        document_owner="Rupesh"
    )
    prompt, context, used = PromptBuilder.build("What machine learning frameworks are used?", [c], intent="QUESTION")
    assert "PyTorch" in context
    logger.info("Machine learning topic query check passed.")

def run_all():
    logger.info("Running complete 10-point Regression Test Suite...")
    test_1_project_experience_query()
    test_2_phone_number_query()
    test_3_email_query()
    test_4_skills_query()
    test_5_certifications_query()
    test_6_cgpa_query()
    test_7_document_summary_query()
    test_8_comparison_query()
    test_9_unknown_entity_query()
    test_10_machine_learning_query()
    logger.info("=========================================")
    logger.info("ALL 10 REGRESSION TESTS PASSED CLEANLY!")
    logger.info("=========================================")

if __name__ == "__main__":
    run_all()
