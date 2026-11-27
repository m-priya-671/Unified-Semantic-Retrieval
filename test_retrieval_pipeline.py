import unittest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from src.retrieval.metadata import RetrievalChunk, RetrievalResult
from src.retrieval.query_parser import QueryParser
from src.retrieval.ranking import RankingProcessor
from src.text_processing.entity_extractor import EntityExtractor
from src.llm.citation_formatter import CitationFormatter
from src.llm.response_validator import ResponseValidator
from src.llm.prompt_builder import PromptBuilder

class TestRetrievalPipeline(unittest.TestCase):

    def setUp(self):
        self.chunk_rupesh_proj = RetrievalChunk(
            chunk_id="rupesh_chk_01",
            document_id="doc_rupesh",
            source_file="Rupesh_Backend_Intern_Resume.pdf",
            source_reference="Page 1",
            similarity_score=0.52,
            confidence="Medium",
            chunk_text="Rupesh Kumar built an Offline RAG project pipeline using FAISS, Python, and SentenceTransformers. Technical skills include Python, SQL, Docker.",
            document_owner="Rupesh",
            entities_detected=["Rupesh", "Python", "FAISS", "Ollama", "Skills"]
        )

        self.chunk_rupesh_hobbies = RetrievalChunk(
            chunk_id="rupesh_chk_02",
            document_id="doc_rupesh",
            source_file="Rupesh_Backend_Intern_Resume.pdf",
            source_reference="Page 1",
            similarity_score=0.45,
            confidence="Medium",
            chunk_text="Rupesh's hobbies include photography, reading technical blogs, and playing chess in his free time.",
            document_owner="Rupesh",
            entities_detected=["Rupesh", "Photography", "Chess"]
        )

        self.chunk_priya_skills = RetrievalChunk(
            chunk_id="priya_chk_01",
            document_id="doc_priya",
            source_file="Priyadharshini_DevOps_Intern_Resume.docx",
            source_reference="Block 2",
            similarity_score=0.42,
            confidence="Medium",
            chunk_text="Priyadharshini is a DevOps Intern skilled in Docker, Kubernetes, CI/CD pipelines, and AWS deployment automation.",
            document_owner="Priyadharshini",
            entities_detected=["Priyadharshini", "DevOps", "Docker", "AWS"]
        )

        self.raw_results = [
            {
                "faiss_id": 1,
                "chunk_id": self.chunk_rupesh_proj.chunk_id,
                "document_id": self.chunk_rupesh_proj.document_id,
                "source_file": self.chunk_rupesh_proj.source_file,
                "source_reference": self.chunk_rupesh_proj.source_reference,
                "similarity_score": self.chunk_rupesh_proj.similarity_score,
                "chunk_text": self.chunk_rupesh_proj.chunk_text,
                "document_owner": self.chunk_rupesh_proj.document_owner,
                "entities_detected": self.chunk_rupesh_proj.entities_detected
            },
            {
                "faiss_id": 2,
                "chunk_id": self.chunk_rupesh_hobbies.chunk_id,
                "document_id": self.chunk_rupesh_hobbies.document_id,
                "source_file": self.chunk_rupesh_hobbies.source_file,
                "source_reference": self.chunk_rupesh_hobbies.source_reference,
                "similarity_score": self.chunk_rupesh_hobbies.similarity_score,
                "chunk_text": self.chunk_rupesh_hobbies.chunk_text,
                "document_owner": self.chunk_rupesh_hobbies.document_owner,
                "entities_detected": self.chunk_rupesh_hobbies.entities_detected
            },
            {
                "faiss_id": 3,
                "chunk_id": self.chunk_priya_skills.chunk_id,
                "document_id": self.chunk_priya_skills.document_id,
                "source_file": self.chunk_priya_skills.source_file,
                "source_reference": self.chunk_priya_skills.source_reference,
                "similarity_score": self.chunk_priya_skills.similarity_score,
                "chunk_text": self.chunk_priya_skills.chunk_text,
                "document_owner": self.chunk_priya_skills.document_owner,
                "entities_detected": self.chunk_priya_skills.entities_detected
            }
        ]

    def test_entity_extractor_priority(self):
        """Verifies owner extraction priority: Header > NER > Filename."""
        header_text = "RUPESH KUMAR\nBackend Intern\nEmail: rupesh@test.com"
        owner = EntityExtractor.extract_document_owner(header_text, "random_name.pdf")
        self.assertEqual(owner, "Rupesh")

        fallback_text = "Experienced software engineer working on cloud systems."
        owner_fallback = EntityExtractor.extract_document_owner(fallback_text, "Priyadharshini_Resume.pdf")
        self.assertEqual(owner_fallback, "Priyadharshini")

    def test_query_parser(self):
        """Verifies entity, keyword, and comparison extraction."""
        parsed = QueryParser.parse("Tell me about Rupesh's project experience")
        self.assertIn("Rupesh", parsed["target_entities"])
        self.assertFalse(parsed["is_comparison"])
        self.assertIn("project", parsed["keywords"])

        parsed_comp = QueryParser.parse("Compare Rupesh and Priyadharshini skills")
        self.assertIn("Rupesh", parsed_comp["target_entities"])
        self.assertIn("Priyadharshini", parsed_comp["target_entities"])
        self.assertTrue(parsed_comp["is_comparison"])

    def test_adaptive_threshold_retrieves_below_055(self):
        """ISSUE 1 & 4: Verifies relevant chunk with 0.52 score is NOT rejected by rigid 0.55 threshold."""
        query_info = QueryParser.parse("tell me about rupesh project experience")
        ranked, duplicates, is_low, filtered_count = RankingProcessor.process(
            results=self.raw_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        self.assertGreater(len(ranked), 0)
        self.assertEqual(ranked[0].chunk_id, "rupesh_chk_01")
        self.assertGreaterEqual(ranked[0].hybrid_score, 0.50)

    def test_explicit_entity_query_prioritizes_owner(self):
        """ISSUE 2 & 7: Verifies query for Rupesh prioritizes Rupesh's chunks over Priyadharshini."""
        query_info = QueryParser.parse("tell me hobbies of rupesh")
        ranked, _, _, _ = RankingProcessor.process(
            results=self.raw_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        self.assertEqual(ranked[0].chunk_id, "rupesh_chk_02")
        self.assertEqual(ranked[0].document_owner, "Rupesh")

    def test_cross_document_contamination_filter(self):
        """ISSUE 1: Verifies cross-document contamination filter removes Priyadharshini chunks when querying Rupesh."""
        query_info = QueryParser.parse("Tell me about Rupesh's project experience")
        ranked, _, _, filtered_count = RankingProcessor.process(
            results=self.raw_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        owners = {c.document_owner for c in ranked}
        self.assertIn("Rupesh", owners)
        self.assertNotIn("Priyadharshini", owners)
        self.assertGreaterEqual(filtered_count, 1)

    def test_comparison_query_retrieves_both_documents(self):
        """ISSUE 11 & ISSUE 2: Verifies comparison query includes chunks from both Rupesh and Priyadharshini."""
        query_info = QueryParser.parse("compare rupesh and priyadharshini skills")
        ranked, _, _, _ = RankingProcessor.process(
            results=self.raw_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        owners = {c.document_owner for c in ranked}
        self.assertIn("Rupesh", owners)
        self.assertIn("Priyadharshini", owners)

    def test_missing_information_adaptive_fallback(self):
        """ISSUE 1: Fallback only triggers when NO semantically/lexically relevant chunk exists."""
        query_info = QueryParser.parse("quantum astrophysics supercollider")
        irrelevant_results = [
            {
                "faiss_id": 99,
                "chunk_id": "c99",
                "document_id": "d99",
                "source_file": "doc.pdf",
                "source_reference": "P1",
                "similarity_score": 0.05,
                "chunk_text": "Simple recipe for chocolate chip cookies.",
                "document_owner": "Baker",
                "entities_detected": ["Cookies"]
            }
        ]
        ranked, _, is_low, _ = RankingProcessor.process(
            results=irrelevant_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        self.assertEqual(len(ranked), 0)

    def test_sentence_level_source_attribution(self):
        """ISSUE 3 & 10: Verifies ONLY chunks supporting the answer sentences are cited."""
        answer = "Rupesh enjoys photography and playing chess in his spare time."
        chunks = [self.chunk_rupesh_hobbies, self.chunk_priya_skills]
        
        supporting = CitationFormatter.filter_supporting_chunks(chunks, answer)
        self.assertEqual(len(supporting), 1)
        self.assertEqual(supporting[0].chunk_id, "rupesh_chk_02")

        formatted_md, sources_list = CitationFormatter.format(chunks, answer_text=answer)
        self.assertEqual(len(sources_list), 1)
        self.assertIn("Rupesh_Backend_Intern_Resume.pdf", sources_list[0])
        self.assertNotIn("Priyadharshini", formatted_md)

    def test_response_validator_possessives_and_connectives(self):
        """ISSUE 12: ResponseValidator allows possessives and standard connectives without false hallucination flag."""
        context = "Rupesh built a backend system using Python and FAISS."
        answer = "Furthermore, Rupesh's system utilizes Python for vector search."
        is_valid, diag = ResponseValidator.validate_detailed(answer, context, "Tell me about Rupesh's system")
        self.assertTrue(is_valid)
        self.assertEqual(len(diag["unsupported_entities_found"]), 0)

    def test_prompt_budget_remaining_metric(self):
        """ISSUE 9: Remaining budget = MAX_CONTEXT_CHARACTERS - FINAL_PROMPT_CHARACTERS."""
        query = "Tell me about Rupesh"
        prompt, context, count, diag = PromptBuilder.build_with_diagnostics(
            query=query,
            chunks=[self.chunk_rupesh_proj],
            max_context_chars=4000
        )
        self.assertEqual(diag["remaining_budget"], 4000 - len(prompt))
    def test_non_owner_keywords_do_not_trigger_contamination_filter(self):
        """Verifies that queries with non-owner capitalized keywords (e.g. Docker, Python) do not filter out other documents."""
        query_info = QueryParser.parse("What is the Docker configuration?")
        # target_entities will contain ["Docker"]
        ranked, _, _, filtered_count = RankingProcessor.process(
            results=self.raw_results,
            threshold=0.55,
            duplicate_removal=True,
            query_info=query_info
        )
        owners = {c.document_owner for c in ranked}
        self.assertIn("Rupesh", owners)
        self.assertIn("Priyadharshini", owners)
        self.assertEqual(filtered_count, 0)

if __name__ == "__main__":
    unittest.main()
