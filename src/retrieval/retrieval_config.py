from dataclasses import dataclass, field
from typing import Dict, List
from src.config.settings import DEFAULT_TOP_K, DEFAULT_SIMILARITY_THRESHOLD, MAX_QUERY_LENGTH, RETRIEVAL_WEIGHTS

@dataclass
class RetrievalConfig:
    """Structure that groups semantic retrieval hyperparameters and query limits."""
    top_k: int = DEFAULT_TOP_K
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    max_query_length: int = MAX_QUERY_LENGTH
    duplicate_removal: bool = True
    retrieval_mode: str = "Automatic"
    weights: Dict[str, float] = field(default_factory=lambda: dict(RETRIEVAL_WEIGHTS))
    selected_documents: List[str] = field(default_factory=list)
    doc_scope: str = "All Documents"

