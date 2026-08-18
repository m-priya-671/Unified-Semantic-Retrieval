from src.text_processing.unified_document import UnifiedDocument
from src.text_processing.chunk import Chunk
from src.text_processing.chunking_engine import ChunkingEngine
from src.text_processing.validator import TextProcessingValidator

def __getattr__(name):
    if name == "DocumentConverter":
        from src.text_processing.document_converter import DocumentConverter
        return DocumentConverter
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = [
    "UnifiedDocument",
    "Chunk",
    "DocumentConverter",
    "ChunkingEngine",
    "TextProcessingValidator"
]
