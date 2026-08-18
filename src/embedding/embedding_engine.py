import os
import time
import numpy as np
from typing import List
from src.config.settings import MODELS_DIR, EMBEDDING_MODEL_NAME
from src.utils.logger import logger

_MODEL_SINGLETONS = {}

class EmbeddingEngine:
    """Wrapper class around local SentenceTransformers to perform high-performance 
    offline text-to-vector embedding generation.
    """
    
    def __init__(self, model_name: str = None):
        """Initializes the local SentenceTransformer model.
        
        Args:
            model_name: HuggingFace model tag or local path (defaults to settings).
        """
        name = model_name if model_name is not None else EMBEDDING_MODEL_NAME
        self.embeddings_dir = MODELS_DIR / "embeddings"
        os.makedirs(self.embeddings_dir, exist_ok=True)
        start_time = time.time()
        
        if name in _MODEL_SINGLETONS:
            logger.info(f"Reusing cached singleton embedding model instance for '{name}'")
            self.model = _MODEL_SINGLETONS[name]
        else:
            import gc
            gc.collect()
            
            self.model = None
            last_err = None
            
            for attempt in range(1, 4):
                try:
                    import torch
                    os.environ["OMP_NUM_THREADS"] = "1"
                    os.environ["MKL_NUM_THREADS"] = "1"
                    torch.set_num_threads(1)
                    from sentence_transformers import SentenceTransformer
                    with torch.no_grad():
                        self.model = SentenceTransformer(
                            model_name_or_path=name,
                            cache_folder=str(self.embeddings_dir),
                            device="cpu",  # Force CPU execution for consistent offline behavior
                            local_files_only=True
                        )
                    logger.info(f"Embedding model loaded successfully on attempt {attempt}.")
                    break
                except Exception as e:
                    last_err = e
                    logger.warning(f"Embedding model load attempt {attempt} failed: {str(e)}. Retrying after cleanup...")
                    gc.collect()
                    time.sleep(attempt * 2.0)
            
            if self.model is None:
                logger.error(f"Failed to load embedding model after 3 attempts. Last error: {str(last_err)}")
                raise last_err
            _MODEL_SINGLETONS[name] = self.model
            
        self.model_name = name
        self.dimension = self.model.get_embedding_dimension()
        
        logger.info(f"Embedding model ready in {time.time() - start_time:.2f}s. Dimensions: {self.dimension}")

    def generate(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of text segments into unit-length L2-normalized vectors.
        
        Args:
            texts: List of string segments.
            
        Returns:
            A 2D numpy array of shape (len(texts), dimension) containing float32 vectors.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
            
        logger.debug(f"Generating vectors for batch of size {len(texts)}")
        
        # normalize_embeddings=True automatically normalizes the outputs to L2 norm = 1.0
        vectors = self.model.encode(
            inputs=texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        return vectors.astype(np.float32)
