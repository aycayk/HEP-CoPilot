"""
Embedding and vector similarity utilities
Uses SentenceTransformer with allenai-specter (optimized for scientific papers)
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Optional heavy deps (imported lazily at runtime)
    from sentence_transformers import SentenceTransformer  # pragma: no cover

from config import config
from utils.logger import logger


class EmbeddingModel:
    """Singleton embedding model"""
    
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._initialize_model()
        return cls._instance
    
    @classmethod
    def _initialize_model(cls):
        """Initialize SentenceTransformer model"""
        model_name = config.embedding_model_name
        
        try:
            logger.info(f"Loading embedding model: {model_name}")
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except Exception as e:
                raise ImportError(
                    "Missing dependency 'sentence-transformers'. Install it to enable embeddings."
                ) from e

            cls._model = SentenceTransformer(model_name)
            logger.info(f"Model loaded successfully. Dimension: {cls._model.get_sentence_embedding_dimension()}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
        
        Returns:
            Embedding vector (numpy array)
        """
        return self._model.encode(text, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts
            batch_size: Batch size for encoding
        
        Returns:
            Embedding matrix (shape: [num_texts, embedding_dim])
        """
        return self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100
        )
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension"""
        return self._model.get_sentence_embedding_dimension()


# Singleton instance (optional)
embedding_model = None


def get_embedding_model() -> EmbeddingModel:
    """Return a lazily-initialized singleton EmbeddingModel."""
    global embedding_model
    if embedding_model is None:
        embedding_model = EmbeddingModel()
    return embedding_model


# Avoid import-time heavy initialization by default.
# Opt-in eager load for interactive use if desired.
if os.getenv("HEP_COPILOT_EAGER_EMBEDDINGS", "0") == "1" and not os.getenv("HEP_COPILOT_DISABLE_SINGLETONS"):
    try:
        embedding_model = EmbeddingModel()
    except Exception as e:
        logger.warning(f"EmbeddingModel eager init skipped: {e}")
        embedding_model = None


def compute_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors
    
    Args:
        vec1, vec2: Embedding vectors
    
    Returns:
        Cosine similarity (-1 to 1)
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))


def embed_text(text: str) -> np.ndarray:
    """Generate embedding for text (convenience function)"""
    return get_embedding_model().embed(text)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Generate embeddings for multiple texts (convenience function)"""
    return get_embedding_model().embed_batch(texts)
