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
    import faiss  # pragma: no cover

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


class VectorIndex:
    """FAISS index for fast similarity search"""
    
    def __init__(
        self,
        dimension: Optional[int] = None,
        index_type: str = 'flat'
    ):
        """
        Initialize FAISS index
        
        Args:
            dimension: Embedding dimension (auto-detected if None)
            index_type: 'flat' (exact) or 'ivf' (approximate)
        """
        self.dimension = dimension or get_embedding_model().dimension
        self.index_type = index_type

        try:
            import faiss  # type: ignore
        except Exception as e:
            raise ImportError(
                "Missing dependency 'faiss'. Install 'faiss-cpu' (or 'faiss-gpu') to enable VectorIndex."
            ) from e
        
        # Create FAISS index
        if index_type == 'flat':
            # Exact search (best for small datasets < 100K)
            self.index = faiss.IndexFlatL2(self.dimension)
        elif index_type == 'ivf':
            # Approximate search (for larger datasets)
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        self.metadata = []  # Store metadata for each vector
        
        logger.info(f"FAISS index created: type={index_type}, dim={self.dimension}")
    
    def add(
        self,
        vectors: np.ndarray,
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Add vectors to index
        
        Args:
            vectors: Embedding matrix (shape: [num_vectors, dimension])
            metadata: Optional metadata for each vector
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}")
        
        # Train IVF index if needed
        if self.index_type == 'ivf' and not self.index.is_trained:
            logger.info("Training IVF index...")
            self.index.train(vectors)
        
        # Add vectors
        self.index.add(vectors.astype('float32'))
        
        # Store metadata
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{}] * len(vectors))
        
        logger.info(f"Added {len(vectors)} vectors to index. Total: {self.index.ntotal}")
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for nearest neighbors
        
        Args:
            query_vector: Query embedding (1D array)
            k: Number of results to return
        
        Returns:
            List of {distance, metadata} dictionaries
        """
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)
        
        distances, indices = self.index.search(query_vector.astype('float32'), k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:  # Valid index
                results.append({
                    'distance': float(dist),
                    'metadata': self.metadata[idx]
                })
        
        return results
    
    def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        """
        Batch search for nearest neighbors
        
        Args:
            query_vectors: Query embeddings (2D array)
            k: Number of results per query
        
        Returns:
            List of result lists
        """
        distances, indices = self.index.search(query_vectors.astype('float32'), k)
        
        all_results = []
        for i in range(len(query_vectors)):
            results = []
            for dist, idx in zip(distances[i], indices[i]):
                if idx >= 0:
                    results.append({
                        'distance': float(dist),
                        'metadata': self.metadata[idx]
                    })
            all_results.append(results)
        
        return all_results
    
    def save(self, path: str):
        """Save index to disk"""
        faiss.write_index(self.index, path)
        logger.info(f"Index saved to {path}")
    
    def load(self, path: str):
        """Load index from disk"""
        self.index = faiss.read_index(path)
        logger.info(f"Index loaded from {path}")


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
