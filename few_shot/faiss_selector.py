"""
FAISS-based Few-Shot Example Selector
Semantic similarity for selecting most relevant SQL examples
"""

import numpy as np
import faiss
from typing import List, Dict, Any, Optional

from utils.embeddings import get_embedding_model
from utils.logger import logger
from few_shot.examples import get_hep_sql_examples


class FAISSSQLExampleSelector:
    """
    Select most relevant SQL examples using FAISS semantic similarity
    Adapted from x_board_test's approach
    """
    
    def __init__(self, k: int = 3):
        """
        Initialize FAISS selector
        
        Args:
            k: Number of examples to select (default: 3)
        """
        self.k = k
        self.examples = get_hep_sql_examples()
        self.index = None
        self.example_embeddings = None
        
        # Build index
        self._build_index()
        
        logger.info(f"✅ FAISS SQL Example Selector initialized with {len(self.examples)} examples")
    
    def _build_index(self):
        """Build FAISS index from example inputs"""
        # Get example inputs
        example_inputs = [ex['input'] for ex in self.examples]
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(example_inputs)} SQL examples...")
        embed = get_embedding_model()
        self.example_embeddings = embed.embed_batch(example_inputs)
        
        # Build FAISS index (exact search - L2 distance)
        dimension = self.example_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.example_embeddings.astype('float32'))
        
        logger.info(f"✅ FAISS index built: {self.index.ntotal} examples, dimension={dimension}")
    
    def select_examples(
        self,
        query: str,
        k: Optional[int] = None
    ) -> List[Dict[str, str]]:
        """
        Select top-k most similar SQL examples
        
        Args:
            query: User query
            k: Number of examples (default: self.k)
        
        Returns:
            List of {'input': str, 'query': str} dictionaries
        """
        k = k or self.k
        
        # Generate query embedding
        embed = get_embedding_model()
        query_embedding = embed.embed(query)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        # Get selected examples
        selected = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.examples):
                example = self.examples[idx].copy()
                example['similarity_score'] = float(1 / (1 + dist))  # Convert distance to similarity
                selected.append(example)
        
        logger.info(f"Selected {len(selected)} SQL examples for query: '{query[:50]}...'")
        
        return selected
    
    def format_examples(self, examples: List[Dict[str, str]]) -> str:
        """
        Format examples for prompt
        
        Args:
            examples: List of example dictionaries
        
        Returns:
            Formatted string for prompt
        """
        formatted = []
        for i, ex in enumerate(examples, 1):
            formatted.append(f"Example {i}:")
            formatted.append(f"  Question: {ex['input']}")
            formatted.append(f"  SQL: {ex['query']}")
            formatted.append("")
        
        return "\n".join(formatted)


# Singleton instance
faiss_selector = FAISSSQLExampleSelector(k=3)


# Convenience function
def select_sql_examples(query: str, k: int = 3) -> List[Dict[str, str]]:
    """Select relevant SQL examples (convenience function)"""
    return faiss_selector.select_examples(query, k)
