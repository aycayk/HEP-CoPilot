"""
Hybrid Retrieval System - Vector + BM25 + Fuzzy Search
Combines multiple search strategies for optimal results
"""

from typing import List, Dict, Any, Optional
import numpy as np

from database.db_manager import db
from utils.embeddings import embed_text
from utils.logger import logger


class HybridRetriever:
    """
    Hybrid search combining:
    1. Dense vector search (semantic similarity)
    2. Sparse BM25 search (keyword matching)
    3. Fuzzy trigram search (typo tolerance)
    """
    
    def __init__(self):
        logger.info("HybridRetriever initialized")
    
    def search_sections(
        self,
        query: str,
        paper_id: Optional[Any] = None,
        top_k: int = 5,
        weights: Dict[str, float] = None
    ) -> List[Dict[str, Any]]:
        """
        Search sections using hybrid approach
        
        Args:
            query: Search query
            paper_id: Optional paper to search within (accepts int, string, inspire ID, arxiv ID)
            top_k: Number of results
            weights: Search strategy weights
                - vector: 0.6 (default)
                - bm25: 0.3
                - fuzzy: 0.1
        
        Returns:
            List of sections with relevance scores
        """
        if weights is None:
            weights = {'vector': 0.6, 'bm25': 0.3, 'fuzzy': 0.1}
        
        # Resolve paper_id to integer
        if paper_id is not None:
            paper_id = db.resolve_paper_id(paper_id)
        
        logger.info(f"Hybrid search: '{query[:50]}...'")
        
        # 1. Vector search
        vector_results = self._vector_search_sections(query, paper_id, top_k * 2)
        
        # 2. BM25 search
        bm25_results = self._bm25_search_sections(query, paper_id, top_k * 2)
        
        # 3. Fuzzy search
        fuzzy_results = self._fuzzy_search_sections(query, paper_id, top_k * 2)
        
        # 4. Combine and re-rank
        combined = self._combine_results(
            vector_results,
            bm25_results,
            fuzzy_results,
            weights
        )
        
        # Return top K
        return combined[:top_k]
    
    def _vector_search_sections(
        self,
        query: str,
        paper_id: Optional[int],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Dense vector similarity search using pgvector"""
        
        # Generate query embedding
        query_embedding = embed_text(query)
        embedding_list = query_embedding.tolist() if hasattr(query_embedding, 'tolist') else list(query_embedding)
        
        # pgvector cosine similarity search
        if paper_id:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM sections
                WHERE paper_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params = (embedding_list, paper_id, embedding_list, limit)
        else:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM sections
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params = (embedding_list, embedding_list, limit)
        
        results = db.execute_query(sql, params)
        
        logger.debug(f"Vector search: {len(results)} results")
        
        return results
    
    def _bm25_search_sections(
        self,
        query: str,
        paper_id: Optional[int],
        limit: int
    ) -> List[Dict[str, Any]]:
        """BM25 full-text search using PostgreSQL tsvector"""
        
        if paper_id:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    ts_rank(search_text, plainto_tsquery('english', %s)) AS similarity
                FROM sections
                WHERE 
                    paper_id = %s
                    AND search_text @@ plainto_tsquery('english', %s)
                ORDER BY similarity DESC
                LIMIT %s
            """
            params = (query, paper_id, query, limit)
        else:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    ts_rank(search_text, plainto_tsquery('english', %s)) AS similarity
                FROM sections
                WHERE search_text @@ plainto_tsquery('english', %s)
                ORDER BY similarity DESC
                LIMIT %s
            """
            params = (query, query, limit)
        
        results = db.execute_query(sql, params)
        
        logger.debug(f"BM25 search: {len(results)} results")
        
        return results
    
    def _fuzzy_search_sections(
        self,
        query: str,
        paper_id: Optional[int],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Fuzzy trigram search for typo tolerance"""
        
        if paper_id:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    similarity(content, %s) AS similarity
                FROM sections
                WHERE 
                    paper_id = %s
                    AND content %% %s
                ORDER BY similarity DESC
                LIMIT %s
            """
            params = (query, paper_id, query, limit)
        else:
            sql = """
                SELECT 
                    section_id,
                    paper_id,
                    title,
                    content,
                    similarity(content, %s) AS similarity
                FROM sections
                WHERE content %% %s
                ORDER BY similarity DESC
                LIMIT %s
            """
            params = (query, query, limit)
        
        results = db.execute_query(sql, params)
        
        logger.debug(f"Fuzzy search: {len(results)} results")
        
        return results
    
    def _combine_results(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
        fuzzy_results: List[Dict],
        weights: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Combine results from multiple search strategies
        Uses weighted score fusion
        """
        # Collect all unique section IDs
        all_sections = {}
        
        # Add vector results
        for r in vector_results:
            section_id = r['section_id']
            if section_id not in all_sections:
                all_sections[section_id] = {
                    'section_id': section_id,
                    'paper_id': r['paper_id'],
                    'title': r['title'],
                    'content': r['content'],
                    'scores': {}
                }
            all_sections[section_id]['scores']['vector'] = float(r['similarity'])
        
        # Add BM25 results
        for r in bm25_results:
            section_id = r['section_id']
            if section_id not in all_sections:
                all_sections[section_id] = {
                    'section_id': section_id,
                    'paper_id': r['paper_id'],
                    'title': r['title'],
                    'content': r['content'],
                    'scores': {}
                }
            all_sections[section_id]['scores']['bm25'] = float(r['similarity'])
        
        # Add fuzzy results
        for r in fuzzy_results:
            section_id = r['section_id']
            if section_id not in all_sections:
                all_sections[section_id] = {
                    'section_id': section_id,
                    'paper_id': r['paper_id'],
                    'title': r['title'],
                    'content': r['content'],
                    'scores': {}
                }
            all_sections[section_id]['scores']['fuzzy'] = float(r['similarity'])
        
        # Calculate weighted scores
        for section in all_sections.values():
            scores = section['scores']
            
            # Normalize scores (0-1 range)
            vector_score = scores.get('vector', 0.0)
            bm25_score = min(scores.get('bm25', 0.0) / 1.0, 1.0)  # BM25 can be > 1
            fuzzy_score = scores.get('fuzzy', 0.0)
            
            # Weighted combination
            combined_score = (
                weights['vector'] * vector_score +
                weights['bm25'] * bm25_score +
                weights['fuzzy'] * fuzzy_score
            )
            
            section['relevance_score'] = combined_score
            section['search_strategies'] = list(scores.keys())
        
        # Sort by combined score
        ranked = sorted(
            all_sections.values(),
            key=lambda x: x['relevance_score'],
            reverse=True
        )
        
        logger.info(f"Combined {len(ranked)} unique results")
        
        return ranked
    
    def search_tables(
        self,
        query: str,
        paper_id: Optional[int] = None,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Search tables by caption"""
        
        if paper_id:
            sql = """
                SELECT 
                    table_id,
                    paper_id,
                    caption,
                    label,
                    similarity(caption, %s) AS relevance
                FROM hep_tables
                WHERE 
                    paper_id = %s
                    AND caption %% %s
                ORDER BY relevance DESC
                LIMIT %s
            """
            params = (query, paper_id, query, top_k)
        else:
            sql = """
                SELECT 
                    table_id,
                    paper_id,
                    caption,
                    label,
                    similarity(caption, %s) AS relevance
                FROM hep_tables
                WHERE caption %% %s
                ORDER BY relevance DESC
                LIMIT %s
            """
            params = (query, query, top_k)
        
        results = db.execute_query(sql, params)
        
        logger.info(f"Table search: {len(results)} results")
        
        return results
    
    def search_equations(
        self,
        query: str,
        paper_id: Optional[int] = None,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Search equations by context (vector similarity)"""
        
        query_embedding = embed_text(query)
        embedding_list = db.vector_to_list(query_embedding)
        
        if paper_id:
            sql = """
                SELECT 
                    equation_id,
                    paper_id,
                    latex,
                    label,
                    context,
                    1 - (embedding <=> %s::vector) AS relevance
                FROM equations
                WHERE paper_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params = (embedding_list, paper_id, embedding_list, top_k)
        else:
            sql = """
                SELECT 
                    equation_id,
                    paper_id,
                    latex,
                    label,
                    context,
                    1 - (embedding <=> %s::vector) AS relevance
                FROM equations
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params = (embedding_list, embedding_list, top_k)
        
        results = db.execute_query(sql, params)
        
        logger.info(f"Equation search: {len(results)} results")
        
        return results


# Singleton instance
hybrid_retriever = HybridRetriever()


# Convenience functions
def search_sections(query: str, paper_id: int = None, top_k: int = 5) -> List[Dict]:
    """Search sections with hybrid approach"""
    return hybrid_retriever.search_sections(query, paper_id, top_k)


def search_tables(query: str, paper_id: int = None, top_k: int = 3) -> List[Dict]:
    """Search tables by caption"""
    return hybrid_retriever.search_tables(query, paper_id, top_k)


def search_equations(query: str, paper_id: int = None, top_k: int = 3) -> List[Dict]:
    """Search equations by context"""
    return hybrid_retriever.search_equations(query, paper_id, top_k)
