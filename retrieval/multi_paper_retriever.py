"""
Multi-Paper Retrieval Module for HEP-CoPilot
=============================================

Retrieves and groups papers/figures/tables for cross-experiment comparison.
Supports CMS, ATLAS, LHCb comparisons for the same physics process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
import re

from database.db_manager import DatabaseManager
from utils.logger import logger
from utils.embeddings import get_embedding_model


@dataclass
class PaperMatch:
    """A matched paper for multi-paper retrieval."""
    paper_id: int
    inspire_id: Optional[str] = None
    arxiv_id: Optional[str] = None
    title: str = ""
    experiment: Optional[str] = None  # CMS, ATLAS, LHCb
    physics_process: Optional[str] = None
    figures: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    similarity_score: float = 0.0


class MultiPaperRetriever:
    """
    Retrieves related papers across experiments for comparison.
    
    Use cases:
    - CMS vs ATLAS limit comparison
    - Same model, different experiments
    - Parameter space coverage analysis
    """
    
    # Experiment detection patterns
    EXPERIMENT_PATTERNS = {
        "CMS": re.compile(r"\bCMS\b|CMS-\w+", re.I),
        "ATLAS": re.compile(r"\bATLAS\b|ATLAS-\w+", re.I),
        "LHCb": re.compile(r"\bLHCb\b", re.I),
        "ALICE": re.compile(r"\bALICE\b", re.I),
    }
    
    # Physics process patterns
    PROCESS_PATTERNS = {
        "stop_pair": re.compile(r"stop\s*(pair)?|squark|~t|\\tilde\{t\}", re.I),
        "gluino_pair": re.compile(r"gluino|~g|\\tilde\{g\}", re.I),
        "hscp": re.compile(r"heavy.*stable.*charged|HSCP", re.I),
        "llp_displaced": re.compile(r"long.?lived|displaced|LLP", re.I),
        "higgs_bsm": re.compile(r"BSM.*Higgs|H\s*->\s*\w+\s*\w+|exotic.*Higgs", re.I),
        "dark_photon": re.compile(r"dark\s*photon|A['′]|hidden.*photon", re.I),
        "heavy_neutral_lepton": re.compile(r"heavy.*neutral.*lepton|HNL|N_\d", re.I),
    }
    
    def __init__(self, db: Optional[DatabaseManager] = None):
        self.db = db or DatabaseManager()
        self._embed_model = None
        logger.info("✅ MultiPaperRetriever initialized")
    
    def _get_embed_model(self):
        """Lazy load embedding model."""
        if self._embed_model is None:
            self._embed_model = get_embedding_model()
        return self._embed_model
    
    def detect_experiment(self, text: str) -> Optional[str]:
        """Detect experiment from text (title, abstract, etc.)."""
        for exp, pattern in self.EXPERIMENT_PATTERNS.items():
            if pattern.search(text):
                return exp
        return None
    
    def detect_physics_process(self, text: str) -> Optional[str]:
        """Detect physics process from text."""
        for process, pattern in self.PROCESS_PATTERNS.items():
            if pattern.search(text):
                return process
        return None
    
    def retrieve_related_papers(
        self,
        query: str,
        physics_process: Optional[str] = None,
        target_experiments: Optional[List[str]] = None,
        exclude_paper_id: Optional[int] = None,
        top_k: int = 5,
    ) -> List[PaperMatch]:
        """
        Retrieve papers related to a query, optionally filtered by experiment.
        
        Args:
            query: Search query (physics process description)
            physics_process: Optional process type filter
            target_experiments: Optional list of experiments to include
            exclude_paper_id: Paper to exclude (e.g., current paper)
            top_k: Maximum number of papers to return
            
        Returns:
            List of PaperMatch objects
        """
        results = []
        
        try:
            # Vector search for related papers
            embed = self._get_embed_model()
            query_vec = embed.embed(query)
            
            with self.db.get_cursor() as cur:
                # Search papers by embedding similarity
                sql = """
                    SELECT paper_id, arxiv_id, title, abstract, 
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM papers
                    WHERE embedding IS NOT NULL
                """
                params = [query_vec]
                
                if exclude_paper_id:
                    sql += " AND paper_id != %s"
                    params.append(exclude_paper_id)
                
                sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
                params.extend([query_vec, top_k * 2])  # Get more for filtering
                
                cur.execute(sql, params)
                rows = cur.fetchall()
                
                for row in rows:
                    title = row.get("title", "")
                    abstract = row.get("abstract", "")
                    full_text = f"{title} {abstract}"
                    
                    # Detect experiment
                    exp = self.detect_experiment(full_text)
                    
                    # Filter by target experiments if specified
                    if target_experiments and exp not in target_experiments:
                        continue
                    
                    # Detect physics process
                    process = physics_process or self.detect_physics_process(full_text)
                    
                    paper_match = PaperMatch(
                        paper_id=row["paper_id"],
                        arxiv_id=row.get("arxiv_id"),
                        title=title,
                        experiment=exp,
                        physics_process=process,
                        similarity_score=row.get("similarity", 0.0),
                    )
                    
                    results.append(paper_match)
                    
                    if len(results) >= top_k:
                        break
            
            # Enrich with figures/tables
            for pm in results:
                pm.figures = self._get_paper_figures(pm.paper_id)
                pm.tables = self._get_paper_tables(pm.paper_id)
            
            logger.info(f"MultiPaperRetriever found {len(results)} papers for query")
            return results
            
        except Exception as e:
            logger.error(f"Multi-paper retrieval error: {e}")
            return []
    
    def retrieve_comparison_set(
        self,
        physics_process: str,
        model: Optional[str] = None,
        require_both_experiments: bool = True,
    ) -> Dict[str, List[PaperMatch]]:
        """
        Retrieve a comparison set: papers from CMS and ATLAS for same process.
        
        Args:
            physics_process: The physics process to compare
            model: Optional model filter (e.g., "RPV SUSY")
            require_both_experiments: If True, only return if both CMS and ATLAS found
            
        Returns:
            Dict with "CMS" and "ATLAS" keys containing paper lists
        """
        query = f"{physics_process} {model or ''} exclusion limit"
        
        # Get papers from both experiments
        cms_papers = self.retrieve_related_papers(
            query=query,
            physics_process=physics_process,
            target_experiments=["CMS"],
            top_k=3,
        )
        
        atlas_papers = self.retrieve_related_papers(
            query=query,
            physics_process=physics_process,
            target_experiments=["ATLAS"],
            top_k=3,
        )
        
        if require_both_experiments and (not cms_papers or not atlas_papers):
            logger.warning(f"Could not find papers from both experiments for {physics_process}")
            return {}
        
        return {
            "CMS": cms_papers,
            "ATLAS": atlas_papers,
        }
    
    def _get_paper_figures(self, paper_id: int, limit: int = 5) -> List[Dict[str, Any]]:
        """Get figures for a paper."""
        try:
            with self.db.get_cursor() as cur:
                cur.execute("""
                    SELECT figure_id, figure_number, caption, 
                           metadata->>'figure_type' as figure_type
                    FROM hep_figures
                    WHERE paper_id = %s
                    ORDER BY figure_number
                    LIMIT %s
                """, (paper_id, limit))
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning(f"Could not get figures for paper {paper_id}: {e}")
            return []
    
    def _get_paper_tables(self, paper_id: int, limit: int = 5) -> List[Dict[str, Any]]:
        """Get tables for a paper."""
        try:
            with self.db.get_cursor() as cur:
                cur.execute("""
                    SELECT table_id, caption, label
                    FROM hep_tables
                    WHERE paper_id = %s
                    LIMIT %s
                """, (paper_id, limit))
                return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.warning(f"Could not get tables for paper {paper_id}: {e}")
            return []


# Singleton instance
_multi_paper_retriever: Optional[MultiPaperRetriever] = None


def get_multi_paper_retriever() -> MultiPaperRetriever:
    """Get or create multi-paper retriever singleton."""
    global _multi_paper_retriever
    if _multi_paper_retriever is None:
        _multi_paper_retriever = MultiPaperRetriever()
    return _multi_paper_retriever
