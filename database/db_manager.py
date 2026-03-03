"""
PostgreSQL Database Manager with pgvector support
Connection pooling, transaction management, vector operations
"""

import os
import psycopg2
from psycopg2 import pool, sql
from psycopg2.extras import RealDictCursor, execute_values
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from contextlib import contextmanager

from config import config
from utils.logger import logger


_DISABLE_SINGLETONS = os.getenv("HEP_COPILOT_DISABLE_SINGLETONS", "0") == "1"


class _DisabledDatabaseProxy:
    def __getattr__(self, name):
        raise RuntimeError(
            "Database singleton is disabled (HEP_COPILOT_DISABLE_SINGLETONS=1). "
            "Use DatabaseManager() explicitly in integration code."
        )



# Global connection pool
_DB_POOL_INSTANCE = None

class DatabaseManager:
    """
    PostgreSQL connection manager with pgvector support
    Handles connection pooling, transactions, and vector operations
    """
    
    def __init__(self):
        """Initialize connection pool (Singleton)"""
        global _DB_POOL_INSTANCE
        
        # Return existing pool if available
        if _DB_POOL_INSTANCE is not None:
             self.pool = _DB_POOL_INSTANCE
             return

        try:
            # Get database config
            db_config = config.get('database', default={})
            
            # Create new pool
            pool_instance = psycopg2.pool.ThreadedConnectionPool(
                minconn=1,
                maxconn=db_config.get('pool_size', 10),
                host=db_config.get('host', 'localhost'),
                port=db_config.get('port', 5432),
                database=db_config.get('database', 'hep_copilot'),
                user=db_config.get('user', 'postgres'),
                password=db_config.get('password', '')
            )
            
            _DB_POOL_INSTANCE = pool_instance
            self.pool = pool_instance
            logger.info(f"✅ Database pool created: {db_config.get('database')}@{db_config.get('host')}")
            
        except Exception as e:
            logger.error(f"❌ Failed to create database pool: {e}")
            raise
    
    @contextmanager
    def get_connection(self):
        """
        Get connection from pool with automatic return
        
        Usage:
            with db.get_connection() as conn:
                cur = conn.cursor()
                ...
        """
        conn = self.pool.getconn()
        try:
            yield conn
        finally:
            self.pool.putconn(conn)
    
    @contextmanager
    def get_cursor(self, dict_cursor=True):
        """
        Get cursor with automatic commit/rollback
        
        Args:
            dict_cursor: Return results as dict (default: True)
        
        Usage:
            with db.get_cursor() as cur:
                cur.execute("SELECT * FROM papers")
                results = cur.fetchall()
        """
        with self.get_connection() as conn:
            cursor_factory = RealDictCursor if dict_cursor else None
            cur = conn.cursor(cursor_factory=cursor_factory)
            try:
                yield cur
                conn.commit()
            except Exception as e:
                conn.rollback()
                logger.error(f"Database error: {e}")
                raise
            finally:
                cur.close()
    
    # ═══════════════════════════════════════════════════════════════════
    # PAPER OPERATIONS
    # ═══════════════════════════════════════════════════════════════════
    
    def resolve_paper_id(self, paper_id_or_inspire: Any) -> Optional[int]:
        """
        Resolve paper_id from various input formats.
        
        Supports:
        - int: Direct paper_id
        - str starting with 'ins': INSPIRE ID (e.g., 'ins2894135')
        - str numeric: Converted to int
        - str arxiv format: Look up by arxiv_id
        
        Args:
            paper_id_or_inspire: Paper identifier in various formats
            
        Returns:
            Integer paper_id or None if not found
        """
        if paper_id_or_inspire is None:
            return None
        
        # Already an int
        if isinstance(paper_id_or_inspire, int):
            return paper_id_or_inspire
        
        # Convert to string for pattern matching
        pid_str = str(paper_id_or_inspire).strip()
        
        # Numeric string → int
        if pid_str.isdigit():
            return int(pid_str)
        
        # INSPIRE ID format: ins1234567 or INS1234567
        if pid_str.lower().startswith('ins'):
            inspire_id = pid_str[3:]  # Remove 'ins' prefix
            return self._lookup_paper_by_inspire(inspire_id)
        
        # arXiv ID format: 2301.12345 or hep-ph/0001234
        if '.' in pid_str or '/' in pid_str:
            return self._lookup_paper_by_arxiv(pid_str)
        
        logger.warning(f"Could not resolve paper_id: {paper_id_or_inspire}")
        return None
    
    def _lookup_paper_by_inspire(self, inspire_id: str) -> Optional[int]:
        """Look up paper_id by INSPIRE ID (stored in hepdata_record_id or metadata)."""
        try:
            with self.get_cursor() as cur:
                # Try hepdata_record_id first
                cur.execute(
                    "SELECT paper_id FROM papers WHERE hepdata_record_id = %s LIMIT 1",
                    (inspire_id,)
                )
                row = cur.fetchone()
                if row:
                    return row['paper_id']
                
                # Try with 'ins' prefix in hepdata_record_id
                cur.execute(
                    "SELECT paper_id FROM papers WHERE hepdata_record_id = %s LIMIT 1",
                    (f"ins{inspire_id}",)
                )
                row = cur.fetchone()
                if row:
                    return row['paper_id']
                    
                return None
        except Exception as e:
            logger.warning(f"INSPIRE lookup failed for {inspire_id}: {e}")
            return None
    
    def _lookup_paper_by_arxiv(self, arxiv_id: str) -> Optional[int]:
        """Look up paper_id by arXiv ID."""
        try:
            with self.get_cursor() as cur:
                cur.execute(
                    "SELECT paper_id FROM papers WHERE arxiv_id = %s LIMIT 1",
                    (arxiv_id,)
                )
                row = cur.fetchone()
                return row['paper_id'] if row else None
        except Exception as e:
            logger.warning(f"arXiv lookup failed for {arxiv_id}: {e}")
            return None
    
    def insert_paper(self, paper_data: Dict[str, Any]) -> int:
        """
        Insert paper into database
        
        Args:
            paper_data: {
                'arxiv_id': str,
                'title': str,
                'abstract': str,
                'authors': str,
                'pdf_url': str (optional),
                'embedding': np.ndarray (optional)
            }
        
        Returns:
            paper_id
        """
        with self.get_cursor() as cur:
            sql_query_new = """
                INSERT INTO papers (arxiv_id, title, abstract, authors, pdf_url, hepdata_record_id, hepdata_version, embedding)
                VALUES (%(arxiv_id)s, %(title)s, %(abstract)s, %(authors)s, %(pdf_url)s, %(hepdata_record_id)s, %(hepdata_version)s, %(embedding)s)
                RETURNING paper_id
            """

            sql_query_old = """
                INSERT INTO papers (arxiv_id, title, abstract, authors, pdf_url, embedding)
                VALUES (%(arxiv_id)s, %(title)s, %(abstract)s, %(authors)s, %(pdf_url)s, %(embedding)s)
                RETURNING paper_id
            """
            
            # Convert embedding to list if numpy array
            if 'embedding' in paper_data and isinstance(paper_data['embedding'], np.ndarray):
                paper_data['embedding'] = paper_data['embedding'].tolist()

            # Defaults for new columns
            paper_data.setdefault('hepdata_record_id', None)
            paper_data.setdefault('hepdata_version', 1)

            # Backward compatible insert (in case DB wasn't migrated yet)
            # NOTE: Do NOT fall back on UniqueViolation; caller may want to reuse.
            try:
                cur.execute(sql_query_new, paper_data)
            except psycopg2.Error as e:
                # 23505 = unique_violation
                if getattr(e, "pgcode", None) == "23505":
                    raise
                cur.execute(sql_query_old, paper_data)
            result = cur.fetchone()
            paper_id = result['paper_id']
            logger.info(f"✅ Inserted paper: {paper_data['title'][:50]}... (ID: {paper_id})")
            return paper_id

    def get_paper_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a paper row by arxiv_id."""
        with self.get_cursor() as cur:
            cur.execute("SELECT * FROM papers WHERE arxiv_id = %s", (arxiv_id,))
            return cur.fetchone()

    def count_sections(self, paper_id: Any) -> int:
        resolved_id = self.resolve_paper_id(paper_id)
        if resolved_id is None:
            return 0
        with self.get_cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM sections WHERE paper_id = %s", (resolved_id,))
            row = cur.fetchone()
            return int(row['c']) if row and 'c' in row else 0

    def count_tables(self, paper_id: Any) -> int:
        resolved_id = self.resolve_paper_id(paper_id)
        if resolved_id is None:
            return 0
        with self.get_cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM hep_tables WHERE paper_id = %s", (resolved_id,))
            row = cur.fetchone()
            return int(row['c']) if row and 'c' in row else 0

    def update_paper_hepdata_mapping(self, paper_id: int, record_id: str, version: int = 1) -> bool:
        """Attach a HEPData record mapping to a paper."""
        with self.get_cursor() as cur:
            try:
                cur.execute(
                    "UPDATE papers SET hepdata_record_id=%s, hepdata_version=%s WHERE paper_id=%s",
                    (record_id, version, paper_id),
                )
                return True
            except psycopg2.Error as e:
                logger.error(f"Failed to update hepdata mapping (paper_id={paper_id}): {e}")
                return False

    def get_paper_hepdata_mapping(self, paper_id: Any) -> Optional[Dict[str, Any]]:
        """Get hepdata mapping for a paper if present."""
        resolved_id = self.resolve_paper_id(paper_id)
        if resolved_id is None:
            logger.warning(f"Could not resolve paper_id: {paper_id}")
            return None
        with self.get_cursor() as cur:
            try:
                cur.execute(
                    "SELECT hepdata_record_id, hepdata_version FROM papers WHERE paper_id=%s",
                    (resolved_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    'hepdata_record_id': row.get('hepdata_record_id'),
                    'hepdata_version': row.get('hepdata_version') or 1,
                }
            except psycopg2.Error as e:
                logger.error(f"Failed to read hepdata mapping (paper_id={paper_id}): {e}")
                return None

    def count_hepdata_figures(self, paper_id: Any) -> int:
        """Count figures ingested from HEPData for a paper (metadata->source == 'hepdata')."""
        resolved_id = self.resolve_paper_id(paper_id)
        if resolved_id is None:
            return 0
        with self.get_cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS c
                FROM hep_figures
                WHERE paper_id = %s
                  AND (metadata->>'source') = 'hepdata'
                """,
                (resolved_id,),
            )
            row = cur.fetchone()
            return int(row['c']) if row and 'c' in row else 0
    
    def get_paper(self, paper_id: Any) -> Optional[Dict[str, Any]]:
        """Get paper by ID (accepts int, string, inspire ID, or arxiv ID)"""
        resolved_id = self.resolve_paper_id(paper_id)
        if resolved_id is None:
            return None
        with self.get_cursor() as cur:
            cur.execute("SELECT * FROM papers WHERE paper_id = %s", (resolved_id,))
            return cur.fetchone()
    
    # ═══════════════════════════════════════════════════════════════════
    # SECTION OPERATIONS
    # ═══════════════════════════════════════════════════════════════════
    
    def insert_section(self, section_data: Dict[str, Any]) -> int:
        """
        Insert section into database
        
        Args:
            section_data: {
                'paper_id': int,
                'title': str,
                'content': str,
                'section_number': str,
                'level': int,
                'embedding': np.ndarray (optional)
            }
        
        Returns:
            section_id
        """
        with self.get_cursor() as cur:
            sql_query = """
                INSERT INTO sections (paper_id, title, content, section_number, level, embedding)
                VALUES (%(paper_id)s, %(title)s, %(content)s, %(section_number)s, %(level)s, %(embedding)s)
                RETURNING section_id
            """
            
            if 'embedding' in section_data and isinstance(section_data['embedding'], np.ndarray):
                section_data['embedding'] = section_data['embedding'].tolist()
            
            cur.execute(sql_query, section_data)
            result = cur.fetchone()
            return result['section_id']
    
    def bulk_insert_sections(self, sections: List[Dict[str, Any]]):
        """Bulk insert sections for performance"""
        with self.get_cursor() as cur:
            sql_query = """
                INSERT INTO sections (paper_id, title, content, section_number, level, embedding)
                VALUES %s
            """
            
            values = [
                (
                    s['paper_id'],
                    s['title'],
                    s['content'],
                    s.get('section_number', ''),
                    s.get('level', 1),
                    s['embedding'].tolist() if 'embedding' in s and isinstance(s['embedding'], np.ndarray) else None
                )
                for s in sections
            ]
            
            execute_values(cur, sql_query, values)
            logger.info(f"✅ Bulk inserted {len(sections)} sections")

    def bulk_insert_equations(self, equations: List[Dict[str, Any]]) -> None:
        """
        Bulk insert equations.

        Expected dict keys:
        - paper_id (int) [required]
        - latex (str)    [required]
        - label (str)    [optional]
        - context (str)  [optional]
        - section_id (int) [optional]
        - embedding (list/np.ndarray) [optional]
        """
        if not equations:
            return

        conn = self.pool.getconn()
        try:
            with conn.cursor() as cur:
                rows = []
                for e in equations:
                    rows.append(
                        (
                            e.get("paper_id"),
                            e.get("section_id"),              # can be None
                            e.get("latex") or "",
                            e.get("label"),
                            e.get("context") or "",
                            e.get("natural_form"),            # optional
                            e.get("explanation"),             # optional
                            e.get("embedding"),               # optional
                        )
                    )

                query = """
                    INSERT INTO equations
                    (paper_id, section_id, latex, label, context, natural_form, explanation, embedding)
                    VALUES %s
                """
                execute_values(cur, query, rows, page_size=500)

            conn.commit()
            logger.info(f"✅ Bulk inserted {len(rows)} equations")
        except Exception as e:
            conn.rollback()
            logger.error(f"❌ Failed bulk insert equations: {e}")
            raise
        finally:
            self.pool.putconn(conn)

    
    # ═══════════════════════════════════════════════════════════════════
    # VECTOR SEARCH OPERATIONS
    # ═══════════════════════════════════════════════════════════════════
    
    def vector_search_sections(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        paper_id: Optional[Any] = None,
        similarity_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search sections using cosine similarity (pgvector)
        
        Args:
            query_embedding: Query vector
            top_k: Number of results
            paper_id: Filter by paper (optional) - accepts int, string, inspire ID, arxiv ID
            similarity_threshold: Minimum similarity score
        
        Returns:
            List of sections with similarity scores
        """
        # Resolve paper_id to integer
        if paper_id is not None:
            paper_id = self.resolve_paper_id(paper_id)
        
        query_list = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
        
        with self.get_cursor() as cur:
            if paper_id:
                sql_query = """
                    SELECT 
                        section_id,
                        paper_id,
                        title,
                        content,
                        section_number,
                        level,
                        1 - (embedding <=> %s::vector) AS similarity
                    FROM sections
                    WHERE paper_id = %s
                        AND embedding IS NOT NULL
                        AND 1 - (embedding <=> %s::vector) >= %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(sql_query, (query_list, paper_id, query_list, similarity_threshold, query_list, top_k))
            else:
                sql_query = """
                    SELECT 
                        section_id,
                        paper_id,
                        title,
                        content,
                        section_number,
                        level,
                        1 - (embedding <=> %s::vector) AS similarity
                    FROM sections
                    WHERE embedding IS NOT NULL
                        AND 1 - (embedding <=> %s::vector) >= %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(sql_query, (query_list, query_list, similarity_threshold, query_list, top_k))
            
            results = cur.fetchall()
            logger.info(f"Vector search: {len(results)} sections found (top_k={top_k})")
            return results
    
    # ═══════════════════════════════════════════════════════════════════
    # BM25 FULL-TEXT SEARCH
    # ═══════════════════════════════════════════════════════════════════
    
    def bm25_search_sections(
        self,
        query: str,
        top_k: int = 10,
        paper_id: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Full-text search using PostgreSQL tsvector
        
        Args:
            query: Search query
            top_k: Number of results
            paper_id: Filter by paper (optional) - accepts int, string, inspire ID, arxiv ID
        
        Returns:
            List of sections with BM25 scores
        """
        # Resolve paper_id to integer
        if paper_id is not None:
            paper_id = self.resolve_paper_id(paper_id)
        
        with self.get_cursor() as cur:
            if paper_id:
                sql_query = """
                    SELECT 
                        section_id,
                        paper_id,
                        title,
                        content,
                        section_number,
                        ts_rank_cd(search_text, plainto_tsquery('english', %s)) AS bm25_score
                    FROM sections
                    WHERE paper_id = %s
                        AND search_text @@ plainto_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                """
                cur.execute(sql_query, (query, paper_id, query, top_k))
            else:
                sql_query = """
                    SELECT 
                        section_id,
                        paper_id,
                        title,
                        content,
                        section_number,
                        ts_rank_cd(search_text, plainto_tsquery('english', %s)) AS bm25_score
                    FROM sections
                    WHERE search_text @@ plainto_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                """
                cur.execute(sql_query, (query, query, top_k))
            
            results = cur.fetchall()
            logger.info(f"BM25 search: {len(results)} sections found")
            return results
    
    # ═══════════════════════════════════════════════════════════════════
    # TABLE OPERATIONS
    # ═══════════════════════════════════════════════════════════════════
    
    def insert_table(self, table_data: Dict[str, Any]) -> int:
        """Insert HEP table"""
        with self.get_cursor() as cur:
            sql_query_new = """
                INSERT INTO hep_tables (paper_id, table_number, caption, label, context, header, embedding)
                VALUES (%(paper_id)s, %(table_number)s, %(caption)s, %(label)s, %(context)s, %(header)s, %(embedding)s)
                RETURNING table_id
            """

            sql_query_old = """
                INSERT INTO hep_tables (paper_id, table_number, caption, label, context)
                VALUES (%(paper_id)s, %(table_number)s, %(caption)s, %(label)s, %(context)s)
                RETURNING table_id
            """

            # Normalize optional fields
            table_data = dict(table_data)
            table_data.setdefault('header', None)
            table_data.setdefault('embedding', None)

            # Convert types
            if isinstance(table_data.get('header'), list):
                table_data['header'] = psycopg2.extras.Json(table_data['header'])
            if 'embedding' in table_data and isinstance(table_data['embedding'], np.ndarray):
                table_data['embedding'] = table_data['embedding'].tolist()

            # Backward compatible insert
            try:
                cur.execute(sql_query_new, table_data)
            except psycopg2.Error:
                cur.execute(sql_query_old, table_data)
            return cur.fetchone()['table_id']
    
    def insert_table_rows(self, table_id: int, rows: List[Dict[str, Any]]):
        """Insert table rows with enriched terms"""
        with self.get_cursor() as cur:
            sql_query = """
                INSERT INTO table_rows (table_id, row_number, row_data)
                VALUES %s
            """
            values = [(table_id, i, psycopg2.extras.Json(row)) for i, row in enumerate(rows)]
            execute_values(cur, sql_query, values)

    def get_tables(self, paper_id: Optional[int] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch tables from hep_tables."""
        limit = int(limit)
        with self.get_cursor() as cur:
            if paper_id is not None:
                cur.execute(
                    """
                    SELECT table_id, paper_id, table_number, caption, label, context, header
                    FROM hep_tables
                    WHERE paper_id = %s
                    ORDER BY table_id DESC
                    LIMIT %s
                    """,
                    (paper_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT table_id, paper_id, table_number, caption, label, context, header
                    FROM hep_tables
                    ORDER BY table_id DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            return cur.fetchall()

    def get_table_rows(self, table_id: int, limit: int = 200) -> List[Dict[str, Any]]:
        """Fetch table_rows.row_data for a given table."""
        limit = int(limit)
        with self.get_cursor() as cur:
            cur.execute(
                """
                SELECT row_number, row_data
                FROM table_rows
                WHERE table_id = %s
                ORDER BY row_number ASC
                LIMIT %s
                """,
                (table_id, limit),
            )
            rows = cur.fetchall() or []
            return [r.get('row_data') or {} for r in rows]

    def search_tables(self, query: str, paper_id: Optional[int] = None, limit: int = 5) -> List[Dict[str, Any]]:
        """Naive keyword search over tables (caption/label/context)."""
        q = (query or '').strip()
        if not q:
            return self.get_tables(paper_id=paper_id, limit=limit)

        like = f"%{q}%"
        limit = int(limit)
        with self.get_cursor() as cur:
            if paper_id is not None:
                cur.execute(
                    """
                    SELECT table_id, paper_id, table_number, caption, label, context, header
                    FROM hep_tables
                    WHERE paper_id = %s
                      AND (
                        caption ILIKE %s OR
                        label ILIKE %s OR
                        context ILIKE %s
                      )
                    ORDER BY table_id DESC
                    LIMIT %s
                    """,
                    (paper_id, like, like, like, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT table_id, paper_id, table_number, caption, label, context, header
                    FROM hep_tables
                    WHERE caption ILIKE %s OR label ILIKE %s OR context ILIKE %s
                    ORDER BY table_id DESC
                    LIMIT %s
                    """,
                    (like, like, like, limit),
                )
            return cur.fetchall()
    
    # ═══════════════════════════════════════════════════════════════════
    # FIGURE OPERATIONS
    # ═══════════════════════════════════════════════════════════════════
    
    def insert_figure(self, figure_data: Dict[str, Any]) -> int:
        """Insert HEP figure"""
        with self.get_cursor() as cur:
            sql_query_new = """
                INSERT INTO hep_figures (
                    paper_id, figure_number, caption, label,
                    graphics_path, observable, y_variables, qualifiers, metadata,
                    section_summary,
                    embedding
                )
                VALUES (
                    %(paper_id)s, %(figure_number)s, %(caption)s, %(label)s,
                    %(graphics_path)s, %(observable)s, %(y_variables)s, %(qualifiers)s, %(metadata)s,
                    %(section_summary)s,
                    %(embedding)s
                )
                RETURNING figure_id
            """

            sql_query_old = """
                INSERT INTO hep_figures (
                    paper_id, figure_number, caption, label,
                    graphics_path, observable, y_variables, qualifiers, metadata,
                    embedding
                )
                VALUES (
                    %(paper_id)s, %(figure_number)s, %(caption)s, %(label)s,
                    %(graphics_path)s, %(observable)s, %(y_variables)s, %(qualifiers)s, %(metadata)s,
                    %(embedding)s
                )
                RETURNING figure_id
            """

            figure_data = dict(figure_data)
            figure_data.setdefault('section_summary', None)
            figure_data.setdefault('embedding', None)
            figure_data.setdefault('observable', '')
            figure_data.setdefault('y_variables', [])
            figure_data.setdefault('qualifiers', {})
            figure_data.setdefault('metadata', {})
            
            # Convert to JSON/list
            if 'y_variables' in figure_data and isinstance(figure_data['y_variables'], list):
                figure_data['y_variables'] = psycopg2.extras.Json(figure_data['y_variables'])
            if 'qualifiers' in figure_data and isinstance(figure_data['qualifiers'], dict):
                figure_data['qualifiers'] = psycopg2.extras.Json(figure_data['qualifiers'])
            if 'metadata' in figure_data and isinstance(figure_data['metadata'], dict):
                figure_data['metadata'] = psycopg2.extras.Json(figure_data['metadata'])
            if 'embedding' in figure_data and isinstance(figure_data['embedding'], np.ndarray):
                figure_data['embedding'] = figure_data['embedding'].tolist()

            try:
                cur.execute(sql_query_new, figure_data)
            except psycopg2.Error:
                cur.execute(sql_query_old, figure_data)
            return cur.fetchone()['figure_id']

    def count_figures(self, paper_id: int, source: Optional[str] = None) -> int:
        """Count figures for a paper; optionally filter by metadata->>'source'."""
        with self.get_cursor() as cur:
            if source:
                cur.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM hep_figures
                    WHERE paper_id = %s AND (metadata->>'source') = %s
                    """,
                    (paper_id, source),
                )
            else:
                cur.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM hep_figures
                    WHERE paper_id = %s
                    """,
                    (paper_id,),
                )
            row = cur.fetchone()
            return int(row['c']) if row and 'c' in row else 0

    def bulk_insert_bins(self, figure_id: int, bins: List[Dict[str, Any]]):
        """Bulk insert hep_bins rows for a figure."""
        if not bins:
            return
        with self.get_cursor() as cur:
            sql_query = """
                INSERT INTO hep_bins (figure_id, x_low, x_high, x_mid, y_value, y_error, bin_data)
                VALUES %s
            """
            values = []
            for b in bins:
                values.append(
                    (
                        figure_id,
                        b.get('x_low'),
                        b.get('x_high'),
                        b.get('x_mid'),
                        b.get('y_value'),
                        b.get('y_error'),
                        psycopg2.extras.Json(b.get('bin_data', {})),
                    )
                )
            execute_values(cur, sql_query, values)
    
    # ═══════════════════════════════════════════════════════════════════
    # UTILITY METHODS
    # ═══════════════════════════════════════════════════════════════════
    
    def execute_query(self, query: str, params: Optional[Tuple] = None) -> List[Dict[str, Any]]:
        """Execute custom SQL query"""
        with self.get_cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()
    
    def get_stats(self) -> Dict[str, int]:
        """Get database statistics"""
        with self.get_cursor() as cur:
            stats = {}
            tables = ['papers', 'sections', 'hep_tables', 'hep_figures', 'equations']
            
            for table in tables:
                cur.execute(f"SELECT COUNT(*) as count FROM {table}")
                stats[table] = cur.fetchone()['count']
            
            return stats
    
    def close(self):
        """Close all connections"""
        if self.pool:
            self.pool.closeall()
            logger.info("Database pool closed")


_db_instance = None


def get_db() -> "DatabaseManager":
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
    return _db_instance


# Backward-compatible singleton (lazy + test-friendly)
db = _DisabledDatabaseProxy() if _DISABLE_SINGLETONS else get_db()
