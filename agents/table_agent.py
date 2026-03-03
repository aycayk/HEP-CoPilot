"""
Table Agent - HEP data table analysis and interpretation
Adapted from phase_3/MAIN/agents/table_agent.py
Extracts, parses, and enriches physics data tables with term explanations
"""

import re
import json
import os
from typing import List, Dict, Any, Optional

from config.ollama_client import get_ollama_client
from utils.logger import logger
from agents.terminologist_agent import TerminologistAgent


class TableAgent:
    """
    Expert agent for HEP data table analysis
    
    Responsibilities:
    - Parse LaTeX tables into structured data
    - Enrich table cells with term explanations
    - Compare multiple tables
    - Answer questions about table data
    - Generate SQL queries for table analysis
    """
    
    def __init__(self, ollama_client=None, terminologist=None):
        """
        Initialize Table Agent
        
        Args:
            ollama_client: Ollama client instance (optional)
            terminologist: TerminologistAgent instance (optional)
        """
        self.ollama = ollama_client or get_ollama_client()
        self.terminologist = terminologist or TerminologistAgent(self.ollama)
        from database.db_manager import DatabaseManager
        self.db = DatabaseManager()
        logger.info("✅ TableAgent initialized (Ollama backend)")
    
    # ═══════════════════════════════════════════════════════════════════
    # TABLE PARSING
    # ═══════════════════════════════════════════════════════════════════
    
    def parse_latex_table(self, table_block: str) -> Dict[str, Any]:
        """
        Parse LaTeX table block into structured data
        
        Args:
            table_block: LaTeX table environment text
        
        Returns:
            {
                'caption': str,
                'label': str,
                'header': List[str],
                'rows': List[List[str]],
                'raw_block': str
            }
        """
        # Extract caption
        caption_match = re.search(r"\\caption\{(.*?)\}", table_block, re.DOTALL)
        if not caption_match:
            caption_match = re.search(r"\\topcaption\{(.*?)\}", table_block, re.DOTALL)
        caption = caption_match.group(1).strip() if caption_match else ""
        
        # Extract label
        label_match = re.search(r"\\label\{(.*?)\}", table_block)
        label = label_match.group(1).strip() if label_match else ""
        
        # Extract tabular content
        tabular_match = re.search(
            r"\\begin\{tabular\}\{(.*?)\}(.*?)\\end\{tabular\}",
            table_block,
            re.DOTALL
        )
        
        if tabular_match:
            tabular_body = tabular_match.group(2)
            
            # Split rows
            raw_rows = [
                row.strip() for row in tabular_body.split("\\\\")
                if row.strip() and not row.strip().startswith("\\hline")
            ]
            
            # Parse header and body
            header = []
            body_rows = []
            
            for idx, row in enumerate(raw_rows):
                cols = [col.strip() for col in row.split("&")]
                
                if idx == 0:
                    # First row is header
                    header = [col.replace("{", "").replace("}", "") for col in cols]
                else:
                    body_rows.append(cols)
        else:
            header = []
            body_rows = []
        
        return {
            'caption': caption,
            'label': label,
            'header': header,
            'rows': body_rows,
            'raw_block': table_block
        }
    
    # ═══════════════════════════════════════════════════════════════════
    # TERM ENRICHMENT
    # ═══════════════════════════════════════════════════════════════════
    
    def enrich_table_with_terms(
        self,
        table: Dict[str, Any],
        context: str = ""
    ) -> Dict[str, Any]:
        """
        Enrich table cells with HEP term explanations
        
        Args:
            table: Parsed table dictionary
            context: Surrounding text for better term explanations
        
        Returns:
            Table dict with added 'enriched_rows' field
        """
        enriched_rows = []
        
        for row in table['rows']:
            enriched_row = []
            
            for cell in row:
                cell_info = {'raw': cell}
                
                # Check if cell contains HEP terms (LaTeX or special notation)
                if self._contains_hep_term(cell):
                    # Get explanation from terminologist
                    explanation = self.terminologist.explain_term(cell, context)
                    cell_info.update(explanation)
                
                enriched_row.append(cell_info)
            
            enriched_rows.append(enriched_row)
        
        table['enriched_rows'] = enriched_rows
        logger.info(f"✅ Enriched table: {table['caption'][:50]}...")
        return table
    
    def _contains_hep_term(self, cell_text: str) -> bool:
        """Check if cell contains HEP terminology"""
        # Check for LaTeX commands, math mode, or special symbols
        patterns = [
            r'\\',  # Backslash (LaTeX command)
            r'\$',  # Math mode
            r'p_T', 'E_T', 'm_T',  # Common HEP notations
            r'GeV', 'TeV', 'fb',  # Units
        ]
        
        for pattern in patterns:
            if re.search(pattern, cell_text):
                return True
        return False
    
    # ═══════════════════════════════════════════════════════════════════
    # TABLE COMPARISON
    # ═══════════════════════════════════════════════════════════════════
    
    def compare_tables(
        self,
        table1: Dict[str, Any],
        table2: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compare two tables and find differences
        
        Args:
            table1, table2: Parsed table dictionaries
        
        Returns:
            {
                'common_rows': List[str],  # Row keys in both tables
                'only_in_table1': List[dict],
                'only_in_table2': List[dict],
                'differences': List[dict]  # Value differences in common rows
            }
        """
        h1 = table1.get('header', [])
        h2 = table2.get('header', [])
        
        if not h1 or not h2:
            logger.warning("Cannot compare tables: missing headers")
            return {
                'common_rows': [],
                'only_in_table1': [],
                'only_in_table2': [],
                'differences': []
            }
        
        # Use first column as row key
        rows1 = table1.get('rows', [])
        rows2 = table2.get('rows', [])
        
        # Build dictionaries keyed by first column
        dict1 = {row[0].strip(): row for row in rows1 if row}
        dict2 = {row[0].strip(): row for row in rows2 if row}
        
        keys1 = set(dict1.keys())
        keys2 = set(dict2.keys())
        
        common = keys1 & keys2
        only_in_1 = keys1 - keys2
        only_in_2 = keys2 - keys1
        
        # Find value differences in common rows
        diffs = []
        for key in common:
            row1 = dict1[key]
            row2 = dict2[key]
            
            row_diff = {}
            for i in range(1, min(len(h1), len(row1), len(row2))):
                val1 = row1[i] if i < len(row1) else ""
                val2 = row2[i] if i < len(row2) else ""
                
                if val1 != val2:
                    row_diff[h1[i]] = {'table1': val1, 'table2': val2}
            
            if row_diff:
                diffs.append({'row': key, 'differences': row_diff})
        
        return {
            'common_rows': list(common),
            'only_in_table1': [dict1[k] for k in only_in_1],
            'only_in_table2': [dict2[k] for k in only_in_2],
            'differences': diffs
        }
    
    # ═══════════════════════════════════════════════════════════════════
    # QUESTION ANSWERING
    # ═══════════════════════════════════════════════════════════════════
    
    def answer_table_question(self,question: str,retrieved_tables: List[Dict[str, Any]]) -> str:
        """
        Answer user question about table data
        
        Args:
            question: User's question (e.g., "What are the values in table 2?")
            retrieved_tables: Relevant tables from database
        
        Returns:
            Natural language answer with table data
        """
        # Build context from tables
        context_parts = []
        
        for table in retrieved_tables[:2]:  # Top 2 tables
            caption = table.get('caption', 'Table')
            header = table.get('header', [])
            rows = table.get('rows', [])[:5]  # First 5 rows
            
            table_text = f"**{caption}**\n"
            table_text += "Headers: " + ", ".join(header) + "\n"
            
            for row in rows:
                table_text += " | ".join(row) + "\n"
            
            context_parts.append(table_text)
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""You are a particle physics expert assistant analyzing experimental data tables.

                **User Question:**
                {question}

                **Relevant Tables:**
                {context}

                **Task:**
                Answer the user's question based on the table data provided.

                - Reference specific table numbers and values
                - Explain what the data means in physics context
                - Include units where relevant
                - Be precise with numbers
                - Keep it to 3-4 sentences

                Answer:"""

        try:
            response = self.ollama.generate(
                model='llama3.2',
                prompt=prompt,
                options={'temperature': 0.2}
            )
            answer = response['response'] if isinstance(response, dict) else response
            return answer.strip()
        except Exception as e:
            logger.error(f"Table question answering failed: {e}")
            return "I apologize, but I'm unable to analyze that table at the moment."
    
    # ═══════════════════════════════════════════════════════════════════
    # SQL GENERATION (for future use)
    # ═══════════════════════════════════════════════════════════════════
    
    def generate_sql_for_table(self,question: str,table_metadata: Dict[str, Any]) -> str:
        """
        Generate SQL query to analyze table data
        
        Args:
            question: User question
            table_metadata: Table schema and info
        
        Returns:
            SQL query string
        """
        # This will be enhanced with few-shot learning later
        prompt = f"""Generate a PostgreSQL query to answer this question about a HEP data table.

                    **Question:** {question}

                    **Table:** {table_metadata.get('label', 'hep_tables')}
                    **Columns:** {', '.join(table_metadata.get('header', []))}

                    **Schema:**
                    - table_id, paper_id, caption, label
                    - Rows are stored in table_rows with JSONB row_data

                    Generate a SELECT query. Return ONLY the SQL query.
                    """

        try:
            response = self.ollama.generate(
                model='llama3.2',
                prompt=prompt,
                options={'temperature': 0.0}
            )
            sql_text = response['response'] if isinstance(response, dict) else response
            sql = sql_text.strip()
            # Clean SQL
            sql = sql.replace("```sql", "").replace("```", "").strip()
            return sql
        except Exception as e:
            logger.error(f"SQL generation failed: {e}")
            return ""


# Singleton instance (optional)
table_agent = None


def get_table_agent() -> "TableAgent":
    """Return a lazily-initialized singleton TableAgent."""
    global table_agent
    if table_agent is None:
        table_agent = TableAgent()
    return table_agent


if not os.getenv("HEP_COPILOT_DISABLE_SINGLETONS"):
    try:
        table_agent = TableAgent()
    except Exception as e:
        logger.warning(f"TableAgent singleton init skipped: {e}")
        table_agent = None


# Convenience function
def analyze_table(table_block: str, context: str = "") -> Dict[str, Any]:
    """Parse and enrich a LaTeX table (convenience function)"""
    agent = get_table_agent()
    parsed = agent.parse_latex_table(table_block)
    enriched = agent.enrich_table_with_terms(parsed, context)
    return enriched
