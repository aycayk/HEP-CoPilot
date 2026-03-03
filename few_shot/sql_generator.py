"""
Few-Shot SQL Query Generator
Generates PostgreSQL queries using semantic example selection and LLM
"""

from typing import Optional

from config.ollama_client import get_ollama_client
from utils.logger import logger
from few_shot.faiss_selector import faiss_selector
from few_shot.examples import SQL_GENERATION_TEMPLATE


class SQLGenerator:
    """
    Few-shot SQL query generator for HEP database
    Uses FAISS to select relevant examples, then prompts LLM
    """
    
    def __init__(self, ollama_client=None):
        """
        Initialize SQL Generator
        
        Args:
            ollama_client: Ollama client instance (optional)
        """
        self.ollama = ollama_client or get_ollama_client()
        self.selector = faiss_selector
        logger.info("✅ SQLGenerator initialized (Few-shot + Ollama)")
    
    def generate_sql(
        self,
        question: str,
        num_examples: int = 3,
        temperature: float = 0.0
    ) -> Optional[str]:
        """
        Generate SQL query using few-shot learning
        
        Args:
            question: User's natural language question
            num_examples: Number of similar examples to use
            temperature: LLM temperature (0.0 = deterministic)
        
        Returns:
            SQL query string or None if generation fails
        """
        # Select relevant examples
        examples = self.selector.select_examples(question, k=num_examples)
        
        # Format examples for prompt
        few_shot_text = self.selector.format_examples(examples)
        
        # Build prompt
        prompt = SQL_GENERATION_TEMPLATE.format(
            few_shot_examples=few_shot_text,
            user_question=question
        )
        
        # Generate SQL with LLM
        try:
            response = self.ollama.generate(
                model='llama3.2',
                prompt=prompt,
                options={'temperature': temperature}
            )
            # Extract response text
            response_text = response['response'] if isinstance(response, dict) else response
            
            # Clean SQL
            sql = self._clean_sql(response_text)
            
            if sql:
                logger.info(f"✅ Generated SQL: {sql[:100]}...")
                return sql
            else:
                logger.warning(f"⚠️  Failed to extract valid SQL from response")
                return None
                
        except Exception as e:
            logger.error(f"❌ SQL generation failed: {e}")
            return None
    
    def _clean_sql(self, response: str) -> Optional[str]:
        """
        Clean and validate SQL query from LLM response
        
        Args:
            response: Raw LLM response
        
        Returns:
            Cleaned SQL query or None
        """
        # Remove markdown code blocks
        sql = response.strip()
        sql = sql.replace("```sql", "").replace("```SQL", "").replace("```", "").strip()
        
        # Remove explanation text (take only first SQL statement)
        lines = sql.split('\n')
        sql_lines = []
        in_query = False
        
        for line in lines:
            line_upper = line.strip().upper()
            
            # Start of SQL query
            if line_upper.startswith('SELECT') or line_upper.startswith('WITH'):
                in_query = True
            
            # Add SQL lines
            if in_query:
                sql_lines.append(line)
                
                # End of query (semicolon)
                if line.strip().endswith(';'):
                    break
        
        sql = '\n'.join(sql_lines).strip()
        
        # Validate it's a query
        if not sql:
            return None
        
        sql_upper = sql.upper()
        if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
            return None
        
        # Ensure it ends with semicolon
        if not sql.endswith(';'):
            sql += ';'
        
        return sql
    
    def validate_sql(self, sql: str) -> bool:
        """
        Basic SQL validation (syntax check)
        
        Args:
            sql: SQL query
        
        Returns:
            True if valid, False otherwise
        """
        if not sql:
            return False
        
        sql_upper = sql.upper().strip()
        
        # Must start with SELECT or WITH (CTE)
        if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
            return False
        
        # Basic SQL injection prevention
        dangerous_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'CREATE', 'TRUNCATE']
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                logger.warning(f"⚠️  Dangerous keyword detected: {keyword}")
                return False
        
        return True


# Singleton instance
sql_generator = SQLGenerator()


# Convenience function
def generate_hep_sql(question: str) -> Optional[str]:
    """Generate SQL query from natural language (convenience function)"""
    return sql_generator.generate_sql(question)
