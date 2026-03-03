"""
Few-Shot Examples for HEP SQL Generation
Physics-specific query patterns for table and figure data extraction
"""

from datetime import datetime


def get_hep_sql_examples():
    """
    Get HEP-specific SQL few-shot examples
    
    Returns:
        List of {'input': str, 'query': str} dictionaries
    """
    
    examples = [
        # ═══════════════════════════════════════════════════════════════════
        # BASIC TABLE QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Show me all tables from paper 1",
            "query": """SELECT table_id, table_number, caption 
            FROM hep_tables 
            WHERE paper_id = 1 
            ORDER BY table_number"""
        },
        
        {
            "input": "What are the values in table 2?",
            "query": """SELECT row_data 
            FROM table_rows 
            WHERE table_id = (
                SELECT table_id FROM hep_tables WHERE table_number = '2' LIMIT 1
            )
            ORDER BY row_number"""
        },
        
        {
            "input": "Find tables about cross-section measurements",
            "query": """SELECT table_id, caption, label 
            FROM hep_tables 
            WHERE caption ILIKE '%cross%section%' OR caption ILIKE '%cross-section%'
            ORDER BY table_id"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # FIGURE QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Show me figure 3",
            "query": """SELECT figure_id, caption, observable, y_variables 
            FROM hep_figures 
            WHERE figure_number = '3' 
            LIMIT 1"""
        },
        
        {
            "input": "What figures show transverse momentum distributions?",
            "query": """SELECT figure_number, caption, observable 
            FROM hep_figures 
            WHERE observable ILIKE '%transverse%momentum%' 
               OR observable ILIKE '%p_T%' 
               OR observable ILIKE '%pt%'
            ORDER BY figure_number"""
        },
        
        {
            "input": "Find all figures related to Higgs boson",
            "query": """SELECT figure_number, caption, observable 
            FROM hep_figures 
            WHERE caption ILIKE '%Higgs%' 
               OR observable ILIKE '%Higgs%'
               OR section_summary ILIKE '%Higgs%'
            ORDER BY figure_number"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # BIN-LEVEL DATA EXTRACTION
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Get the data points from figure 2",
            "query": """SELECT x_mid, y_value, y_error 
            FROM hep_bins 
            WHERE figure_id = (
                SELECT figure_id FROM hep_figures WHERE figure_number = '2' LIMIT 1
            )
            ORDER BY x_mid"""
        },
        
        {
            "input": "Show data points where x is greater than 100 GeV",
            "query": """SELECT b.x_mid, b.y_value, b.y_error, f.caption 
            FROM hep_bins b
            JOIN hep_figures f ON b.figure_id = f.figure_id
            WHERE b.x_mid > 100 
            ORDER BY b.x_mid"""
        },
        
        {
            "input": "What is the maximum y-value in figure 5?",
            "query": """SELECT MAX(y_value) as max_y, MIN(y_value) as min_y, AVG(y_value) as avg_y
            FROM hep_bins 
            WHERE figure_id = (
                SELECT figure_id FROM hep_figures WHERE figure_number = '5' LIMIT 1
            )"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # CROSS-REFERENCE QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Which figures are referenced in section 3?",
            "query": """SELECT DISTINCT f.figure_number, f.caption
            FROM cross_references cr
            JOIN hep_figures f ON cr.target_id = f.figure_id
            WHERE cr.source_type = 'section' 
              AND cr.target_type = 'figure'
              AND cr.source_id = (SELECT section_id FROM sections WHERE section_number = '3' LIMIT 1)
            ORDER BY f.figure_number"""
        },
        
        {
            "input": "Find equations related to table 1",
            "query": """SELECT e.equation_id, e.latex, e.label
            FROM cross_references cr
            JOIN equations e ON cr.target_id = e.equation_id
            WHERE cr.source_type = 'table' 
              AND cr.target_type = 'equation'
              AND cr.source_id = (SELECT table_id FROM hep_tables WHERE table_number = '1' LIMIT 1)"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # TERMINOLOGY QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "What does pt mean?",
            "query": """SELECT term, natural_form, explanation, pronunciation 
            FROM extracted_terms 
            WHERE term ILIKE '%pt%' OR natural_form ILIKE '%transverse%momentum%'
            ORDER BY frequency DESC 
            LIMIT 5"""
        },
        
        {
            "input": "Find all particle-related terms",
            "query": """SELECT term, natural_form, explanation 
            FROM extracted_terms 
            WHERE category = 'particle' 
            ORDER BY frequency DESC 
            LIMIT 20"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # PAPER-LEVEL QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "How many sections does paper 2 have?",
            "query": """SELECT COUNT(*) as section_count 
            FROM sections 
            WHERE paper_id = 2"""
        },
        
        {
            "input": "List all papers about SUSY searches",
            "query": """SELECT paper_id, title, abstract 
            FROM papers 
            WHERE title ILIKE '%SUSY%' 
               OR title ILIKE '%supersymmetry%' 
               OR abstract ILIKE '%SUSY%'
            ORDER BY paper_id"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # ADVANCED ANALYTICAL QUERIES
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Compare the number of bins across all figures",
            "query": """SELECT f.figure_number, f.caption, COUNT(b.bin_id) as bin_count
            FROM hep_figures f
            LEFT JOIN hep_bins b ON f.figure_id = b.figure_id
            GROUP BY f.figure_id, f.figure_number, f.caption
            ORDER BY bin_count DESC"""
        },
        
        {
            "input": "Find figures with the most data uncertainty",
            "query": """SELECT f.figure_number, f.caption, AVG(b.y_error) as avg_error
            FROM hep_figures f
            JOIN hep_bins b ON f.figure_id = b.figure_id
            WHERE b.y_error IS NOT NULL
            GROUP BY f.figure_id, f.figure_number, f.caption
            ORDER BY avg_error DESC
            LIMIT 10"""
        },
        
        {
            "input": "What papers have the most equations?",
            "query": """SELECT p.paper_id, p.title, COUNT(e.equation_id) as equation_count
            FROM papers p
            LEFT JOIN equations e ON p.paper_id = e.paper_id
            GROUP BY p.paper_id, p.title
            ORDER BY equation_count DESC
            LIMIT 5"""
        },
        
        # ═══════════════════════════════════════════════════════════════════
        # SEMANTIC SEARCH PATTERNS (using embeddings)
        # ═══════════════════════════════════════════════════════════════════
        {
            "input": "Find sections similar to 'background estimation methods'",
            "query": """SELECT section_id, title, content,
                1 - (embedding <=> '[QUERY_EMBEDDING]'::vector) AS similarity
            FROM sections
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> '[QUERY_EMBEDDING]'::vector
            LIMIT 5"""
        },
        
        {
            "input": "Search for figures about jet reconstruction",
            "query": """SELECT figure_number, caption, observable,
                1 - (embedding <=> '[QUERY_EMBEDDING]'::vector) AS similarity
            FROM hep_figures
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> '[QUERY_EMBEDDING]'::vector
            LIMIT 5"""
        }
    ]
    
    return examples


# SQL Generation Prompt Template
SQL_GENERATION_TEMPLATE = """You are an expert in PostgreSQL and High Energy Physics data analysis.

Generate a SQL query to answer the user's question based on the HEP-CoPilot database schema.

**DATABASE SCHEMA:**

Tables:
- papers (paper_id, arxiv_id, title, abstract, authors, embedding)
- sections (section_id, paper_id, title, content, section_number, level, embedding, search_text)
- equations (equation_id, paper_id, section_id, latex, label, context, natural_form, explanation)
- hep_tables (table_id, paper_id, table_number, caption, label, context, header, embedding)
- table_rows (row_id, table_id, row_number, row_data JSONB)
- hep_figures (figure_id, paper_id, figure_number, caption, label, graphics_path, observable, y_variables JSONB, qualifiers JSONB, metadata JSONB, section_summary, embedding, search_text)
- hep_bins (bin_id, figure_id, x_low, x_high, x_mid, y_value, y_error, bin_data JSONB)
- extracted_terms (term_id, term, pronunciation, natural_form, explanation, usecase, category, frequency, embedding)
- cross_references (ref_id, paper_id, source_type, source_id, target_type, target_id, ref_label)

**FEW-SHOT EXAMPLES:**
{few_shot_examples}

**USER QUESTION:**
{user_question}

**REQUIREMENTS:**
1. Use proper PostgreSQL syntax
2. Include appropriate JOINs when querying related tables
3. Use ILIKE for case-insensitive text search
4. For semantic search, use vector similarity (embedding <=> '[QUERY_EMBEDDING]'::vector)
5. Always include LIMIT for potentially large result sets
6. Use meaningful column aliases
7. Return ONLY the SQL query, no explanations

**SQL QUERY:**
"""
