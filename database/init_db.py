"""
Database initialization script
Creates schema and optionally loads sample data
"""

import sys
import psycopg2
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from utils.logger import logger


def init_database(drop_existing=False):
    """
    Initialize PostgreSQL database with schema
    
    Args:
        drop_existing: If True, drop all tables first (DANGEROUS!)
    """
    try:
        # Connect to PostgreSQL
        db_config = config.get('database', default={})
        conn = psycopg2.connect(
            host=db_config.get('host', 'localhost'),
            port=db_config.get('port', 5432),
            database=db_config.get('database', 'hep_copilot'),
            user=db_config.get('user', 'postgres'),
            password=db_config.get('password', '')
        )
        conn.autocommit = True
        cur = conn.cursor()
        
        logger.info(f"Connected to database: {db_config.get('database', 'hep_copilot')}")
        
        # Enable pgvector extension
        logger.info("Enabling pgvector extension...")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        logger.info("✅ pgvector extension enabled")
        
        # Drop tables if requested
        if drop_existing:
            logger.warning("⚠️  Dropping all existing tables...")
            tables = [
                'query_logs', 'cross_references', 'hep_bins', 'hep_figures',
                'table_rows', 'hep_tables', 'equations', 'sections',
                'extracted_terms', 'papers'
            ]
            for table in tables:
                cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                logger.info(f"Dropped table: {table}")
            
            # Drop materialized view
            cur.execute("DROP MATERIALIZED VIEW IF EXISTS database_stats")
            logger.info("Dropped view: database_stats")
        
        # Load and execute schema
        schema_path = Path(__file__).parent / 'schema.sql'
        if not schema_path.exists():
            logger.error(f"Schema file not found: {schema_path}")
            return False
        
        logger.info(f"Loading schema from: {schema_path}")
        with open(schema_path, 'r') as f:
            schema_sql = f.read()
        
        # Execute schema (may have multiple statements)
        cur.execute(schema_sql)
        logger.info("✅ Schema executed successfully")
        
        # Verify tables
        cur.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' 
                AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """)
        tables = cur.fetchall()
        logger.info(f"✅ Created {len(tables)} tables:")
        for table in tables:
            logger.info(f"   - {table[0]}")
        
        # Close connection
        cur.close()
        conn.close()
        
        logger.info("✅ Database initialization complete!")
        return True
        
    except psycopg2.Error as e:
        logger.error(f"❌ Database error: {e}")
        return False
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        return False


def test_connection():
    """Test database connection"""
    try:
        db_config = config.get('database', default={})
        conn = psycopg2.connect(
            host=db_config.get('host', 'localhost'),
            port=db_config.get('port', 5432),
            database=db_config.get('database', 'hep_copilot'),
            user=db_config.get('user', 'postgres'),
            password=db_config.get('password', '')
        )
        cur = conn.cursor()
        
        # Test pgvector
        cur.execute("SELECT 1")
        result = cur.fetchone()
        
        # Check pgvector extension
        cur.execute("SELECT * FROM pg_extension WHERE extname = 'vector'")
        vector_ext = cur.fetchone()
        
        cur.close()
        conn.close()
        
        logger.info("✅ Connection test successful")
        logger.info(f"✅ pgvector extension: {'installed' if vector_ext else 'NOT INSTALLED'}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Connection test failed: {e}")
        return False


def load_sample_data():
    """Load sample HEP papers for testing"""
    from database.db_manager import db
    from data_processing.latex_parser import LaTeXParser
    from utils.embeddings import get_embedding_model
    
    logger.info("Loading sample data...")
    
    # Sample papers directory
    sample_dir = Path(__file__).parent.parent / 'data' / 'papers'
    if not sample_dir.exists():
        logger.warning(f"Sample data directory not found: {sample_dir}")
        return
    
    parser = LaTeXParser()
    embed = get_embedding_model()
    # Optional: auto-match to HEPData
    try:
        from data_sources.hepdata_match import match_paper_to_hepdata
    except Exception:
        match_paper_to_hepdata = None
    
    # Load .tex files
    tex_files = list(sample_dir.glob('*.tex'))
    logger.info(f"Found {len(tex_files)} .tex files")
    
    for tex_file in tex_files[:3]:  # Load first 3 papers
        try:
            logger.info(f"Processing: {tex_file.name}")
            paper_data = parser.parse_file(str(tex_file))
            
            # Generate embedding for abstract
            if paper_data.get('abstract'):
                abstract_embedding = embed.embed(paper_data['abstract'])
            else:
                abstract_embedding = None
            
            # Insert paper
            paper_payload = {
                'arxiv_id': tex_file.stem,
                'title': paper_data.get('title', 'Untitled'),
                'abstract': paper_data.get('abstract', ''),
                'authors': 'Sample Authors',
                'embedding': abstract_embedding,
            }

            # Best-effort HEPData linking (auto-accept only if high confidence)
            if match_paper_to_hepdata and paper_payload['title']:
                accepted, ranked = match_paper_to_hepdata(
                    title=paper_payload['title'],
                    arxiv_id=paper_payload['arxiv_id'],
                )
                if accepted:
                    paper_payload['hepdata_record_id'] = accepted.record_id
                    paper_payload['hepdata_version'] = 1

            paper_id = db.insert_paper(paper_payload)
            
            # Insert sections
            sections_data = []
            for i, section in enumerate(paper_data.get('sections', [])[:10]):  # First 10 sections
                section_text = f"{section['title']} {section['content']}"
                section_embedding = embed.embed(section_text)
                
                sections_data.append({
                    'paper_id': paper_id,
                    'title': section['title'],
                    'content': section['content'],
                    'section_number': str(i + 1),
                    'level': section.get('level', 1),
                    'embedding': section_embedding
                })
            
            if sections_data:
                db.bulk_insert_sections(sections_data)
            
            logger.info(f"✅ Loaded paper: {paper_data.get('title', 'Untitled')[:50]}...")
            
        except Exception as e:
            logger.error(f"Failed to load {tex_file.name}: {e}")
    
    # Show stats
    stats = db.get_stats()
    logger.info("✅ Sample data loaded:")
    for key, value in stats.items():
        logger.info(f"   - {key}: {value}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Initialize HEP-CoPilot database')
    parser.add_argument('--drop', action='store_true', help='Drop existing tables (DANGEROUS!)')
    parser.add_argument('--test', action='store_true', help='Test connection only')
    parser.add_argument('--sample', action='store_true', help='Load sample data')
    
    args = parser.parse_args()
    
    if args.test:
        test_connection()
    else:
        success = init_database(drop_existing=args.drop)
        
        if success and args.sample:
            load_sample_data()
