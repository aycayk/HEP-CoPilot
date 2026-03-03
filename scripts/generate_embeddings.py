#!/usr/bin/env python3
"""
Generate embeddings for sections that don't have them yet.
Uses allenai-specter model optimized for scientific text.
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_manager import DatabaseManager
from utils.embeddings import get_embedding_model
from utils.logger import logger


def embed_sections(batch_size: int = 16, limit: int = None):
    """
    Generate embeddings for sections without embeddings.
    
    Args:
        batch_size: Number of sections to process at once
        limit: Maximum number of sections to process (None = all)
    """
    db = DatabaseManager()
    embed_model = get_embedding_model()
    
    # Get sections without embeddings
    with db.get_cursor() as cur:
        query = """
            SELECT section_id, title, content 
            FROM sections 
            WHERE embedding IS NULL
            ORDER BY section_id
        """
        if limit:
            query += f" LIMIT {limit}"
        
        cur.execute(query)
        sections = cur.fetchall()
    
    if not sections:
        logger.info("All sections already have embeddings")
        return
    
    logger.info(f"Found {len(sections)} sections without embeddings")
    
    # Process in batches
    processed = 0
    for i in range(0, len(sections), batch_size):
        batch = sections[i:i+batch_size]
        
        # Prepare texts for embedding (title + content preview)
        texts = []
        for s in batch:
            title = s['title'] or ''
            content = s['content'] or ''
            # Combine title with content (truncate if too long)
            text = f"{title}\n\n{content[:4000]}"
            texts.append(text)
        
        # Generate embeddings
        embeddings = embed_model.embed_batch(texts, batch_size=batch_size)
        
        # Update database
        with db.get_cursor() as cur:
            for j, s in enumerate(batch):
                embedding_list = embeddings[j].tolist()
                cur.execute(
                    "UPDATE sections SET embedding = %s WHERE section_id = %s",
                    (embedding_list, s['section_id'])
                )
        
        processed += len(batch)
        logger.info(f"Processed {processed}/{len(sections)} sections")
    
    logger.info(f"✅ Completed embedding {processed} sections")


def embed_figures(batch_size: int = 16, limit: int = None):
    """
    Generate embeddings for figures without embeddings.
    
    Args:
        batch_size: Number of figures to process at once
        limit: Maximum number of figures to process (None = all)
    """
    db = DatabaseManager()
    embed_model = get_embedding_model()
    
    # Get figures without embeddings
    with db.get_cursor() as cur:
        query = """
            SELECT figure_id, caption, observable, label
            FROM hep_figures 
            WHERE embedding IS NULL
            ORDER BY figure_id
        """
        if limit:
            query += f" LIMIT {limit}"
        
        cur.execute(query)
        figures = cur.fetchall()
    
    if not figures:
        logger.info("All figures already have embeddings")
        return
    
    logger.info(f"Found {len(figures)} figures without embeddings")
    
    # Process in batches
    processed = 0
    for i in range(0, len(figures), batch_size):
        batch = figures[i:i+batch_size]
        
        # Prepare texts for embedding
        texts = []
        for f in batch:
            caption = f['caption'] or ''
            observable = f['observable'] or ''
            label = f['label'] or ''
            text = f"{label}\n{observable}\n{caption[:2000]}"
            texts.append(text)
        
        # Generate embeddings
        embeddings = embed_model.embed_batch(texts, batch_size=batch_size)
        
        # Update database
        with db.get_cursor() as cur:
            for j, f in enumerate(batch):
                embedding_list = embeddings[j].tolist()
                cur.execute(
                    "UPDATE hep_figures SET embedding = %s WHERE figure_id = %s",
                    (embedding_list, f['figure_id'])
                )
        
        processed += len(batch)
        logger.info(f"Processed {processed}/{len(figures)} figures")
    
    logger.info(f"✅ Completed embedding {processed} figures")


def embed_papers(batch_size: int = 8, limit: int = None):
    """
    Generate embeddings for papers without embeddings.
    
    Args:
        batch_size: Number of papers to process at once
        limit: Maximum number of papers to process (None = all)
    """
    db = DatabaseManager()
    embed_model = get_embedding_model()
    
    # Get papers without embeddings
    with db.get_cursor() as cur:
        query = """
            SELECT paper_id, title, abstract
            FROM papers 
            WHERE embedding IS NULL
            ORDER BY paper_id
        """
        if limit:
            query += f" LIMIT {limit}"
        
        cur.execute(query)
        papers = cur.fetchall()
    
    if not papers:
        logger.info("All papers already have embeddings")
        return
    
    logger.info(f"Found {len(papers)} papers without embeddings")
    
    # Process in batches
    processed = 0
    for i in range(0, len(papers), batch_size):
        batch = papers[i:i+batch_size]
        
        # Prepare texts for embedding
        texts = []
        for p in batch:
            title = p['title'] or ''
            abstract = p['abstract'] or ''
            text = f"{title}\n\n{abstract[:4000]}"
            texts.append(text)
        
        # Generate embeddings
        embeddings = embed_model.embed_batch(texts, batch_size=batch_size)
        
        # Update database
        with db.get_cursor() as cur:
            for j, p in enumerate(batch):
                embedding_list = embeddings[j].tolist()
                cur.execute(
                    "UPDATE papers SET embedding = %s WHERE paper_id = %s",
                    (embedding_list, p['paper_id'])
                )
        
        processed += len(batch)
        logger.info(f"Processed {processed}/{len(papers)} papers")
    
    logger.info(f"✅ Completed embedding {processed} papers")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate embeddings for database records")
    parser.add_argument("--type", choices=["sections", "figures", "papers", "all"], 
                        default="all", help="Type of records to embed")
    parser.add_argument("--batch-size", type=int, default=16, 
                        help="Batch size for embedding")
    parser.add_argument("--limit", type=int, default=None, 
                        help="Maximum number of records to process")
    
    args = parser.parse_args()
    
    if args.type in ["sections", "all"]:
        embed_sections(batch_size=args.batch_size, limit=args.limit)
    
    if args.type in ["figures", "all"]:
        embed_figures(batch_size=args.batch_size, limit=args.limit)
    
    if args.type in ["papers", "all"]:
        embed_papers(batch_size=args.batch_size, limit=args.limit)
    
    logger.info("🎉 Embedding generation complete!")
