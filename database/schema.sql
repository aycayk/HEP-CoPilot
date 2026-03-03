-- HEP-CoPilot Database Schema
-- PostgreSQL 14+ with pgvector extension

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- =================================================================
-- PAPERS TABLE
-- =================================================================
CREATE TABLE IF NOT EXISTS papers (
    paper_id SERIAL PRIMARY KEY,
    arxiv_id VARCHAR(50) UNIQUE NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT,
    authors TEXT,
    pdf_url TEXT,
    hepdata_record_id VARCHAR(50),
    hepdata_version INTEGER DEFAULT 1,
    embedding vector(768),  -- allenai-specter embeddings
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_papers_arxiv ON papers(arxiv_id);
CREATE INDEX idx_papers_hepdata_record ON papers(hepdata_record_id);
CREATE INDEX idx_papers_embedding ON papers USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- =================================================================
-- SECTIONS TABLE
-- =================================================================
CREATE TABLE IF NOT EXISTS sections (
    section_id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(paper_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    section_number VARCHAR(20),
    level INTEGER DEFAULT 1,
    embedding vector(768),
    search_text tsvector,  -- Full-text search
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_sections_paper ON sections(paper_id);
CREATE INDEX idx_sections_embedding ON sections USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_sections_search ON sections USING gin(search_text);

-- Trigger to update search_text automatically
CREATE OR REPLACE FUNCTION sections_search_trigger() RETURNS trigger AS $$
BEGIN
    NEW.search_text := 
        setweight(to_tsvector('english', COALESCE(NEW.title, '')), 'A') ||
        setweight(to_tsvector('english', COALESCE(NEW.content, '')), 'B');
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

CREATE TRIGGER sections_search_update BEFORE INSERT OR UPDATE
ON sections FOR EACH ROW EXECUTE FUNCTION sections_search_trigger();

-- =================================================================
-- EQUATIONS TABLE
-- =================================================================
CREATE TABLE IF NOT EXISTS equations (
    equation_id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(paper_id) ON DELETE CASCADE,
    section_id INTEGER REFERENCES sections(section_id) ON DELETE CASCADE,
    latex TEXT NOT NULL,
    label VARCHAR(100),
    context TEXT,
    natural_form TEXT,  -- Human-readable explanation
    explanation TEXT,   -- Technical explanation
    embedding vector(768),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_equations_paper ON equations(paper_id);
CREATE INDEX idx_equations_section ON equations(section_id);
CREATE INDEX idx_equations_label ON equations(label);

-- =================================================================
-- HEP TABLES
-- =================================================================
CREATE TABLE IF NOT EXISTS hep_tables (
    table_id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(paper_id) ON DELETE CASCADE,
    table_number VARCHAR(20),
    caption TEXT,
    label VARCHAR(100),
    context TEXT,  -- Surrounding text
    header JSONB,  -- Column headers
    embedding vector(768),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_tables_paper ON hep_tables(paper_id);
CREATE INDEX idx_tables_label ON hep_tables(label);

-- =================================================================
-- TABLE ROWS (Structured data with enriched terms)
-- =================================================================
CREATE TABLE IF NOT EXISTS table_rows (
    row_id SERIAL PRIMARY KEY,
    table_id INTEGER REFERENCES hep_tables(table_id) ON DELETE CASCADE,
    row_number INTEGER NOT NULL,
    row_data JSONB NOT NULL,  -- {"col1": "value1", "term_explanation": {...}}
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_table_rows_table ON table_rows(table_id);
CREATE INDEX idx_table_rows_data ON table_rows USING gin(row_data);

-- =================================================================
-- HEP FIGURES
-- =================================================================
CREATE TABLE IF NOT EXISTS hep_figures (
    figure_id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(paper_id) ON DELETE CASCADE,
    figure_number VARCHAR(20),
    caption TEXT,
    label VARCHAR(100),
    graphics_path TEXT,
    observable TEXT,  -- Main observable (e.g., "cross-section")
    y_variables JSONB,  -- List of y-axis variables
    qualifiers JSONB,  -- Additional qualifiers
    metadata JSONB,  -- Other metadata
    section_summary TEXT,  -- Context from section
    embedding vector(768),
    search_text tsvector,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_figures_paper ON hep_figures(paper_id);
CREATE INDEX idx_figures_label ON hep_figures(label);
CREATE INDEX idx_figures_embedding ON hep_figures USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_figures_search ON hep_figures USING gin(search_text);

-- Trigger for figures search_text
CREATE OR REPLACE FUNCTION figures_search_trigger() RETURNS trigger AS $$
BEGIN
    NEW.search_text := 
        setweight(to_tsvector('english', COALESCE(NEW.caption, '')), 'A') ||
        setweight(to_tsvector('english', COALESCE(NEW.observable, '')), 'B') ||
        setweight(to_tsvector('english', COALESCE(NEW.section_summary, '')), 'C');
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

CREATE TRIGGER figures_search_update BEFORE INSERT OR UPDATE
ON hep_figures FOR EACH ROW EXECUTE FUNCTION figures_search_trigger();

-- =================================================================
-- FIGURE DATA POINTS (for graph_agent SQL queries)
-- =================================================================
CREATE TABLE IF NOT EXISTS hep_bins (
    bin_id SERIAL PRIMARY KEY,
    figure_id INTEGER REFERENCES hep_figures(figure_id) ON DELETE CASCADE,
    x_low DECIMAL,
    x_high DECIMAL,
    x_mid DECIMAL,
    y_value DECIMAL,
    y_error DECIMAL,
    bin_data JSONB,  -- Additional bin metadata
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_bins_figure ON hep_bins(figure_id);
CREATE INDEX idx_bins_data ON hep_bins USING gin(bin_data);

-- =================================================================
-- CROSS-REFERENCES
-- =================================================================
CREATE TABLE IF NOT EXISTS cross_references (
    ref_id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(paper_id) ON DELETE CASCADE,
    source_type VARCHAR(20),  -- 'section', 'equation', 'table', 'figure'
    source_id INTEGER,
    target_type VARCHAR(20),
    target_id INTEGER,
    ref_label VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_refs_paper ON cross_references(paper_id);
CREATE INDEX idx_refs_source ON cross_references(source_type, source_id);
CREATE INDEX idx_refs_target ON cross_references(target_type, target_id);

-- =================================================================
-- EXTRACTED TERMS (HEP terminology dictionary)
-- =================================================================
CREATE TABLE IF NOT EXISTS extracted_terms (
    term_id SERIAL PRIMARY KEY,
    term VARCHAR(200) UNIQUE NOT NULL,
    pronunciation TEXT,
    natural_form TEXT,
    explanation TEXT,
    usecase TEXT,
    category VARCHAR(50),  -- 'particle', 'observable', 'detector', etc.
    frequency INTEGER DEFAULT 1,
    embedding vector(768),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_terms_term ON extracted_terms(term);
CREATE INDEX idx_terms_category ON extracted_terms(category);
CREATE INDEX idx_terms_embedding ON extracted_terms USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- =================================================================
-- QUERY LOGS (for monitoring and improvement)
-- =================================================================
CREATE TABLE IF NOT EXISTS query_logs (
    log_id SERIAL PRIMARY KEY,
    user_id VARCHAR(100),
    question TEXT NOT NULL,
    intent VARCHAR(50),
    agent VARCHAR(50),
    response TEXT,
    execution_time DECIMAL,
    success BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_logs_user ON query_logs(user_id);
CREATE INDEX idx_logs_created ON query_logs(created_at);
CREATE INDEX idx_logs_agent ON query_logs(agent);

-- =================================================================
-- VIEWS
-- =================================================================

-- Materialized view for fast stats
CREATE MATERIALIZED VIEW IF NOT EXISTS database_stats AS
SELECT 
    (SELECT COUNT(*) FROM papers) as total_papers,
    (SELECT COUNT(*) FROM sections) as total_sections,
    (SELECT COUNT(*) FROM equations) as total_equations,
    (SELECT COUNT(*) FROM hep_tables) as total_tables,
    (SELECT COUNT(*) FROM hep_figures) as total_figures,
    (SELECT COUNT(*) FROM extracted_terms) as total_terms;

CREATE UNIQUE INDEX idx_stats ON database_stats((total_papers));

-- Function to refresh stats
CREATE OR REPLACE FUNCTION refresh_stats() RETURNS void AS $$
BEGIN
    REFRESH MATERIALIZED VIEW CONCURRENTLY database_stats;
END;
$$ LANGUAGE plpgsql;
