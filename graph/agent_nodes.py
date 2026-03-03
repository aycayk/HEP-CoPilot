"""LangGraph node implementations for specialized agents.

This file was missing previously; orchestrator imports it.
Nodes are intentionally thin wrappers around the actual agent classes.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from graph.state import HEPCoPilotState, AgentResponse
from utils.logger import logger
from utils.es_logger import (
    log_retrieval_result,
    log_plot_generation,
    log_agent_execution,
)

from config.ollama_client import get_ollama_client
from database.db_manager import DatabaseManager
from utils.embeddings import get_embedding_model

# NOTE: heavy agent singletons are imported lazily inside node functions
# to keep lightweight workflows (e.g., text-only queries) fast.


def _normalize_db_row(row: Any, columns: List[str]) -> Dict[str, Any]:
    """
    Normalize DB row to dict regardless of whether it's tuple or dict.
    
    Args:
        row: DB row (could be dict, tuple, list, or RealDictRow)
        columns: Expected column names in order
        
    Returns:
        Dict with column names as keys
    """
    if row is None:
        return {}
    
    # Already a dict-like object
    if isinstance(row, dict):
        return dict(row)
    
    # Has items() method (e.g., RealDictRow, custom dict-like)
    if hasattr(row, 'items'):
        try:
            return dict(row.items())
        except (TypeError, ValueError):
            pass
    
    # Has get() method but no items() - extract by column names
    if hasattr(row, 'get'):
        return {col: row.get(col) for col in columns}
    
    # Tuple or list - map by position
    if isinstance(row, (tuple, list)):
        result = {}
        for i, col in enumerate(columns):
            if i < len(row):
                result[col] = row[i]
        return result
    
    # Unknown type - try to convert
    try:
        return dict(row)
    except (TypeError, ValueError):
        logger.warning(f"Could not normalize DB row of type {type(row)}")
        return {}


class NumericExtractionError(Exception):
    """Raised when numeric extraction fails (e.g., out of range)."""
    pass


def _extract_values_from_dataframe(
    df: pd.DataFrame,
    target_params: List[Dict[str, Any]],
    plot_result: Any,
    allow_extrapolation: bool = False,
    max_extrapolation_fraction: float = 0.1,
) -> Dict[str, Any]:
    """
    Extract numeric values from a DataFrame based on target parameters.
    
    Uses the safe nearest_point() with extrapolation guard.
    
    Args:
        df: DataFrame with data
        target_params: List of parameters to extract (from physics_intent)
        plot_result: PlotResult with column info
        allow_extrapolation: If False, raises error for out-of-range targets
        max_extrapolation_fraction: Max allowed distance as fraction of range
    
    Returns:
        Dict with extracted values and range info
        
    Raises:
        NumericExtractionError: If target is out of range and extrapolation not allowed
    """
    from utils.extractors import nearest_point, ExtrapolationError
    
    if df.empty or not target_params:
        return {"status": "no_extraction_needed", "values": {}}
    
    # Standardized extraction output for citation chain
    extracted = {
        "status": "success", 
        "values": {}, 
        "range_info": {},
        # Citation chain metadata
        "x_col_used": None,
        "selected_y_columns": [],
        "figure_id": None,  # Will be set by caller
        "plot_result": plot_result.to_dict() if plot_result and hasattr(plot_result, 'to_dict') else None,
    }
    x_col = plot_result.x_col if plot_result else "_x_mid"
    y_cols = plot_result.y_cols_used if plot_result else []
    
    extracted["x_col_used"] = x_col
    extracted["selected_y_columns"] = list(y_cols)
    
    if x_col not in df.columns:
        return {"status": "error", "error": f"x column '{x_col}' not found", "values": {}, 
                "x_col_used": x_col, "selected_y_columns": []}
    
    for param in target_params:
        param_type = param.get('type', '')
        value = param.get('value')
        
        if value is None:
            continue
        
        param_key = f"at_{param_type}={value}"
        
        try:
            # Use the safe nearest_point with extrapolation guard
            result = nearest_point(
                df=df,
                x_col=x_col,
                x_target=float(value),
                allow_extrapolation=allow_extrapolation,
                max_extrapolation_fraction=max_extrapolation_fraction,
            )
            
            # Store range info for user transparency
            extracted["range_info"][param_key] = result.to_dict()
            
            # Extract y values at this x
            row = df.loc[result.idx]
            extracted["values"][param_key] = {
                "x_requested": value,
                "x_used": result.x_used,
                "is_extrapolation": result.is_extrapolation,
                "distance_fraction": result.distance_fraction,
            }
            
            for y_col in y_cols[:4]:  # Limit to 4 columns
                if y_col in row:
                    y_val = row[y_col]
                    if pd.notna(y_val):
                        try:
                            extracted["values"][param_key][str(y_col)] = float(y_val)
                        except (ValueError, TypeError):
                            pass
            
            # Warn if interpolation distance is significant
            if result.distance_fraction > 0.05:
                extracted["values"][param_key]["_warning"] = (
                    f"Using nearest point {result.x_used}, which is "
                    f"{result.distance_fraction*100:.1f}% of data range from requested {value}"
                )
                
        except ExtrapolationError as e:
            # This is a CRITICAL error for limit questions - propagate up
            extracted["status"] = "extrapolation_error"
            extracted["error"] = str(e)
            extracted["values"][param_key] = {
                "x_requested": value,
                "error": "out_of_range",
                "message": str(e),
            }
            # Raise to trigger hard stop in figure_agent_node
            raise NumericExtractionError(
                f"Cannot extract value at {param_type}={value}: {e}"
            ) from e
            
        except Exception as e:
            logger.warning(f"Extraction error for {param_key}: {e}")
            extracted["values"][param_key] = {
                "x_requested": value,
                "error": str(e),
            }
    
    return extracted


def text_agent_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """Lightweight text QA over sections table (vector search only for now)."""
    query = state['user_query']['question']
    paper_id = state['user_query'].get('paper_id')

    db = DatabaseManager()
    sections = []
    if os.getenv("HEP_COPILOT_DISABLE_EMBEDDINGS", "0") != "1":
        try:
            embed = get_embedding_model()
            q_vec = embed.embed(query)
            sections = db.vector_search_sections(q_vec, top_k=4, paper_id=paper_id)
        except Exception as e:
            logger.warning(f"Vector search unavailable; falling back to BM25: {e}")

    if not sections:
        sections = db.bm25_search_sections(query, top_k=4, paper_id=paper_id)

    ctx = "\n\n".join(
        [f"[Section {s.get('section_id')}] {s.get('title','')}\n{s.get('content','')[:1200]}" for s in sections]
    )

    prompt = f"""You are a particle physics co-scientist. 
    Answer the user's question using ONLY the provided particle physicspaper sections.

USER QUESTION:
{query}

RELEVANT SECTIONS:
{ctx or '(no sections found)'}

REQUIREMENTS:
- If the answer is not present in the sections, say so clearly.
- Be technical but concise.
- Do not invent numbers.

Answer:"""

    ollama = get_ollama_client()
    try:
        resp = ollama.generate(model='llama3.2', prompt=prompt, options={'temperature': 0.2})
        answer = resp.get('response', '') if isinstance(resp, dict) else str(resp)
        response: AgentResponse = {
            'agent_name': 'text_agent',
            'answer': answer.strip(),
            'sources': [{'section_id': s.get('section_id'), 'title': s.get('title')} for s in sections],
            'claims': [],  # TODO: Extract claims from text
            'confidence': 0.6 if sections else 0.2,
            'metadata': {'retrieved_sections': len(sections)},
        }
    except Exception as e:
        logger.error(f"text_agent_node error: {e}")
        response = {
            'agent_name': 'text_agent',
            'answer': f'Error: {str(e)}',
            'sources': [],
            'claims': [],
            'confidence': 0.0,
            'metadata': {'error': str(e)},
        }

    state['text_agent_response'] = response
    return state


def figure_agent_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """
    Figure/graph agent node with plot generation capability.
    
    This node:
    1. Retrieves relevant figures via hybrid search
    2. If physics_intent requires plot generation, generates an interactive plot
    3. Extracts numeric values if needed
    4. Generates a physics-aware answer grounded in the figure
    """
    query = state['user_query']['question']
    paper_id = state['user_query'].get('paper_id')
    physics_intent = state.get('physics_intent')

    # Default behavior: for figure questions, attempt vision first.
    if os.getenv('HEP_COPILOT_ENABLE_VISION') is None:
        os.environ['HEP_COPILOT_ENABLE_VISION'] = '1'

    # Optional JIT ingestion: if the paper is linked to a HEPData record,
    # and we haven't ingested any HEPData figures yet, ingest then retry.
    if paper_id:
        try:
            db = DatabaseManager()
            mapping = db.get_paper_hepdata_mapping(paper_id)
            if mapping and mapping.get('hepdata_record_id'):
                if db.count_hepdata_figures(paper_id) == 0:
                    from data_sources.hepdata_ingest import ingest_hepdata_record
                    ingest_hepdata_record(
                        record_id=mapping['hepdata_record_id'],
                        version=int(mapping.get('hepdata_version') or 1),
                        paper_id=paper_id,
                    )
        except Exception as e:
            logger.warning(f"HEPData JIT ingest skipped: {e}")

    generated_plot_path = None
    extracted_values = None
    plot_error = None  # Track plot generation error for hard stop
    observable_rejection_reasons: List[str] = []  # Track observable guard rejections

    try:
        from agents.graph_agent import get_graph_agent
        agent = get_graph_agent()
        
        retrieval_start = time.time()
        # search_figures now returns (figures, rejection_reasons) tuple
        figures, observable_rejection_reasons = agent.search_figures(query, top_k=3, paper_id=paper_id)
        retrieval_ms = (time.time() - retrieval_start) * 1000
        
        # Log retrieval result (including observable guard rejections)
        trace_id = state.get('trace_id', 'unknown')
        log_retrieval_result(
            trace_id=trace_id,
            query=query,
            retrieval_type="hybrid_figure_search",
            results_count=len(figures) if figures else 0,
            top_results=[
                {"figure_id": f.get("figure_id"), "caption": (f.get("caption") or "")[:100]}
                for f in (figures or [])[:3]
            ],
            scores=[f.get("score", 0) for f in (figures or [])[:5]],
            duration_ms=retrieval_ms,
            filters_applied={"paper_id": paper_id} if paper_id else None,
            observable_rejections=observable_rejection_reasons if observable_rejection_reasons else None,
        )
        
        # ─────────────────────────────────────────────────────────────────
        # HARD STOP: Observable guard rejected ALL figures
        # ─────────────────────────────────────────────────────────────────
        if observable_rejection_reasons and not figures:
            logger.error(f"🛑 Observable guard HARD STOP: No consistent figures found")
            response: AgentResponse = {
                'agent_name': 'figure_agent',
                'answer': (
                    f"⚠️ **Physics Consistency Error:** The retrieved figures do not match the physics observable "
                    f"in your question.\n\n"
                    f"**Rejection reasons:**\n" + 
                    "\n".join(f"- {r}" for r in observable_rejection_reasons[:3]) +
                    "\n\n**Suggestion:** Please verify that the paper contains data about the specific particle/process "
                    f"you're asking about, or rephrase your question."
                ),
                'sources': [],
                'claims': [],
                'confidence': 0.0,
                'metadata': {
                    'observable_guard_rejection': True,
                    'rejection_reasons': observable_rejection_reasons,
                    'hard_stop': True,
                    'hard_stop_reason': 'observable_mismatch',
                }
            }
            state['figure_agent_response'] = response
            return state
        
        # ─────────────────────────────────────────────────────────────────
        # Determine if plot generation is REQUIRED (hard stop if fails)
        # ─────────────────────────────────────────────────────────────────
        requires_plot = False
        if physics_intent:
            evidence = physics_intent.get('evidence', {})
            requires_plot = evidence.get('requires_plot_generation', False)
        
        # Also check if this is inherently a graph question
        if not requires_plot and physics_intent:
            observable = physics_intent.get('observable', '')
            if observable in ('limit_1d', 'limit_2d', 'exclusion', 'efficiency', 'acceptance'):
                requires_plot = True
        
        if figures and requires_plot:
            # Generate plot from best figure
            best_figure = figures[0]
            figure_id = best_figure.get('figure_id')
            
            if figure_id:
                try:
                    from utils.hepdata_plotter import load_bins_wide_dataframe, plot_hepdata_table
                    from utils.figure_classifier import classify_figure_type
                    from utils.plot_factory import plot_from_bins_dataframe
                    from pathlib import Path
                    import hashlib
                    
                    db = DatabaseManager()
                    
                    # Get figure metadata
                    fig_rows = db.execute_query(
                        "SELECT caption, observable, y_variables, metadata FROM hep_figures WHERE figure_id = %s",
                        (figure_id,)
                    )
                    
                    if fig_rows:
                        # Normalize DB row (handles both dict and tuple formats)
                        fig_meta = _normalize_db_row(
                            fig_rows[0], 
                            ['caption', 'observable', 'y_variables', 'metadata']
                        )
                        df = load_bins_wide_dataframe(db, figure_id)
                        
                        columns = [c for c in df.columns if c != "_x_mid"]
                        figure_type = classify_figure_type(
                            caption=str(fig_meta.get('caption') or ''),
                            observable=str(fig_meta.get('observable') or ''),
                            columns=[str(c) for c in columns],
                            tags=[],
                        )
                        
                        title = fig_meta.get('caption') or fig_meta.get('observable') or f"Figure {figure_id}"
                        
                        # [POLISH] Smart Label Overrides
                        # 1. X-Label: Use Observable (e.g. "Gluino Mass [GeV]") from metadata instead of "_x_mid"
                        x_override = fig_meta.get('observable')
                        
                        # 2. Y-Label: Use first Y-variable (e.g. "Cross Section [pb]") from metadata
                        y_override = None
                        y_vars = fig_meta.get('y_variables')
                        if y_vars and isinstance(y_vars, list) and len(y_vars) > 0:
                            y_override = str(y_vars[0])
                        
                        # Determine y_log based on figure type
                        use_log_y = figure_type in (
                            'limit_1d_band', 'limit_1d_lines', 'limit_1d_observed_only',
                            'theory_xsec', 'exclusion_2d'
                        )
                        
                        fig, pres = plot_from_bins_dataframe(
                            df,
                            title=title[:200],  # Truncate long titles
                            figure_type=figure_type,
                            y_log=use_log_y,
                            x_label_override=x_override,
                            y_label_override=y_override,
                        )
                        
                        # Save to outputs/plots/
                        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
                        out_path = Path("outputs/plots") / f"fig_{figure_id}_{query_hash}.html"
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        fig.write_html(str(out_path), include_plotlyjs="cdn")
                        
                        generated_plot_path = str(out_path)
                        logger.info(f"✅ Generated plot: {generated_plot_path}")
                        
                        # Log successful plot generation
                        log_plot_generation(
                            trace_id=trace_id,
                            figure_id=figure_id,
                            plot_type=figure_type,
                            band_mode=pres.band_mode.value if hasattr(pres, 'band_mode') else None,
                            has_1sigma=getattr(pres, 'has_1sigma', False),
                            has_2sigma=getattr(pres, 'has_2sigma', False),
                            output_path=generated_plot_path,
                            success=True,
                        )
                        
                        # ─────────────────────────────────────────────────────
                        # Numeric extraction if required (with extrapolation guard)
                        # ─────────────────────────────────────────────────────
                        if physics_intent and physics_intent.get('evidence', {}).get('requires_numeric_extraction'):
                            target_params = physics_intent.get('target_parameters', [])
                            try:
                                extracted_values = _extract_values_from_dataframe(
                                    df, target_params, pres,
                                    allow_extrapolation=False,  # Hard stop for out-of-range
                                )
                            except NumericExtractionError as extraction_err:
                                # HARD STOP: Can't provide numeric answer outside data range
                                plot_error = f"Numeric extraction failed: {extraction_err}"
                                logger.error(f"🛑 Extraction hard stop: {extraction_err}")
                    else:
                        plot_error = f"No metadata found for figure_id={figure_id}"
                        
                except NumericExtractionError as extraction_err:
                    plot_error = f"Numeric extraction out of range: {extraction_err}"
                    logger.error(f"🛑 Extraction hard stop: {extraction_err}")
                    log_plot_generation(
                        trace_id=trace_id,
                        figure_id=figure_id,
                        plot_type="unknown",
                        success=False,
                        error=str(extraction_err),
                    )
                except Exception as plot_err:
                    plot_error = str(plot_err)
                    logger.warning(f"Plot generation failed: {plot_err}")
                    log_plot_generation(
                        trace_id=trace_id,
                        figure_id=figure_id if figure_id else 0,
                        plot_type="unknown",
                        success=False,
                        error=str(plot_err),
                    )
            else:
                plot_error = "No figure_id available for plot generation"
        elif requires_plot and not figures:
            plot_error = "No figures retrieved, cannot generate required plot"
        
        # ─────────────────────────────────────────────────────────────────
        # HARD STOP: If plot was required but not generated, fail explicitly
        # OR if numeric extraction was required but failed (out-of-range)
        # ─────────────────────────────────────────────────────────────────
        requires_extraction = (
            physics_intent and 
            physics_intent.get('evidence', {}).get('requires_numeric_extraction')
        )
        extraction_failed = requires_extraction and not extracted_values and plot_error
        
        if (requires_plot and not generated_plot_path) or extraction_failed:
            hard_stop_reason = 'extraction_out_of_range' if extraction_failed else 'plot_required_but_not_generated'
            logger.error(f"🛑 HARD STOP: {hard_stop_reason}. Reason: {plot_error}")
            response: AgentResponse = {
                'agent_name': 'figure_agent',
                'answer': (
                    f"❌ **Cannot provide answer:** This question requires numeric extraction from figures, "
                    f"but extraction failed.\n\n"
                    f"**Reason:** {plot_error or 'Unknown error'}\n\n"
                    f"**What you can do:**\n"
                    f"- Check the mass range covered by the data\n"
                    f"- Specify a value within the data range\n"
                    f"- Rephrase the question with different parameters"
                ),
                'sources': [
                    {
                        'figure_id': f.get('figure_id'),
                        'figure_number': f.get('figure_number'),
                        'caption': f.get('caption'),
                    }
                    for f in (figures or [])
                ],
                'claims': [],
                'confidence': 0.0,  # ZERO confidence = hard stop
                'metadata': {
                    'hard_stop': True,
                    'hard_stop_reason': hard_stop_reason,
                    'plot_error': plot_error,
                    'retrieved_figures': len(figures) if figures else 0,
                    'plot_generated': generated_plot_path is not None,
                },
            }
            state['figure_agent_response'] = response
            state['generated_plot_path'] = generated_plot_path  # Still keep the plot path
            state['extracted_values'] = None
            return state
        
        # Normal case: Generate answer (include plot info if generated)
        # answer_figure_question now returns a dict with 'answer' and 'claims'
        ans_res = agent.answer_figure_question(query, figures, include_bin_data=True)
        answer = ans_res.get('answer', '')
        # Convert raw dict claims to Claim objects
        raw_claims = ans_res.get('claims', [])
        
        claims_objs = []
        for rc in raw_claims:
            claims_objs.append({
                'statement': rc.get('statement', ''),
                'evidence': [
                    {
                        'source_type': 'figure',
                        'source_id': rc.get('figure_id'),
                        'content': rc.get('evidence_content', ''),
                        'confidence': rc.get('confidence', 0.8),
                        'metadata': {}
                    }
                ],
                'is_numeric': rc.get('is_numeric', False),
                'is_limit': rc.get('is_limit', False),
                'cited_paper_ids': [figures[0].get('paper_id')] if figures else [],
                'verification_status': 'unverified'
            })

        if generated_plot_path:
            answer = f"📊 **Interactive plot generated:** `{generated_plot_path}`\n\n{answer}"
            if extracted_values:
                answer += f"\n\n**Extracted values:** {extracted_values}"
        
        response: AgentResponse = {
            'agent_name': 'figure_agent',
            'answer': answer,
            'sources': [
                {
                    'figure_id': f.get('figure_id'),
                    'figure_number': f.get('figure_number'),
                    'caption': f.get('caption'),
                    'graphics_path': f.get('graphics_path'),
                    'source': (f.get('metadata') or {}).get('source') if isinstance(f.get('metadata'), dict) else None,
                    'retrieval_mode': f.get('retrieval_mode'),
                    'rrf_score': f.get('rrf_score'),
                    'generated_plot': generated_plot_path if f == figures[0] else None,
                }
                for f in figures
            ],
            'claims': claims_objs, # Populated from answer_figure_question
            'confidence': 0.8 if (figures and generated_plot_path) else (0.7 if figures else 0.2),
            'metadata': {
                'retrieved_figures': len(figures),
                'plot_generated': generated_plot_path is not None,
                'values_extracted': extracted_values is not None,
                'hard_stop': False,
            },
        }
        
        # Update state with generated artifacts
        state['generated_plot_path'] = generated_plot_path
        state['extracted_values'] = extracted_values
        
    except Exception as e:
        logger.error(f"figure_agent_node error: {e}")
        response = {
            'agent_name': 'figure_agent',
            'answer': f'Error: {str(e)}',
            'sources': [],
            'claims': [],
            'confidence': 0.0,
            'metadata': {'error': str(e)},
        }

    state['figure_agent_response'] = response
    return state


def equation_agent_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """Equation agent (minimal placeholder).

In this codebase, equation extraction is not fully wired yet.
We fall back to the TerminologistAgent to explain any LaTeX-like snippet in the question.
"""
    query = state['user_query']['question']
    try:
        from agents.terminologist_agent import terminologist_agent
        # Heuristic: explain the most equation-like substring
        term = query.strip()[:200]
        explanation = terminologist_agent.explain_term(term=term, context=query)
        response: AgentResponse = {
            'agent_name': 'equation_agent',
            'answer': explanation.get('explanation', ''),
            'sources': [{'term': explanation.get('term'), 'natural_form': explanation.get('natural_form')}],
            'claims': [],
            'confidence': 0.4,
            'metadata': {'fallback': 'terminologist_agent'},
        }
    except Exception as e:
        logger.error(f"equation_agent_node error: {e}")
        response = {
            'agent_name': 'equation_agent',
            'answer': f'Error: {str(e)}',
            'sources': [],
            'claims': [],
            'confidence': 0.0,
            'metadata': {'error': str(e)},
        }

    state['equation_agent_response'] = response
    return state


def terminologist_agent_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """Terminologist agent node: explain a term or notation in context."""
    query = state['user_query']['question']
    term = state['user_query'].get('term')
    context = state['user_query'].get('context')

    if not term:
        import re

        # Prefer explicit LaTeX commands or inline-math
        m = re.search(r"(\\[A-Za-z]+\b)", query)
        if m:
            term = m.group(1)
        else:
            m = re.search(r"\$([^$]{1,120})\$", query)
            term = m.group(1) if m else query.strip()[:120]

    if not context:
        context = query

    try:
        from agents.terminologist_agent import terminologist_agent
        explanation = terminologist_agent.explain_term(term=term, context=context)
        response: AgentResponse = {
            'agent_name': 'terminologist_agent',
            'answer': explanation.get('explanation', '') or '',
            'sources': [{'term': explanation.get('term'), 'natural_form': explanation.get('natural_form')}],
            'confidence': 0.6,
            'metadata': {
                'term': explanation.get('term'),
                'natural_form': explanation.get('natural_form'),
                'pronunciation': explanation.get('pronunciation'),
                'usecase': explanation.get('usecase'),
            },
            'claims': [],
        }
    except Exception as e:
        logger.error(f"terminologist_agent_node error: {e}")
        response = {
            'agent_name': 'terminologist_agent',
            'answer': f'Error: {str(e)}',
            'sources': [],
            'claims': [],
            'confidence': 0.0,
            'metadata': {'error': str(e)},
        }

    state['terminologist_agent_response'] = response
    return state


def table_agent_node(state: HEPCoPilotState) -> HEPCoPilotState:
    """Table agent node (uses hep_tables + table_rows)."""
    query = state['user_query']['question']
    paper_id = state['user_query'].get('paper_id')
    table_id = state['user_query'].get('table_id')

    db = DatabaseManager()

    def _rows_as_lists(header: List[str], row_dicts: List[Dict[str, Any]]) -> List[List[str]]:
        out: List[List[str]] = []
        for r in row_dicts:
            out.append([str((r or {}).get(h, "")) for h in header])
        return out

    try:
        if table_id is not None:
            tables = db.execute_query(
                """
                SELECT table_id, paper_id, table_number, caption, label, context, header
                FROM hep_tables
                WHERE table_id = %s
                """,
                (table_id,),
            )
        else:
            tables = db.search_tables(query, paper_id=paper_id, limit=3)

        if not tables:
            tables = db.get_tables(paper_id=paper_id, limit=3)

        retrieved_tables: List[Dict[str, Any]] = []
        for t in tables:
            t_id = t.get('table_id')
            header = t.get('header') or []
            if not isinstance(header, list):
                header = []
            row_dicts = db.get_table_rows(int(t_id), limit=60) if t_id is not None else []
            # Fallback header from keys
            if not header and row_dicts:
                header = list((row_dicts[0] or {}).keys())
            retrieved_tables.append(
                {
                    'table_id': t_id,
                    'table_number': t.get('table_number'),
                    'caption': t.get('caption'),
                    'label': t.get('label'),
                    'header': header,
                    'rows': _rows_as_lists(header, row_dicts) if header else [],
                }
            )

        from agents.table_agent import get_table_agent

        agent = get_table_agent()
        answer = agent.answer_table_question(query, retrieved_tables)
        response: AgentResponse = {
            'agent_name': 'table_agent',
            'answer': answer,
            'sources': [
                {
                    'table_id': t.get('table_id'),
                    'table_number': t.get('table_number'),
                    'caption': t.get('caption'),
                    'label': t.get('label'),
                }
                for t in retrieved_tables
            ],
            'claims': [],  # TODO: extract table claims
            'confidence': 0.7 if retrieved_tables else 0.2,
            'metadata': {'retrieved_tables': len(retrieved_tables)},
        }
    except Exception as e:
        logger.error(f"table_agent_node error: {e}")
        response = {
            'agent_name': 'table_agent',
            'answer': f'Error: {str(e)}',
            'sources': [],
            'claims': [],
            'confidence': 0.0,
            'metadata': {'error': str(e)},
        }

    state['table_agent_response'] = response
    return state
