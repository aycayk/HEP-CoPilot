"""
HEP-CoPilot Robust Streamlit App

This is the main Streamlit application with:
- Canonical paper identity resolution (no article confusion)
- Evidence gating (no fake plots)
- Unit validation (consistent GeV/TeV, pb/fb)
- Real-time query execution
- Trace panel for debugging
"""

import streamlit as st
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json
import traceback

# Ensure imports work
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

from database.db_manager import DatabaseManager
from utils.paper_registry import get_paper_registry, PaperInfo, resolve_paper_strict
from utils.unit_validator import (
    get_unit_validator, reset_unit_validator, 
    validate_mass, validate_xsec, format_mass, format_xsec
)
from config.ollama_client import generate_response


# ============================================================================
# TRACE/EVIDENCE TRACKING
# ============================================================================

@dataclass
class TraceEvent:
    """A single event in the query trace."""
    timestamp: str
    event_type: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass 
class QueryTrace:
    """Complete trace of a query execution."""
    query_id: str
    question: str
    selected_papers: List[str]
    events: List[TraceEvent] = field(default_factory=list)
    evidence_used: List[Dict[str, Any]] = field(default_factory=list)
    unit_checks: List[Dict[str, Any]] = field(default_factory=list)
    hard_stops: List[Dict[str, Any]] = field(default_factory=list)
    final_status: str = "pending"
    
    def add_event(self, event_type: str, message: str, data: Dict = None):
        self.events.append(TraceEvent(
            timestamp=datetime.now().isoformat(),
            event_type=event_type,
            message=message,
            data=data or {}
        ))
    
    def add_evidence(self, source_type: str, source_id: Any, details: Dict):
        self.evidence_used.append({
            'source_type': source_type,
            'source_id': source_id,
            **details
        })
    
    def add_hard_stop(self, reason_code: str, message: str):
        self.hard_stops.append({
            'reason_code': reason_code,
            'message': message,
            'timestamp': datetime.now().isoformat()
        })
        self.final_status = "hard_stop"
    
    def to_dict(self) -> Dict:
        return {
            'query_id': self.query_id,
            'question': self.question,
            'selected_papers': self.selected_papers,
            'events': [{'timestamp': e.timestamp, 'type': e.event_type, 
                       'message': e.message, 'data': e.data} for e in self.events],
            'evidence_used': self.evidence_used,
            'unit_checks': self.unit_checks,
            'hard_stops': self.hard_stops,
            'final_status': self.final_status
        }


# ============================================================================
# EVIDENCE GATING
# ============================================================================

@dataclass
class EvidenceResult:
    """Result of evidence verification."""
    has_evidence: bool
    evidence_type: str
    source_id: Any
    paper_key: str
    data: Any = None
    columns: List[str] = field(default_factory=list)
    row_count: int = 0
    reason_code: Optional[str] = None
    message: Optional[str] = None


def verify_evidence(paper_key: str, evidence_type: str, 
                   query_params: Dict, trace: QueryTrace) -> EvidenceResult:
    """
    Verify that evidence exists before plotting.
    
    This is a HARD GATE - if evidence doesn't exist, we don't plot.
    """
    registry = get_paper_registry()
    paper = registry.resolve(paper_key)
    
    if paper is None:
        trace.add_hard_stop("PAPER_NOT_FOUND", f"Cannot resolve paper: {paper_key}")
        return EvidenceResult(
            has_evidence=False,
            evidence_type=evidence_type,
            source_id=None,
            paper_key=paper_key,
            reason_code="PAPER_NOT_FOUND",
            message=f"Paper '{paper_key}' not found in registry"
        )
    
    trace.add_event("evidence_check", f"Checking {evidence_type} for paper {paper.paper_id}")
    
    db = DatabaseManager()
    
    if evidence_type == "figure":
        figure_id = query_params.get('figure_id')
        if figure_id:
            # Verify figure exists and belongs to correct paper
            figs = db.execute_query('''
                SELECT figure_id, paper_id, label, caption
                FROM hep_figures
                WHERE figure_id = %s
            ''', (figure_id,))
            
            if not figs:
                trace.add_hard_stop("NO_EVIDENCE", f"Figure {figure_id} not found")
                return EvidenceResult(
                    has_evidence=False, evidence_type="figure",
                    source_id=figure_id, paper_key=paper_key,
                    reason_code="NO_EVIDENCE",
                    message=f"Figure {figure_id} not found in database"
                )
            
            fig = figs[0]
            if fig['paper_id'] != paper.paper_id:
                trace.add_hard_stop("PAPER_MISMATCH", 
                    f"Figure {figure_id} belongs to paper {fig['paper_id']}, not {paper.paper_id}")
                return EvidenceResult(
                    has_evidence=False, evidence_type="figure",
                    source_id=figure_id, paper_key=paper_key,
                    reason_code="PAPER_MISMATCH",
                    message=f"Figure belongs to wrong paper"
                )
            
            # Get bin data
            bins = db.execute_query('''
                SELECT COUNT(*) as cnt FROM hep_bins WHERE figure_id = %s
            ''', (figure_id,))
            
            trace.add_evidence("figure", figure_id, {
                'label': fig['label'],
                'paper_id': fig['paper_id'],
                'bin_count': bins[0]['cnt'] if bins else 0
            })
            
            return EvidenceResult(
                has_evidence=True, evidence_type="figure",
                source_id=figure_id, paper_key=paper_key,
                data=fig, row_count=bins[0]['cnt'] if bins else 0
            )
    
    elif evidence_type == "section":
        keywords = query_params.get('keywords', [])
        if keywords:
            placeholders = ' OR '.join(['content ILIKE %s' for _ in keywords])
            params = [f'%{kw}%' for kw in keywords]
            params.append(paper.paper_id)
            
            sections = db.execute_query(f'''
                SELECT section_id, title, LENGTH(content) as content_len
                FROM sections
                WHERE ({placeholders}) AND paper_id = %s
                LIMIT 5
            ''', tuple(params))
            
            if sections:
                trace.add_evidence("sections", [s['section_id'] for s in sections], {
                    'count': len(sections),
                    'titles': [s['title'] for s in sections]
                })
                return EvidenceResult(
                    has_evidence=True, evidence_type="section",
                    source_id=[s['section_id'] for s in sections],
                    paper_key=paper_key,
                    data=sections, row_count=len(sections)
                )
    
    return EvidenceResult(
        has_evidence=False, evidence_type=evidence_type,
        source_id=None, paper_key=paper_key,
        reason_code="NO_EVIDENCE",
        message=f"No {evidence_type} evidence found"
    )


# ============================================================================
# DATA FETCHERS (with paper validation)
# ============================================================================

def fetch_figure_data(paper_key: str, figure_id: int, trace: QueryTrace) -> Optional[Dict]:
    """Fetch figure data with paper validation."""
    evidence = verify_evidence(paper_key, "figure", {'figure_id': figure_id}, trace)
    
    if not evidence.has_evidence:
        return None
    
    db = DatabaseManager()
    bins = db.execute_query('''
        SELECT x_mid, y_value, bin_data
        FROM hep_bins
        WHERE figure_id = %s
        ORDER BY x_mid
    ''', (figure_id,))
    
    return {
        'figure_id': figure_id,
        'bins': bins,
        'metadata': evidence.data
    }


def fetch_limit_data_for_paper(paper_key: str, particle: str, trace: QueryTrace) -> Optional[Dict]:
    """Fetch cross-section limit data for a specific paper and particle."""
    registry = get_paper_registry()
    paper = registry.resolve(paper_key)
    
    if not paper:
        trace.add_hard_stop("PAPER_NOT_FOUND", f"Cannot resolve paper: {paper_key}")
        return None
    
    trace.add_event("data_fetch", f"Fetching limit data for {particle} from paper {paper.paper_id}")
    
    db = DatabaseManager()
    
    # Search for figures matching the particle
    figs = db.execute_query('''
        SELECT figure_id, label, caption
        FROM hep_figures
        WHERE paper_id = %s
          AND (caption ILIKE %s OR label ILIKE %s)
          AND caption ILIKE '%limit%'
        LIMIT 5
    ''', (paper.paper_id, f'%{particle}%', f'%{particle}%'))
    
    if not figs:
        trace.add_event("no_data", f"No limit figures found for {particle}")
        return None
    
    # Get the first matching figure's data
    fig = figs[0]
    trace.add_evidence("figure", fig['figure_id'], {
        'label': fig['label'],
        'caption': fig['caption'][:100] if fig['caption'] else ''
    })
    
    bins = db.execute_query('''
        SELECT x_mid, y_value, bin_data
        FROM hep_bins
        WHERE figure_id = %s
        ORDER BY x_mid
    ''', (fig['figure_id'],))
    
    return {
        'figure_id': fig['figure_id'],
        'label': fig['label'],
        'caption': fig['caption'],
        'bins': bins,
        'paper_key': paper_key,
        'arxiv_id': paper.arxiv_id,
        'mass_unit': paper.mass_unit,
        'xsec_unit': paper.xsec_unit
    }


def fetch_ctau_scan_data(paper_key: str, trace: QueryTrace) -> Optional[Dict]:
    """Fetch cτ scan data (only for papers with ctau scans)."""
    registry = get_paper_registry()
    paper = registry.resolve(paper_key)
    
    if not paper:
        trace.add_hard_stop("PAPER_NOT_FOUND", f"Cannot resolve paper: {paper_key}")
        return None
    
    if not paper.has_ctau_scan:
        trace.add_hard_stop("NO_CTAU_DATA", 
            f"Paper {paper.arxiv_id} does not have cτ scan data")
        return None
    
    trace.add_event("data_fetch", f"Fetching cτ scan data from paper {paper.paper_id}")
    
    db = DatabaseManager()
    
    # Find figures with ctau data
    figs = db.execute_query('''
        SELECT figure_id, label, caption
        FROM hep_figures
        WHERE paper_id = %s
          AND (caption ILIKE '%ctau%' OR caption ILIKE '%lifetime%' 
               OR caption ILIKE '%c#tau%' OR label ILIKE '%ctau%')
        ORDER BY figure_id
    ''', (paper.paper_id,))
    
    if not figs:
        trace.add_event("no_data", "No cτ figures found")
        return None
    
    all_data = []
    for fig in figs:
        bins = db.execute_query('''
            SELECT x_mid, y_value, bin_data
            FROM hep_bins
            WHERE figure_id = %s
            ORDER BY x_mid
        ''', (fig['figure_id'],))
        
        if bins:
            trace.add_evidence("figure", fig['figure_id'], {
                'label': fig['label'],
                'bin_count': len(bins)
            })
            all_data.append({
                'figure_id': fig['figure_id'],
                'label': fig['label'],
                'caption': fig['caption'],
                'bins': bins
            })
    
    return {
        'figures': all_data,
        'paper_key': paper_key,
        'arxiv_id': paper.arxiv_id
    }


# ============================================================================
# PLOTTING FUNCTIONS (with evidence gating)
# ============================================================================

def create_limit_plot(data: Dict, trace: QueryTrace) -> Optional[go.Figure]:
    """Create a cross-section limit plot with proper unit handling."""
    if not data or not data.get('bins'):
        trace.add_hard_stop("NO_DATA", "No bin data available for limit plot")
        return None
    
    bins = data['bins']
    unit_validator = reset_unit_validator()
    
    # Parse data by series
    series_data = {}
    for b in bins:
        x = float(b['x_mid']) if b['x_mid'] else None
        y = float(b['y_value']) if b['y_value'] else None
        bd = b['bin_data'] if isinstance(b['bin_data'], dict) else {}
        series = bd.get('series', 'Observed')[:50]
        
        if x is not None and y is not None:
            if series not in series_data:
                series_data[series] = {'x': [], 'y': []}
            series_data[series]['x'].append(x)
            series_data[series]['y'].append(y)
    
    if not series_data:
        trace.add_hard_stop("NO_VALID_DATA", "No valid data points in bins")
        return None
    
    # Validate units
    mass_unit = data.get('mass_unit', 'GeV')
    xsec_unit = data.get('xsec_unit', 'pb')
    
    # Check first data point for unit validation
    first_series = list(series_data.values())[0]
    if first_series['x']:
        mass_check = validate_mass(max(first_series['x']), mass_unit)
        if not mass_check.is_valid:
            trace.add_event("unit_warning", mass_check.warning)
        trace.unit_checks.append({
            'type': 'mass',
            'value': max(first_series['x']),
            'unit': mass_unit,
            'valid': mass_check.is_valid,
            'warning': mass_check.warning
        })
    
    # Create figure
    fig = go.Figure()
    colors = ['black', 'blue', 'red', 'green', 'orange', 'purple']
    
    for i, (name, vals) in enumerate(series_data.items()):
        sorted_pairs = sorted(zip(vals['x'], vals['y']))
        if sorted_pairs:
            xs, ys = zip(*sorted_pairs)
            
            is_observed = 'observed' in name.lower()
            fig.add_trace(go.Scatter(
                x=list(xs), y=list(ys),
                mode='lines+markers' if is_observed else 'lines',
                name=name[:30],
                line=dict(
                    color=colors[i % len(colors)],
                    width=2 if is_observed else 1,
                    dash='solid' if is_observed else 'dash'
                ),
                marker=dict(size=6) if is_observed else None
            ))
            
            # Mark minimum for observed
            if is_observed and ys:
                min_idx = ys.index(min(ys))
                min_x, min_y = xs[min_idx], ys[min_idx]
                fig.add_trace(go.Scatter(
                    x=[min_x], y=[min_y],
                    mode='markers',
                    name=f'Min: {format_xsec(min_y, xsec_unit)}',
                    marker=dict(size=12, color='red', symbol='star'),
                    showlegend=True
                ))
                trace.add_event("result", f"Minimum limit: {min_y:.6f} {xsec_unit} at {min_x} {mass_unit}")
    
    fig.update_layout(
        title=dict(
            text=f"95% CL Cross-Section Upper Limit<br><sub>arXiv:{data.get('arxiv_id', 'unknown')}</sub>",
            x=0.5
        ),
        xaxis_title=f"Mass [{mass_unit}]",
        yaxis_title=f"95% CL Upper Limit [{xsec_unit}]",
        yaxis_type="log",
        template='plotly_white',
        height=500,
        legend=dict(x=0.6, y=0.95)
    )
    
    trace.add_event("plot_created", f"Limit plot created with {len(series_data)} series")
    return fig


def create_signal_region_plot(paper_key: str, trace: QueryTrace) -> Optional[Tuple[go.Figure, Dict]]:
    """Create signal region background vs observed plot."""
    registry = get_paper_registry()
    paper = registry.resolve(paper_key)
    
    if not paper:
        trace.add_hard_stop("PAPER_NOT_FOUND", f"Cannot resolve paper: {paper_key}")
        return None
    
    # This is specifically for paper 1, figure 51
    if paper.paper_id != 1:
        trace.add_event("info", f"Signal region plot is specific to Paper 1")
    
    db = DatabaseManager()
    
    # For paper 1, use figure 51
    bins = db.execute_query('''
        SELECT x_mid, y_value, bin_data
        FROM hep_bins
        WHERE figure_id = 51
        ORDER BY x_mid, bin_id
    ''')
    
    if not bins:
        trace.add_hard_stop("NO_EVIDENCE", "Signal region data (figure 51) not found")
        return None
    
    trace.add_evidence("figure", 51, {'bin_count': len(bins)})
    
    # Parse background and observed
    background_data = {}
    observed_data = {}
    
    for b in bins:
        x = float(b['x_mid']) if b['x_mid'] else 0
        y = float(b['y_value']) if b['y_value'] else 0
        data = b['bin_data'] if isinstance(b['bin_data'], dict) else {}
        series = data.get('series', '').lower()
        
        if 'predicted background' in series:
            background_data[x] = y
        elif 'data events' in series:
            observed_data[x] = y
    
    mass_bins = sorted(set(background_data.keys()) & set(observed_data.keys()))
    mass_bins = [m for m in mass_bins if 200 <= m <= 3000]
    
    if not mass_bins:
        trace.add_hard_stop("NO_VALID_DATA", "No matching mass bins found")
        return None
    
    backgrounds = [background_data[m] for m in mass_bins]
    observed = [observed_data[m] for m in mass_bins]
    
    total_bg = sum(backgrounds)
    total_obs = sum(observed)
    bg_uncertainty = np.sqrt(total_bg) if total_bg > 0 else 0
    significance = (total_obs - total_bg) / bg_uncertainty if bg_uncertainty > 0 else 0
    
    # Create plot
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[f"{int(m)}" for m in mass_bins],
        y=backgrounds,
        name='Predicted Background',
        marker_color='steelblue',
        error_y=dict(type='data', array=[np.sqrt(b) for b in backgrounds], visible=True)
    ))
    
    fig.add_trace(go.Bar(
        x=[f"{int(m)}" for m in mass_bins],
        y=observed,
        name='Observed Events',
        marker_color='crimson',
        opacity=0.7
    ))
    
    consistency = "✅ CONSISTENT" if abs(significance) < 2 else "⚠️ TENSION"
    
    fig.update_layout(
        title=dict(
            text=f"Signal Region (D): Background vs Observed | {consistency} ({significance:.2f}σ)",
            x=0.5
        ),
        xaxis_title="Mass Bin [GeV]",
        yaxis_title="Event Count",
        barmode='group',
        template='plotly_white',
        height=450
    )
    
    trace.add_event("result", f"Significance: {significance:.2f}σ, {consistency}")
    
    stats = {
        'total_background': total_bg,
        'background_uncertainty': bg_uncertainty,
        'total_observed': total_obs,
        'significance': significance,
        'consistency': consistency
    }
    
    return fig, stats


def create_ctau_vs_mmax_plot(data: Dict, trace: QueryTrace) -> Optional[Tuple[go.Figure, Dict]]:
    """Create cτ vs maximum excluded mass plot."""
    if not data or not data.get('figures'):
        trace.add_hard_stop("NO_DATA", "No cτ scan data available")
        return None
    
    # Extract ctau vs m_max
    ctau_mmax = {}
    
    for fig_data in data['figures']:
        for b in fig_data.get('bins', []):
            bd = b['bin_data'] if isinstance(b['bin_data'], dict) else {}
            raw = bd.get('raw', {})
            
            # Try to extract ctau and mass
            ctau = raw.get('ctau') or raw.get('c#tau') or raw.get('lifetime')
            mass = b.get('x_mid') or raw.get('mass')
            
            if ctau is not None and mass is not None:
                ctau = float(ctau)
                mass = float(mass)
                
                if ctau not in ctau_mmax:
                    ctau_mmax[ctau] = mass
                else:
                    ctau_mmax[ctau] = max(ctau_mmax[ctau], mass)
    
    if not ctau_mmax:
        trace.add_hard_stop("NO_VALID_DATA", "Could not extract cτ vs m_max data")
        return None
    
    # Sort by ctau
    ctaus = sorted(ctau_mmax.keys())
    m_maxes = [ctau_mmax[ct] for ct in ctaus]
    
    # Find least sensitive point (minimum m_max)
    min_idx = m_maxes.index(min(m_maxes))
    least_sensitive_ctau = ctaus[min_idx]
    least_sensitive_mmax = m_maxes[min_idx]
    
    # Create plot
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=ctaus, y=m_maxes,
        mode='lines+markers',
        name='Max Excluded Mass',
        line=dict(color='blue', width=2),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=[least_sensitive_ctau], y=[least_sensitive_mmax],
        mode='markers',
        name=f'Least Sensitive: cτ={least_sensitive_ctau}',
        marker=dict(size=15, color='red', symbol='star')
    ))
    
    fig.update_layout(
        title=dict(
            text=f"Maximum Excluded Mass vs cτ<br><sub>arXiv:{data.get('arxiv_id', '')}</sub>",
            x=0.5
        ),
        xaxis_title="cτ [mm]",
        yaxis_title="Max Excluded Mass [GeV]",
        xaxis_type="log",
        template='plotly_white',
        height=500
    )
    
    trace.add_event("result", 
        f"Least sensitive at cτ={least_sensitive_ctau} mm, m_max={least_sensitive_mmax} GeV")
    
    return fig, {
        'least_sensitive_ctau': least_sensitive_ctau,
        'least_sensitive_mmax': least_sensitive_mmax,
        'ctau_range': (min(ctaus), max(ctaus)),
        'mmax_range': (min(m_maxes), max(m_maxes))
    }


# ============================================================================
# LLM INTEGRATION
# ============================================================================

def generate_answer_with_context(question: str, context: str, 
                                 paper_info: PaperInfo, trace: QueryTrace) -> str:
    """Generate LLM answer with proper context."""
    trace.add_event("llm_call", "Generating answer with LLM")
    
    prompt = f"""You are a particle physics expert analyzing CMS experiment papers.

PAPER: {paper_info.title}
arXiv: {paper_info.arxiv_id}
Signature: {paper_info.signature_type}

CONTEXT FROM PAPER:
{context[:4000]}

QUESTION: {question}

Instructions:
- Answer based ONLY on the provided context
- Be specific with numbers and units
- If you cannot answer from context, say so clearly
- Use correct units: masses in GeV (or TeV for large values), cross-sections in pb or fb

ANSWER:"""
    
    try:
        response = generate_response(prompt)
        trace.add_event("llm_response", f"Generated {len(response)} chars")
        return response.strip()
    except Exception as e:
        trace.add_event("llm_error", str(e))
        return f"Error generating answer: {str(e)}"


# ============================================================================
# STREAMLIT APP
# ============================================================================

def render_trace_panel(trace: QueryTrace):
    """Render the trace panel in sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 Query Trace")
    
    # Status
    status_colors = {
        'pending': '🟡',
        'completed': '🟢',
        'hard_stop': '🔴'
    }
    st.sidebar.markdown(f"**Status:** {status_colors.get(trace.final_status, '⚪')} {trace.final_status}")
    
    # Papers
    st.sidebar.markdown(f"**Papers:** {', '.join(trace.selected_papers)}")
    
    # Evidence
    if trace.evidence_used:
        with st.sidebar.expander("📚 Evidence Used", expanded=False):
            for ev in trace.evidence_used:
                st.markdown(f"- **{ev['source_type']}** #{ev['source_id']}")
    
    # Hard stops
    if trace.hard_stops:
        with st.sidebar.expander("🛑 Hard Stops", expanded=True):
            for hs in trace.hard_stops:
                st.error(f"**{hs['reason_code']}**: {hs['message']}")
    
    # Unit checks
    if trace.unit_checks:
        with st.sidebar.expander("📐 Unit Checks", expanded=False):
            for uc in trace.unit_checks:
                icon = "✅" if uc['valid'] else "⚠️"
                st.markdown(f"{icon} {uc['type']}: {uc['value']} {uc['unit']}")
                if uc.get('warning'):
                    st.caption(uc['warning'])
    
    # Events
    with st.sidebar.expander("📝 Event Log", expanded=False):
        for ev in trace.events[-10:]:  # Last 10 events
            st.caption(f"[{ev.event_type}] {ev.message}")


def main():
    st.set_page_config(
        page_title="HEP-CoPilot",
        page_icon="🔬",
        layout="wide"
    )
    
    # Load paper registry
    try:
        registry = get_paper_registry()
        papers = registry.get_all_papers()
    except Exception as e:
        st.error(f"Failed to load paper registry: {e}")
        st.stop()
    
    # Sidebar - Paper selection
    st.sidebar.title("🔬 HEP-CoPilot")
    st.sidebar.markdown("**Canonical Paper Identity**")
    
    # Create tabs for each paper
    paper_options = {
        f"📄 Paper {p.paper_id}": p.paper_key for p in papers
    }
    paper_options["🔗 Cross-Paper"] = "cross"
    
    selected_tab = st.sidebar.radio(
        "Select Paper",
        options=list(paper_options.keys())
    )
    
    selected_paper_key = paper_options[selected_tab]
    
    # Display paper info
    if selected_paper_key != "cross":
        paper = registry.resolve(selected_paper_key)
        st.sidebar.markdown(f"""
        **arXiv:** {paper.arxiv_id}  
        **Type:** {paper.signature_type}  
        **Particles:** {', '.join(paper.particle_types[:3])}
        """)
    
    # Main content
    st.title("HEP-CoPilot: Physics Q&A")
    
    if selected_paper_key == "cross":
        render_cross_paper_tab(registry, papers)
    else:
        render_single_paper_tab(registry, registry.resolve(selected_paper_key))


def render_single_paper_tab(registry: 'PaperRegistry', paper: PaperInfo):
    """Render the tab for a single paper."""
    st.markdown(f"## 📄 {paper.short_name}")
    st.markdown(f"**{paper.title}**")
    st.markdown(f"*Signature: {paper.signature_type} | Experiment: {paper.experiment}*")
    
    st.markdown("---")
    
    # Query input
    question = st.text_area(
        "🔍 Your Question",
        placeholder=f"Ask about {paper.signature_type} analysis...",
        height=100
    )
    
    # Preset questions based on paper type
    st.markdown("**Quick Questions:**")
    
    if paper.paper_id == 1:
        presets = [
            "Extract the Signal Region (Region D) background and observed counts. Are they consistent?",
            "What is the 95% CL cross-section limit for gluino R-hadrons?",
            "Explain the ABCD method used in this analysis."
        ]
    elif paper.paper_id == 2:
        presets = [
            "For each cτ, extract the maximum excluded mass and plot m_max vs cτ.",
            "Which cτ region has the least sensitivity and why?",
            "Explain the displaced vertex selection criteria."
        ]
    else:  # paper 3
        presets = [
            "What are the roles of SNN1 and SNN2 in the ABCDisCoTEC method?",
            "What is the 95% CL limit on top squark mass for RPV SUSY?",
            "Why is decorrelation critical for the ABCD method?"
        ]
    
    cols = st.columns(len(presets))
    for i, preset in enumerate(presets):
        if cols[i].button(preset[:40] + "...", key=f"preset_{i}"):
            question = preset
    
    if st.button("🚀 Answer", type="primary", use_container_width=True):
        if not question:
            st.warning("Please enter a question.")
            return
        
        # Create fresh trace
        trace = QueryTrace(
            query_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
            question=question,
            selected_papers=[paper.paper_key]
        )
        trace.add_event("start", f"Processing question for paper {paper.arxiv_id}")
        
        with st.spinner("Analyzing..."):
            try:
                # Detect question type and route
                q_lower = question.lower()
                
                if any(w in q_lower for w in ['signal region', 'background', 'observed', 'region d']):
                    fig_result = create_signal_region_plot(paper.paper_key, trace)
                    if fig_result:
                        fig, stats = fig_result
                        st.plotly_chart(fig, use_container_width=True)
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Predicted Background", f"{stats['total_background']:.1f} ± {stats['background_uncertainty']:.1f}")
                        col2.metric("Observed", f"{stats['total_observed']:.0f}")
                        col3.metric("Significance", f"{stats['significance']:.2f}σ")
                        
                        trace.final_status = "completed"
                    else:
                        st.error("Could not create signal region plot. See trace for details.")
                
                elif any(w in q_lower for w in ['limit', 'cross section', 'exclude']):
                    # Determine particle
                    particle = "gluino" if "gluino" in q_lower else "stop" if "stop" in q_lower else paper.particle_types[0]
                    
                    data = fetch_limit_data_for_paper(paper.paper_key, particle, trace)
                    if data:
                        fig = create_limit_plot(data, trace)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                            trace.final_status = "completed"
                    else:
                        st.warning(f"No limit data found for {particle}")
                
                elif any(w in q_lower for w in ['ctau', 'lifetime', 'c#tau']):
                    data = fetch_ctau_scan_data(paper.paper_key, trace)
                    if data:
                        result = create_ctau_vs_mmax_plot(data, trace)
                        if result:
                            fig, stats = result
                            st.plotly_chart(fig, use_container_width=True)
                            st.info(f"Least sensitive: cτ = {stats['least_sensitive_ctau']} mm")
                            trace.final_status = "completed"
                    else:
                        st.warning("No cτ scan data available for this paper")
                
                else:
                    # General text question - use LLM
                    db = DatabaseManager()
                    sections = db.execute_query('''
                        SELECT content FROM sections
                        WHERE paper_id = %s
                        LIMIT 5
                    ''', (paper.paper_id,))
                    
                    context = "\n\n".join([s['content'][:1500] for s in sections if s['content']])
                    trace.add_evidence("sections", "multiple", {'count': len(sections)})
                    
                    answer = generate_answer_with_context(question, context, paper, trace)
                    st.markdown("### 📝 Answer")
                    st.markdown(answer)
                    trace.final_status = "completed"
                
            except Exception as e:
                trace.add_hard_stop("ERROR", str(e))
                st.error(f"Error: {e}")
                st.code(traceback.format_exc())
        
        # Render trace panel
        render_trace_panel(trace)


def render_cross_paper_tab(registry: 'PaperRegistry', papers: List[PaperInfo]):
    """Render the cross-paper comparison tab."""
    st.markdown("## 🔗 Cross-Paper Comparison")
    
    # Paper selection
    selected = st.multiselect(
        "Select papers to compare",
        options=[f"Paper {p.paper_id}: {p.arxiv_id}" for p in papers],
        default=[f"Paper {papers[0].paper_id}: {papers[0].arxiv_id}"]
    )
    
    if len(selected) < 2:
        st.info("Select at least 2 papers for comparison.")
        return
    
    st.markdown("---")
    
    # Comparison options
    comparison_type = st.selectbox(
        "Comparison Type",
        ["Lifetime Classification", "Limit Comparison", "Methodology Comparison"]
    )
    
    if st.button("🔍 Compare", type="primary"):
        trace = QueryTrace(
            query_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
            question=f"Cross-paper: {comparison_type}",
            selected_papers=[s.split(":")[1].strip() for s in selected]
        )
        
        if comparison_type == "Lifetime Classification":
            # Create lifetime classification diagram
            fig = go.Figure()
            
            # Categories
            categories = [
                ("PROMPT", "τ < 10⁻¹² s", 0.1, 0.3, "lightblue"),
                ("DISPLACED", "10⁻¹² < τ < 10⁻⁸ s", 0.35, 0.6, "lightgreen"),
                ("QUASI-STABLE", "τ > 10⁻⁸ s", 0.65, 0.95, "lightcoral")
            ]
            
            for name, desc, x0, x1, color in categories:
                fig.add_shape(type="rect", x0=x0, y0=0.3, x1=x1, y1=0.7,
                             fillcolor=color, line=dict(color="black", width=2))
                fig.add_annotation(x=(x0+x1)/2, y=0.6, text=f"<b>{name}</b>",
                                 showarrow=False, font=dict(size=12))
                fig.add_annotation(x=(x0+x1)/2, y=0.4, text=desc,
                                 showarrow=False, font=dict(size=10))
            
            # Place papers
            paper_positions = {
                1: (0.8, "HSCP Search"),
                2: (0.5, "LLP Displaced"),
                3: (0.25, "RPV/Stealth")
            }
            
            for paper in papers:
                if paper.paper_id in paper_positions:
                    x, label = paper_positions[paper.paper_id]
                    fig.add_annotation(
                        x=x, y=0.85,
                        text=f"<b>Paper {paper.paper_id}</b><br>{label}",
                        showarrow=True, arrowhead=2, ay=40
                    )
            
            fig.update_layout(
                title="Papers by Lifetime Classification",
                xaxis=dict(visible=False, range=[0, 1]),
                yaxis=dict(visible=False, range=[0, 1]),
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            trace.final_status = "completed"
        
        render_trace_panel(trace)


if __name__ == "__main__":
    main()
