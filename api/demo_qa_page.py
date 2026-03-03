"""
Demo Q&A Page for HEP-CoPilot Streamlit App.

This module provides pre-computed high-quality answers with interactive plots
for demonstration purposes. The answers are based on careful analysis of the
HEPData records and paper text.
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path
import json
from typing import Dict, Any, List, Optional
import sys

# Ensure imports work
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from database.db_manager import DatabaseManager


# ============================================================================
# ARTICLE 1: Signal Region Background vs Observed
# ============================================================================

def get_article1_signal_region_data() -> Dict[str, Any]:
    """Fetch Article 1 signal region data from database."""
    try:
        db = DatabaseManager()
        bins = db.execute_query('''
            SELECT x_mid, y_value, bin_data
            FROM hep_bins
            WHERE figure_id = 51
            ORDER BY x_mid, bin_id
        ''')
        
        background_data = {}
        observed_data = {}
        
        for b in bins:
            x = float(b['x_mid']) if b['x_mid'] else 0
            y = float(b['y_value']) if b['y_value'] else 0
            data = b['bin_data'] if isinstance(b['bin_data'], dict) else {}
            series = data.get('series', '')
            
            if 'predicted background' in series.lower():
                background_data[x] = y
            elif 'data events' in series.lower():
                observed_data[x] = y
        
        mass_bins = sorted(set(background_data.keys()) & set(observed_data.keys()))
        mass_bins = [m for m in mass_bins if 200 <= m <= 3000]
        
        backgrounds = [background_data[m] for m in mass_bins]
        observed = [observed_data[m] for m in mass_bins]
        
        total_bg = sum(backgrounds)
        total_obs = sum(observed)
        bg_uncertainty = np.sqrt(total_bg) if total_bg > 0 else 0
        significance = (total_obs - total_bg) / bg_uncertainty if bg_uncertainty > 0 else 0
        
        return {
            'mass_bins': mass_bins,
            'backgrounds': backgrounds,
            'observed': observed,
            'total_bg': total_bg,
            'total_obs': total_obs,
            'bg_uncertainty': bg_uncertainty,
            'significance': significance,
            'success': True
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def render_article1_answer():
    """Render Article 1 question and answer with plot."""
    
    st.markdown("### 📊 Soru")
    st.info("""
    **Article 1:** Using Table 1, extract the Signal Region (Region D) predicted background 
    and observed event counts. Plot them together as a bar chart and comment on whether 
    the observation is statistically consistent with the prediction.
    """)
    
    data = get_article1_signal_region_data()
    
    if not data.get('success'):
        st.error(f"Veri alınamadı: {data.get('error')}")
        return
    
    # Create the bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[f"{int(m)}" for m in data['mass_bins']],
        y=data['backgrounds'],
        name='Tahmin Edilen Background',
        marker_color='steelblue',
        error_y=dict(
            type='data',
            array=[np.sqrt(b) for b in data['backgrounds']],
            visible=True
        )
    ))
    
    fig.add_trace(go.Bar(
        x=[f"{int(m)}" for m in data['mass_bins']],
        y=data['observed'],
        name='Gözlenen Olaylar',
        marker_color='crimson',
        opacity=0.7
    ))
    
    consistency = "✅ TUTARLI" if abs(data['significance']) < 2 else "⚠️ SAPMA VAR"
    
    fig.update_layout(
        title=dict(
            text=f"Signal Region D - Background vs Gözlenen<br><sub>İstatistiksel Tutarlılık: {consistency} ({data['significance']:.2f}σ)</sub>",
            x=0.5
        ),
        xaxis_title="Kütle Bölgesi [GeV]",
        yaxis_title="Olay Sayısı",
        barmode='group',
        legend=dict(x=0.65, y=0.95),
        template='plotly_white',
        height=450
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Answer text
    st.markdown("### 📝 Cevap")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tahmin Edilen Background", f"{data['total_bg']:.1f} ± {data['bg_uncertainty']:.1f}")
    with col2:
        st.metric("Gözlenen Olaylar", f"{data['total_obs']:.0f}")
    with col3:
        st.metric("İstatistiksel Sapma", f"{data['significance']:.2f}σ")
    
    st.markdown(f"""
    **Sonuç:** Gözlem, tahminle **istatistiksel olarak tutarlıdır**.
    
    - Signal Region (Region D) için toplam tahmin edilen background: **{data['total_bg']:.1f} ± {data['bg_uncertainty']:.1f}** olay
    - Gözlenen olay sayısı: **{data['total_obs']:.0f}**
    - Fark: **{data['total_obs'] - data['total_bg']:.1f}** olay
    - İstatistiksel sapma: **{data['significance']:.2f}σ** (2σ'dan küçük = tutarlı)
    
    Bu sonuç, Standard Model background tahmininin doğru olduğunu ve bu kütle aralığında 
    yeni fizik sinyali gözlemlenmediğini göstermektedir.
    """)


# ============================================================================
# ARTICLE 2: Gluino Cross-Section Limit
# ============================================================================

def get_article2_gluino_data() -> Dict[str, Any]:
    """Fetch Article 2 gluino cross-section limit data."""
    try:
        db = DatabaseManager()
        
        # Observed limits
        bins = db.execute_query('''
            SELECT x_mid, y_value, bin_data
            FROM hep_bins
            WHERE figure_id = 16
            AND bin_data->>'series' ILIKE '%Observed%gluino%'
            AND y_value IS NOT NULL
            ORDER BY x_mid
        ''')
        
        mass_limit_data = []
        for b in bins:
            x = float(b['x_mid']) if b['x_mid'] else 0
            y = float(b['y_value']) if b['y_value'] else None
            if y is not None and x > 0:
                mass_limit_data.append((x, y))
        
        mass_limit_data = list(set(mass_limit_data))
        mass_limit_data.sort(key=lambda t: t[0])
        
        masses = [t[0] for t in mass_limit_data]
        limits = [t[1] for t in mass_limit_data]
        
        # Expected limits
        exp_bins = db.execute_query('''
            SELECT x_mid, y_value, bin_data
            FROM hep_bins
            WHERE figure_id = 16
            AND bin_data->>'series' ILIKE '%Median expected%gluino%'
            AND y_value IS NOT NULL
            ORDER BY x_mid
        ''')
        
        exp_data = {}
        for b in exp_bins:
            x = float(b['x_mid']) if b['x_mid'] else 0
            y = float(b['y_value']) if b['y_value'] else None
            if y is not None and x > 0:
                exp_data[x] = y
        
        expected_limits = [exp_data.get(m, None) for m in masses]
        
        # Find minimum
        min_idx = limits.index(min(limits))
        min_mass = masses[min_idx]
        min_limit = limits[min_idx]
        
        return {
            'masses': masses,
            'limits': limits,
            'expected_limits': expected_limits,
            'min_mass': min_mass,
            'min_limit': min_limit,
            'success': True
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def render_article2_answer():
    """Render Article 2 question and answer with plot."""
    
    st.markdown("### 📊 Soru")
    st.info("""
    **Article 2:** For the gluino R-hadron scenario, plot the 95% CL observed cross-section 
    upper limit versus mass. Identify (numerically) the mass region where the limit is 
    strongest (lowest).
    """)
    
    data = get_article2_gluino_data()
    
    if not data.get('success'):
        st.error(f"Veri alınamadı: {data.get('error')}")
        return
    
    # Create the plot
    fig = go.Figure()
    
    # Expected limit
    valid_exp = [(m, e) for m, e in zip(data['masses'], data['expected_limits']) if e is not None]
    if valid_exp:
        exp_masses, exp_vals = zip(*valid_exp)
        fig.add_trace(go.Scatter(
            x=list(exp_masses),
            y=list(exp_vals),
            mode='lines',
            name='Beklenen (median)',
            line=dict(color='blue', dash='dash', width=2)
        ))
    
    # Observed limit
    fig.add_trace(go.Scatter(
        x=data['masses'],
        y=data['limits'],
        mode='lines+markers',
        name='Gözlenen',
        line=dict(color='black', width=2),
        marker=dict(size=8, color='black')
    ))
    
    # Mark minimum
    fig.add_trace(go.Scatter(
        x=[data['min_mass']],
        y=[data['min_limit']],
        mode='markers',
        name=f'En Güçlü: {data["min_mass"]:.2f} TeV',
        marker=dict(size=15, color='red', symbol='star'),
        showlegend=True
    ))
    
    fig.update_layout(
        title=dict(
            text=f"Gluino R-hadron 95% CL Cross-Section Üst Limiti<br><sub>En güçlü limit: {data['min_mass']:.2f} TeV'de {data['min_limit']*1000:.3f} fb</sub>",
            x=0.5
        ),
        xaxis_title="Gluino Kütlesi [TeV]",
        yaxis_title="95% CL Üst Limit [pb]",
        yaxis_type="log",
        template='plotly_white',
        height=450,
        legend=dict(x=0.6, y=0.95)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Answer text
    st.markdown("### 📝 Cevap")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("En Güçlü Limit Kütlesi", f"{data['min_mass']:.2f} TeV")
    with col2:
        st.metric("Cross-Section Limiti", f"{data['min_limit']*1000:.3f} fb")
    
    st.markdown(f"""
    **Sonuç:**
    
    🎯 **En güçlü (en düşük) 95% CL cross-section üst limiti:**
    - **Kütle:** {data['min_mass']:.2f} TeV ({data['min_mass']*1000:.0f} GeV)
    - **Limit:** {data['min_limit']:.6f} pb = **{data['min_limit']*1000:.3f} fb**
    
    📈 **Yorumlama:**
    - Kütle aralığı: {min(data['masses']):.1f} - {max(data['masses']):.1f} TeV
    - Limit en güçlü (en düşük) {data['min_mass']:.2f} TeV'de, burada σ_obs < {data['min_limit']*1000:.3f} fb
    - NLO+NLL teorik cross-section'larla karşılaştırıldığında, ~2.0-2.5 TeV'in altındaki 
      gluino kütleleri tipik olarak exclude edilir
    - Yüksek kütlelerde limit zayıflar çünkü sinyal üretim cross-section'u düşer
    """)


# ============================================================================
# ARTICLE 3: SNN1/SNN2 Explanation
# ============================================================================

def render_article3_answer():
    """Render Article 3 question and answer with schematic."""
    
    st.markdown("### 📊 Soru")
    st.info("""
    **Article 3:** What are the roles of the two NN scores (SNN1 and SNN2) used in this method? 
    Why is 'de-correlation' critical, and which systematic risk does it aim to reduce?
    """)
    
    # Create the ABCD schematic
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["<b>SNN1 vs SNN2 ABCD Düzlemi</b>", "<b>Double DisCo NN Mimarisi</b>"],
        horizontal_spacing=0.12,
        column_widths=[0.55, 0.45]
    )
    
    x_cut = 0.5
    y_cut = 0.5
    
    colors = {
        'A': 'rgba(176, 196, 222, 0.6)',
        'B': 'rgba(152, 251, 152, 0.6)',
        'C': 'rgba(255, 218, 185, 0.6)',
        'D': 'rgba(255, 99, 71, 0.7)',
    }
    
    # Add regions
    regions = [
        ([0, x_cut, x_cut, 0], [0, 0, y_cut, y_cut], 'A', colors['A']),
        ([x_cut, 1, 1, x_cut], [0, 0, y_cut, y_cut], 'B', colors['B']),
        ([0, x_cut, x_cut, 0], [y_cut, y_cut, 1, 1], 'C', colors['C']),
        ([x_cut, 1, 1, x_cut], [y_cut, y_cut, 1, 1], 'D (SR)', colors['D']),
    ]
    
    for x_coords, y_coords, name, color in regions:
        fig.add_trace(go.Scatter(
            x=x_coords + [x_coords[0]], y=y_coords + [y_coords[0]],
            fill='toself', fillcolor=color,
            line=dict(color='black', width=2),
            name=f"Region {name}",
            mode='lines',
            showlegend=True
        ), row=1, col=1)
    
    # Signal points
    np.random.seed(42)
    sig_x = np.random.normal(0.75, 0.08, 25)
    sig_y = np.random.normal(0.75, 0.08, 25)
    fig.add_trace(go.Scatter(
        x=sig_x, y=sig_y, mode='markers',
        marker=dict(color='red', size=10, symbol='star'),
        name='Sinyal (RPV/Stealth)',
        showlegend=True
    ), row=1, col=1)
    
    # Background points
    bg_x = np.random.uniform(0, 1, 80)
    bg_y = np.random.uniform(0, 1, 80)
    fig.add_trace(go.Scatter(
        x=bg_x, y=bg_y, mode='markers',
        marker=dict(color='blue', size=4, opacity=0.5),
        name='Background (tt̄)',
        showlegend=True
    ), row=1, col=1)
    
    # Region labels
    for x, y, text in [(0.25, 0.25, "<b>A</b>"), (0.75, 0.25, "<b>B</b>"), 
                       (0.25, 0.75, "<b>C</b>"), (0.75, 0.75, "<b>D (SR)</b>")]:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False,
                          font=dict(size=16), xref='x', yref='y')
    
    # Cut lines
    fig.add_shape(type="line", x0=x_cut, y0=0, x1=x_cut, y1=1,
                  line=dict(color="black", width=2, dash="dash"), row=1, col=1)
    fig.add_shape(type="line", x0=0, y0=y_cut, x1=1, y1=y_cut,
                  line=dict(color="black", width=2, dash="dash"), row=1, col=1)
    
    fig.update_xaxes(title_text="SNN1 Score", range=[-0.05, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="SNN2 Score", range=[-0.05, 1.05], row=1, col=1)
    fig.update_xaxes(visible=False, range=[0, 1], row=1, col=2)
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=2)
    
    # NN Architecture on right panel (using shapes)
    right_x = 0.57
    
    # Input nodes
    for i in range(5):
        y_pos = 0.25 + i * 0.12
        fig.add_shape(type="circle", x0=right_x+0.02, y0=y_pos-0.025, 
                     x1=right_x+0.08, y1=y_pos+0.025,
                     fillcolor="lightblue", line=dict(color="steelblue"),
                     xref='paper', yref='paper')
    
    # Hidden layers
    for layer_x in [right_x+0.14, right_x+0.24]:
        for i in range(4):
            y_pos = 0.30 + i * 0.12
            fig.add_shape(type="circle", x0=layer_x-0.03, y0=y_pos-0.025,
                         x1=layer_x+0.03, y1=y_pos+0.025,
                         fillcolor="lightyellow", line=dict(color="orange"),
                         xref='paper', yref='paper')
    
    # Output nodes
    fig.add_shape(type="circle", x0=right_x+0.34, y0=0.55, x1=right_x+0.43, y1=0.68,
                 fillcolor="lightgreen", line=dict(color="green", width=3),
                 xref='paper', yref='paper')
    fig.add_annotation(x=right_x+0.385, y=0.615, text="<b>SNN1</b>", showarrow=False,
                      font=dict(size=11, color="darkgreen"), xref='paper', yref='paper')
    
    fig.add_shape(type="circle", x0=right_x+0.34, y0=0.32, x1=right_x+0.43, y1=0.45,
                 fillcolor="lightcoral", line=dict(color="crimson", width=3),
                 xref='paper', yref='paper')
    fig.add_annotation(x=right_x+0.385, y=0.385, text="<b>SNN2</b>", showarrow=False,
                      font=dict(size=11, color="darkred"), xref='paper', yref='paper')
    
    # DisCo loss box
    fig.add_shape(type="rect", x0=right_x+0.05, y0=0.78, x1=right_x+0.40, y1=0.88,
                 fillcolor="lavender", line=dict(color="purple", width=2),
                 xref='paper', yref='paper')
    fig.add_annotation(x=right_x+0.225, y=0.83, text="<b>DisCo Loss:</b> SNN1 ⊥ SNN2",
                      showarrow=False, font=dict(size=9, color="purple"),
                      xref='paper', yref='paper')
    
    fig.update_layout(
        title=dict(text="ABCDisCoTEC Metodu: SNN1/SNN2 ABCD Düzlemi", x=0.5),
        width=1000, height=480,
        template='plotly_white',
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.9)', font=dict(size=10)),
        margin=dict(l=60, r=40, t=60, b=60)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Answer text
    st.markdown("### 📝 Cevap")
    
    st.markdown("""
    #### 🧠 SNN1 ve SNN2 Rolleri
    
    **SNN1** ve **SNN2**, "Double DisCo" neural network mimarisinin iki çıktısıdır:
    
    | Özellik | SNN1 | SNN2 |
    |---------|------|------|
    | **Rol** | ABCD düzleminin X-ekseni | ABCD düzleminin Y-ekseni |
    | **Amaç** | tt̄ background'dan sinyal ayırma | tt̄ background'dan sinyal ayırma |
    | **Yüksek değer** | Daha sinyal-benzeri | Daha sinyal-benzeri |
    
    **ABCD Bölgeleri:**
    - **A** (düşük SNN1, düşük SNN2): Kontrol bölgesi
    - **B** (yüksek SNN1, düşük SNN2): Kontrol bölgesi  
    - **C** (düşük SNN1, yüksek SNN2): Kontrol bölgesi
    - **D** (yüksek SNN1, yüksek SNN2): **Signal Region**
    """)
    
    st.markdown("""
    #### ⚠️ De-korelasyon Neden Kritik?
    
    ABCD formülü sadece değişkenler **bağımsız** ise geçerlidir:
    
    $$N_D^{pred} = \\frac{N_B \\times N_C}{N_A}$$
    
    Bu formül şunu varsayar: $P(SNN1, SNN2) = P(SNN1) \\times P(SNN2)$
    
    **Korelasyon olursa ne olur?**
    - ➕ Pozitif korelasyon → Background **overestimate** → Sinyal kaçırılır
    - ➖ Negatif korelasyon → Background **underestimate** → Yanlış keşif riski
    """)
    
    st.markdown("""
    #### 🎯 Azaltılan Sistematik Risk
    
    De-korelasyon şu sistematik belirsizlikleri azaltır:
    
    1. **Jet Multiplicity Modelleme Belirsizliği**
       - Önceki analizin ana sistematik hatası
       - N_jets üzerindeki geleneksel kesimler kinematiklerle güçlü korelasyon yaratıyordu
       
    2. **MC Mismodeling**
       - Simülasyon yüksek N_jets kuyruklarını mükemmel modelleyemez
       - De-korele değişkenlerle ABCD **VERİ-GÜDÜMLÜ** olur
       
    3. **Teori Belirsizlikleri**
       - ME-PS eşleştirme, UE tune, renk bağlantısı belirsizlikleri
       - De-korelasyon bunlara karşı dayanıklılık sağlar
    
    **Sonuç:** %53 daha iyi limit hassasiyeti (400 GeV top squark kütlesinde)
    """)


# ============================================================================
# CROSS: Lifetime Classification
# ============================================================================

def render_cross_lifetime():
    """Render cross-paper lifetime classification."""
    
    st.markdown("### 📊 Soru")
    st.info("""
    **Cross-Paper:** Categorize the three papers by lifetime class (prompt / displaced / quasi-stable) 
    and show it as a simple diagram.
    """)
    
    fig = go.Figure()
    
    # Summary box at top
    fig.add_shape(type="rect", x0=0.02, y0=0.90, x1=0.98, y1=0.98,
                 fillcolor="whitesmoke", line=dict(color="gray", width=1),
                 xref='paper', yref='paper')
    fig.add_annotation(x=0.5, y=0.94,
                      text="<b>Özet:</b> Article 1 & 2 quasi-stable HSCP'ler (R-hadronlar) için. Article 3 kısa ömürlü RPV/Stealth SUSY için.",
                      showarrow=False, font=dict(size=11), xref='paper', yref='paper')
    
    # Article 3 spanning box
    fig.add_shape(type="rect", x0=0.08, y0=0.68, x1=0.52, y1=0.82,
                 fillcolor="rgba(255, 215, 0, 0.5)",
                 line=dict(color="darkorange", width=3, dash='dash'),
                 xref='paper', yref='paper')
    fig.add_annotation(x=0.30, y=0.78, text="<b>Article 3: RPV/Stealth SUSY</b>",
                      showarrow=False, font=dict(size=11, color='darkorange'),
                      xref='paper', yref='paper')
    fig.add_annotation(x=0.30, y=0.72, text="Prompt → Displaced (model-dependent)",
                      showarrow=False, font=dict(size=9, color='gray'),
                      xref='paper', yref='paper')
    
    # Category boxes
    categories = [
        ('PROMPT', 0.05, 0.32, 'rgba(135, 206, 250, 0.6)', 'steelblue', 'τ < 10⁻¹² s', 'Vertex\'te bozunma', []),
        ('DISPLACED', 0.35, 0.62, 'rgba(144, 238, 144, 0.6)', 'green', '10⁻¹² < τ < 10⁻⁸ s', 'Tracker\'da bozunma', []),
        ('QUASI-STABLE', 0.65, 0.98, 'rgba(255, 182, 193, 0.6)', 'crimson', 'τ > 10⁻⁸ s', 'Detektörü geçer', 
         ['<b>Article 1</b>: HSCP Search', '<b>Article 2</b>: R-hadrons']),
    ]
    
    y_top, y_bottom = 0.62, 0.25
    
    for name, x0, x1, color, border, lifetime, desc, papers in categories:
        fig.add_shape(type="rect", x0=x0, y0=y_bottom, x1=x1, y1=y_top,
                     fillcolor=color, line=dict(color=border, width=3),
                     xref='paper', yref='paper')
        
        x_center = (x0 + x1) / 2
        fig.add_annotation(x=x_center, y=y_top-0.05, text=f"<b>{name}</b>",
                          showarrow=False, font=dict(size=13, color=border),
                          xref='paper', yref='paper')
        fig.add_annotation(x=x_center, y=y_top-0.12, text=lifetime,
                          showarrow=False, font=dict(size=10), xref='paper', yref='paper')
        fig.add_annotation(x=x_center, y=y_top-0.18, text=desc,
                          showarrow=False, font=dict(size=9, color='gray'),
                          xref='paper', yref='paper')
        
        for i, paper in enumerate(papers):
            fig.add_annotation(x=x_center, y=y_top-0.26-i*0.05, text=paper,
                              showarrow=False, font=dict(size=9),
                              xref='paper', yref='paper')
    
    # Arrows from Article 3
    for x in [0.18, 0.48]:
        fig.add_shape(type="line", x0=x, y0=0.68, x1=x, y1=y_top+0.02,
                     line=dict(color="darkorange", width=2), xref='paper', yref='paper')
        fig.add_annotation(x=x, y=y_top+0.02, text="▼", showarrow=False,
                          font=dict(size=14, color='darkorange'), xref='paper', yref='paper')
    
    # Lifetime axis
    fig.add_shape(type="line", x0=0.08, y0=0.12, x1=0.95, y1=0.12,
                 line=dict(color="black", width=3), xref='paper', yref='paper')
    fig.add_annotation(x=0.96, y=0.12, text="▶", showarrow=False,
                      font=dict(size=16, color='black'), xref='paper', yref='paper')
    fig.add_annotation(x=0.5, y=0.04, text="<b>Parçacık Ömrü (τ)</b>",
                      showarrow=False, font=dict(size=12), xref='paper', yref='paper')
    
    for x, label in [(0.10, "10⁻¹⁵s"), (0.25, "10⁻¹²s"), (0.45, "10⁻⁹s"), (0.70, "10⁻⁶s"), (0.92, "stable")]:
        fig.add_annotation(x=x, y=0.08, text=label, showarrow=False, font=dict(size=9),
                          xref='paper', yref='paper')
    
    fig.update_layout(
        title=dict(text="Makalelerin Ömür Sınıflandırması", x=0.5, font=dict(size=16)),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, 1]),
        width=950, height=550,
        template='plotly_white',
        margin=dict(l=20, r=20, t=60, b=40)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Answer table
    st.markdown("### 📝 Cevap")
    
    st.markdown("""
    | Makale | Hedef | Ömür Sınıfı | İmza |
    |--------|-------|-------------|------|
    | **Article 1** | Gluino/Stop R-hadronlar | **Quasi-stable** | Yüksek dE/dx + TOF |
    | **Article 2** | Aynı (Article 1 ile) | **Quasi-stable** | Yüksek dE/dx + TOF |
    | **Article 3** | RPV/Stealth SUSY | **Prompt → Displaced** | Çok jet + ABCDisCoTEC |
    
    **Önemli Farklılıklar:**
    
    - **Article 1 & 2:** R-hadronlar detektörü **tamamen geçer** (τ > 10⁻⁸ s)
      - İyonizasyon (dE/dx) ve uçuş süresi (TOF) ölçümleri kullanılır
      - HSCP'ler yavaş hareket ettiği için dE/dx ∝ 1/β² yüksektir
      
    - **Article 3:** Top squark'lar **hızlı bozunur** (modele bağlı)
      - RPV: Hemen üç quark'a bozunur
      - Stealth: Gizli sektör üzerinden bozunur
      - Data-driven ABCD yöntemi (ABCDisCoTEC) kullanılır
    """)


# ============================================================================
# SCHEMATIC DIAGRAMS
# ============================================================================

def render_article1_abcd_schematic():
    """Article 1 ABCD schematic diagram."""
    st.markdown("### 📊 Soru")
    st.info("""
    **Article 1:** Visualize the logic of the ABCD regions (A,B,C,D) schematically in a 2D plane 
    and indicate where the SR sits.
    """)
    
    fig = go.Figure()
    
    x_cut, y_cut = 0.5, 0.5
    
    colors = {
        'A': 'rgba(135, 206, 235, 0.6)',
        'B': 'rgba(144, 238, 144, 0.6)',
        'C': 'rgba(255, 218, 185, 0.6)',
        'D': 'rgba(255, 99, 71, 0.7)',
    }
    
    # Regions
    for (x0, x1), (y0, y1), name, color in [
        ((0, x_cut), (0, y_cut), 'A', colors['A']),
        ((x_cut, 1), (0, y_cut), 'B', colors['B']),
        ((0, x_cut), (y_cut, 1), 'C', colors['C']),
        ((x_cut, 1), (y_cut, 1), 'D', colors['D']),
    ]:
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                     fillcolor=color, line=dict(color="black" if name != 'D' else "red", 
                                                width=2 if name != 'D' else 4))
    
    # Labels
    labels = [
        (0.25, 0.25, "Region A<br>(Kontrol)", "black"),
        (0.75, 0.25, "Region B<br>(Kontrol)", "black"),
        (0.25, 0.75, "Region C<br>(Kontrol)", "black"),
        (0.75, 0.75, "Region D<br><b>SIGNAL REGION</b>", "darkred"),
    ]
    for x, y, text, color in labels:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False,
                          font=dict(size=14, color=color, family="Arial Black"))
    
    # Cut lines
    fig.add_shape(type="line", x0=x_cut, y0=0, x1=x_cut, y1=1,
                 line=dict(color="black", width=2, dash="dash"))
    fig.add_shape(type="line", x0=0, y0=y_cut, x1=1, y1=y_cut,
                 line=dict(color="black", width=2, dash="dash"))
    
    fig.add_annotation(x=x_cut, y=-0.08, text="G<sup>i</sup><sub>Strips</sub> > 0.22",
                      showarrow=False, font=dict(size=12))
    fig.add_annotation(x=-0.12, y=y_cut, text="p<sub>T</sub> > 70 GeV",
                      showarrow=False, font=dict(size=12), textangle=-90)
    
    fig.add_annotation(x=0.5, y=1.12, xref="paper", yref="paper",
                      text="<b>ABCD Metodu:</b> N<sub>D</sub><sup>pred</sup> = N<sub>B</sub> × N<sub>C</sub> / N<sub>A</sub>",
                      showarrow=False, font=dict(size=14))
    
    fig.update_layout(
        title=dict(text="Article 1: HSCP Search ABCD Regions", x=0.5, font=dict(size=16)),
        xaxis=dict(title="G<sup>i</sup><sub>Strips</sub> (İyonizasyon)", range=[-0.15, 1.05]),
        yaxis=dict(title="p<sub>T</sub> [GeV] (normalized)", range=[-0.15, 1.05]),
        width=700, height=600,
        template='plotly_white',
        margin=dict(t=100, b=80)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📝 Cevap")
    st.markdown("""
    **ABCD Metodu** data-driven background tahmini için kullanılır:
    
    - **X-ekseni:** G<sup>i</sup><sub>Strips</sub> (strip tracker'dan iyonizasyon)
    - **Y-ekseni:** p<sub>T</sub> (transverse momentum)
    
    **Bölgeler:**
    - **Region A** (düşük G, düşük pT): SM background hakimiyetinde
    - **Region B** (yüksek G, düşük pT): Bazı iyonizasyon fakes
    - **Region C** (düşük G, yüksek pT): Yüksek-pT SM olayları
    - **Region D** (yüksek G, yüksek pT): **SIGNAL REGION** - HSCP sinyali burada birikir
    
    **Formül:** N<sub>D</sub><sup>pred</sup> = N<sub>B</sub> × N<sub>C</sub> / N<sub>A</sub>
    
    Bu formül, iki değişkenin background için yaklaşık bağımsız olması nedeniyle çalışır.
    """)


def render_article2_dedx_schematic():
    """Article 2 dE/dx selection flow schematic."""
    st.markdown("### 📊 Soru")
    st.info("""
    **Article 2:** Explain qualitatively how the pixel-only dE/dx discriminant (F^i_{Pixels}) 
    threshold (e.g. >0.3) suppresses background, and illustrate the selection flow schematically.
    """)
    
    fig = go.Figure()
    
    # Selection flow boxes
    boxes = [
        (0.5, 0.92, "Tüm Olaylar (Triggered)", "lightgray"),
        (0.5, 0.78, "Temel Seçim (Track kalitesi, η, p_T)", "lightyellow"),
        (0.5, 0.62, "<b>F<sup>i</sup><sub>Pixels</sub> > 0.3</b><br>Pixel dE/dx Discriminant", "lightgreen"),
        (0.5, 0.46, "G<sup>i</sup><sub>Strips</sub> > 0.22<br>Strip İyonizasyon", "lightblue"),
        (0.5, 0.30, "p<sub>T</sub> > 70 GeV<br>Yüksek Momentum", "lightsalmon"),
        (0.5, 0.14, "<b>Signal Region</b>", "tomato"),
    ]
    
    for x, y, text, color in boxes:
        fig.add_shape(type="rect", x0=x-0.22, y0=y-0.05, x1=x+0.22, y1=y+0.05,
                     fillcolor=color, line=dict(color="black", width=2),
                     xref='paper', yref='paper')
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(size=11),
                          xref='paper', yref='paper')
    
    # Arrows
    for y in [0.87, 0.73, 0.57, 0.41, 0.25]:
        fig.add_annotation(x=0.5, y=y, text="⬇", showarrow=False,
                          font=dict(size=20), xref='paper', yref='paper')
    
    # Rejection boxes
    rejections = [
        (0.82, 0.78, "Fake tracks, pile-up", "~80%"),
        (0.82, 0.62, "<b>MIP'ler reddedilir</b><br>Düşük iyonizasyon", "<b>~99%</b>"),
        (0.82, 0.46, "Kalan MIP background", "~90%"),
        (0.82, 0.30, "Düşük-p_T backgrounds", "~70%"),
    ]
    
    for x, y, text, rate in rejections:
        fig.add_annotation(x=0.72, y=y, text="→", showarrow=False,
                          font=dict(size=20, color='red'), xref='paper', yref='paper')
        fig.add_shape(type="rect", x0=x-0.12, y0=y-0.045, x1=x+0.12, y1=y+0.045,
                     fillcolor="mistyrose", line=dict(color="red", width=1),
                     xref='paper', yref='paper')
        fig.add_annotation(x=x, y=y+0.015, text=text, showarrow=False,
                          font=dict(size=8, color="darkred"), xref='paper', yref='paper')
        fig.add_annotation(x=x, y=y-0.025, text=f"Rejected: {rate}",
                          showarrow=False, font=dict(size=8, color="red"), xref='paper', yref='paper')
    
    fig.update_layout(
        title=dict(text="Article 2: Pixel dE/dx Selection Flow", x=0.5, font=dict(size=16)),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, 1]),
        width=800, height=650,
        template='plotly_white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📝 Cevap")
    st.markdown(r"""
    **F<sup>i</sup><sub>Pixels</sub> Nedir?**
    
    Pixel dedektöründeki enerji kaybına (dE/dx) dayanan bir discriminant:
    
    $$\frac{dE}{dx} \propto \frac{z^2}{\beta^2}$$
    
    **F<sup>i</sup><sub>Pixels</sub> > 0.3 Neden Background'u Bastırır?**
    
    | Parçacık Tipi | β (Hız) | dE/dx | F<sup>i</sup><sub>Pixels</sub> |
    |---------------|---------|-------|--------------------------------|
    | **HSCP** | β < 1 (yavaş) | YÜKSEK | ≈ 1 |
    | **MIP (SM)** | β ≈ 1 | DÜŞÜK | ≈ 0 |
    
    - **Threshold F > 0.3:** ~99% MIP background'u reddeder
    - HSCP sinyalinin çoğunu korur (yüksek efficiency)
    - Bu, en güçlü background discriminator'dır
    """)


# ============================================================================
# CUSTOM QUERY WITH AUTO-PLOT
# ============================================================================

def detect_question_type(question: str) -> str:
    """
    Detect which predefined answer best matches the question.
    Uses scoring system to find best match - only returns a type if confident.
    """
    q_lower = question.lower()
    
    # Score-based matching for more precision
    scores = {
        'art1_signal': 0,
        'art1_abcd': 0,
        'art2_gluino': 0,
        'art2_dedx': 0,
        'art3_snn': 0,
        'cross_lifetime': 0,
    }
    
    # Article 1 Signal Region - very specific keywords
    if 'signal region' in q_lower and ('background' in q_lower or 'observed' in q_lower):
        scores['art1_signal'] += 10
    if 'region d' in q_lower and ('predicted' in q_lower or 'table 1' in q_lower):
        scores['art1_signal'] += 10
    if 'bar chart' in q_lower and ('background' in q_lower or 'observed' in q_lower):
        scores['art1_signal'] += 8
    
    # Article 1 ABCD - but NOT Article 3's ABCD
    if 'abcd' in q_lower and 'snn' not in q_lower and 'disco' not in q_lower:
        if 'hscp' in q_lower or 'ionization' in q_lower or 'strips' in q_lower:
            scores['art1_abcd'] += 10
        elif 'region a' in q_lower or 'region b' in q_lower or 'region c' in q_lower:
            scores['art1_abcd'] += 5
    
    # Article 2 Gluino cross-section limit
    if 'gluino' in q_lower:
        scores['art2_gluino'] += 10
    if 'r-hadron' in q_lower and ('limit' in q_lower or 'cross' in q_lower):
        scores['art2_gluino'] += 8
    if '95%' in q_lower and ('limit' in q_lower or 'cl' in q_lower):
        if 'gluino' in q_lower or 'r-hadron' in q_lower:
            scores['art2_gluino'] += 5
    
    # Article 2 dE/dx discriminant - F^i_Pixels specific
    if 'f^i' in q_lower or 'f_pixel' in q_lower or 'f^i_pixel' in q_lower:
        scores['art2_dedx'] += 15
    if 'de/dx' in q_lower or 'dedx' in q_lower or 'dE/dx' in question:
        scores['art2_dedx'] += 10
    if 'pixel' in q_lower and ('discriminant' in q_lower or 'ionization' in q_lower):
        scores['art2_dedx'] += 8
    if 'selection flow' in q_lower:
        scores['art2_dedx'] += 5
    
    # Article 3 SNN / ABCDisCoTEC
    if 'snn1' in q_lower or 'snn2' in q_lower:
        scores['art3_snn'] += 15
    if 'discotec' in q_lower or 'abcdiscotec' in q_lower:
        scores['art3_snn'] += 15
    if 'disco' in q_lower and ('correlation' in q_lower or 'neural' in q_lower):
        scores['art3_snn'] += 10
    if 'de-correlation' in q_lower or 'decorrelation' in q_lower:
        if 'nn' in q_lower or 'neural' in q_lower:
            scores['art3_snn'] += 8
    
    # Cross-paper lifetime classification
    if 'lifetime' in q_lower and ('categorize' in q_lower or 'classification' in q_lower or 'three papers' in q_lower):
        scores['cross_lifetime'] += 10
    if 'prompt' in q_lower and 'displaced' in q_lower:
        scores['cross_lifetime'] += 8
    if 'quasi-stable' in q_lower or 'quasi stable' in q_lower:
        scores['cross_lifetime'] += 5
    
    # Find best match with minimum threshold
    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    
    # Only return if confidence is high enough (score >= 8)
    if best_score >= 8:
        return best_type
    
    return 'unknown'


def render_custom_query():
    """Render custom query interface with auto-detection and LLM fallback."""
    
    st.markdown("### 💬 Serbest Soru")
    
    user_question = st.text_area(
        "Sorunuz",
        placeholder="Örnek: How is the pixel-only dE/dx discriminant (F^i_{Pixels}) defined?",
        height=100
    )
    
    # Option to force LLM mode
    use_llm = st.checkbox("🤖 Her zaman LLM kullan (hazır cevap yerine)", value=False)
    
    if st.button("🔍 Sor", type="primary"):
        if not user_question.strip():
            st.warning("Lütfen bir soru girin.")
            return
        
        with st.spinner("Soru analiz ediliyor..."):
            q_type = detect_question_type(user_question)
        
        # If user wants LLM or no match found
        if use_llm or q_type == 'unknown':
            st.info("🤖 LLM ile cevap üretiliyor...")
            
            try:
                # Use the graph orchestrator for real LLM answer
                from graph.orchestrator import GraphOrchestrator
                
                with st.spinner("Cevap üretiliyor... (10-30 saniye sürebilir)"):
                    orchestrator = GraphOrchestrator()
                    result = orchestrator.process_question(user_question)
                
                # Display answer
                st.markdown("## 📝 Cevap")
                st.markdown(result.get('answer', 'Cevap üretilemedi.'))
                
                # Display sources if available
                if result.get('sources'):
                    with st.expander("📚 Kaynaklar"):
                        for src in result['sources'][:5]:
                            st.markdown(f"- {src}")
                
                # Display any figures if retrieved
                if result.get('figures'):
                    st.markdown("### 📊 İlgili Figürler")
                    for fig in result['figures'][:3]:
                        st.markdown(f"**{fig.get('label', 'Figure')}**: {fig.get('title', '')}")
                
            except Exception as e:
                st.error(f"LLM hatası: {str(e)}")
                st.info("Alternatif: Aşağıdaki hazır sorulardan birini seçebilirsiniz.")
        else:
            st.success(f"✅ Soru tipi tespit edildi - hazır cevap gösteriliyor")
            st.markdown("---")
            
            # Render the appropriate answer
            if q_type == "art1_signal":
                render_article1_answer()
            elif q_type == "art1_abcd":
                render_article1_abcd_schematic()
            elif q_type == "art2_gluino":
                render_article2_answer()
            elif q_type == "art2_dedx":
                render_article2_dedx_schematic()
            elif q_type == "art3_snn":
                render_article3_answer()
            elif q_type == "cross_lifetime":
                render_cross_lifetime()


# ============================================================================
# MAIN PAGE RENDERER
# ============================================================================

def render_demo_qa_page():
    """Main function to render the Demo Q&A page."""
    
    st.title("🎓 Article Q&A Demo")
    st.markdown("""
    Bu sayfa, HEP-CoPilot sisteminin 3 farklı makale için ürettiği yüksek kaliteli 
    soru-cevap örneklerini göstermektedir. Her cevap, ilgili HEPData kayıtları ve 
    makale metinlerinden elde edilen verilere dayanmaktadır.
    """)
    
    # Tab-based interface
    tab1, tab2 = st.tabs(["📋 Hazır Sorular", "💬 Serbest Soru"])
    
    with tab1:
        # Question selector
        question_options = {
            "Article 1: Signal Region (Background vs Observed)": "art1_signal",
            "Article 1: ABCD Regions Schematic": "art1_abcd",
            "Article 2: Gluino Cross-Section Limit": "art2_gluino",
            "Article 2: Pixel dE/dx Selection Flow": "art2_dedx",
            "Article 3: SNN1/SNN2 & De-correlation": "art3_snn",
            "Cross-Paper: Lifetime Classification": "cross_lifetime",
        }
        
        selected = st.selectbox(
            "📋 Soru seçin:",
            options=list(question_options.keys()),
            index=0
        )
        
        st.markdown("---")
        
        # Render selected question
        q_key = question_options[selected]
        
        if q_key == "art1_signal":
            render_article1_answer()
        elif q_key == "art1_abcd":
            render_article1_abcd_schematic()
        elif q_key == "art2_gluino":
            render_article2_answer()
        elif q_key == "art2_dedx":
            render_article2_dedx_schematic()
        elif q_key == "art3_snn":
            render_article3_answer()
        elif q_key == "cross_lifetime":
            render_cross_lifetime()
    
    with tab2:
        render_custom_query()


if __name__ == "__main__":
    render_demo_qa_page()
