#!/usr/bin/env python3
"""
Cosyne Keyword Evolution Analysis (2004-2026)

Analyzes keyword frequency trends across 22 years of Cosyne conference abstracts.
Generates both static PNG and interactive HTML visualizations.

Requirements: numpy, matplotlib, plotly, kaleido
"""

import argparse
import os
import re
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Keyword definitions ──────────────────────────────────────────────────

KEYWORDS = {
    # AI/ML Methods
    "deep learning": ["deep learning", "deep neural network", "deep network"],
    "RNN": ["recurrent neural network", "rnn", "recurrent network", "recurrent model"],
    "transformer": ["transformer", "attention mechanism", "self-attention"],
    "foundation model": ["foundation model", "pretrained model", "pre-trained model"],
    "self-supervised": ["self-supervised", "self supervised", "contrastive learning"],
    "LLM": ["large language model", "llm", "language model"],
    "reinforcement learning": ["reinforcement learning", "reward learning",
                                "reward prediction error", "temporal difference"],
    "generative model": ["generative model", "variational autoencoder", "vae",
                          "generative adversarial", "diffusion model"],
    "backpropagation": ["backpropagation", "backprop", "error backpropagation",
                         "gradient descent"],

    # Core Computational Neuroscience
    "Bayesian": ["bayesian", "prior distribution", "posterior distribution",
                  "bayesian inference"],
    "population": ["population coding", "population activity", "population dynamics",
                    "neural population"],
    "circuit": ["neural circuit", "circuit model", "circuit mechanism", "microcircuit",
                 "cortical circuit"],
    "plasticity": ["plasticity", "synaptic plasticity", "hebbian",
                    "long-term potentiation", "long-term depression", "stdp"],
    "decision": ["decision making", "decision-making", "perceptual decision",
                  "evidence accumulation"],
    "latent": ["latent variable", "latent space", "latent dynamics", "latent factor",
                "latent state"],
    "manifold": ["manifold", "low-dimensional", "low dimensional", "neural manifold"],
    "dimensionality": ["dimensionality reduction", "dimensionality",
                        "high-dimensional", "high dimensional"],
    "recurrence": ["recurrent dynamics", "attractor", "attractor network",
                    "fixed point", "dynamical system"],
    "predictive coding": ["predictive coding", "prediction error",
                           "predictive processing"],
    "information theory": ["mutual information", "information theory",
                            "information processing", "fisher information"],
    "oscillation": ["oscillation", "oscillatory", "gamma oscillation",
                     "theta oscillation", "neural oscillation"],
    "working memory": ["working memory", "short-term memory", "persistent activity"],
    "navigation": ["navigation", "place cell", "grid cell", "spatial representation",
                    "hippocampal map", "cognitive map"],
    "compositionality": ["compositionality", "compositional",
                          "systematic generalization", "abstract rule"],

    # Experimental Methods
    "optogenetics": ["optogenetics", "optogenetic", "channelrhodopsin",
                      "photostimulation"],
    "Neuropixels": ["neuropixels", "neuropixel", "high-density probe",
                     "high density probe"],
    "calcium imaging": ["calcium imaging", "two-photon", "2-photon", "gcamp",
                         "miniscope"],
    "connectomics": ["connectome", "connectomics", "electron microscopy",
                      "synaptic connectivity map"],
    "fMRI": ["fmri", "functional magnetic resonance", "bold signal", "neuroimaging"],

    # Model Organisms
    "mouse": ["mouse", "mice", "murine"],
    "primate": ["primate", "monkey", "macaque", "non-human primate"],
    "Drosophila": ["drosophila", "fruit fly", "fly brain"],
    "behavior": ["behavior", "behaviour", "behavioral", "behavioural"],

    # Emerging
    "interpretability": ["interpretability", "interpretable",
                          "mechanistic interpretability", "explainability"],
    "neuromodulation": ["neuromodulation", "neuromodulatory", "dopamine",
                         "serotonin", "acetylcholine", "norepinephrine"],
    "dendritic": ["dendritic", "dendrite", "dendritic computation",
                   "dendritic integration"],
    "naturalistic": ["naturalistic", "natural behavior", "natural scene",
                      "ethological", "freely moving"],
    "sequence": ["sequence learning", "sequence", "sequential", "temporal sequence"],
    "embodiment": ["embodiment", "embodied", "sensorimotor"],
}

CATEGORIES = {
    "AI/ML Methods": ["deep learning", "RNN", "transformer", "foundation model",
                       "self-supervised", "LLM", "reinforcement learning",
                       "generative model", "backpropagation"],
    "Core Concepts": ["Bayesian", "population", "circuit", "plasticity", "decision",
                      "latent", "manifold", "dimensionality", "recurrence",
                      "predictive coding", "information theory", "oscillation",
                      "working memory", "navigation", "compositionality"],
    "Experimental Tech": ["optogenetics", "Neuropixels", "calcium imaging",
                          "connectomics", "fMRI"],
    "Model Systems": ["mouse", "primate", "Drosophila", "behavior"],
    "Emerging Topics": ["interpretability", "neuromodulation", "dendritic",
                        "naturalistic", "sequence", "embodiment"],
}

YEARS = list(range(2004, 2027))


# ── Color palette ────────────────────────────────────────────────────────

PAL = {
    'red': '#D84315', 'orange': '#EF6C00', 'gold': '#F9A825',
    'teal': '#00796B', 'blue': '#1565C0', 'indigo': '#283593',
    'purple': '#6A1B9A', 'green': '#2E7D32', 'grey': '#546E7A',
    'light_grey': '#B0BEC5', 'bg': '#FAFAF8', 'text': '#212121',
    'grid': '#E0E0E0',
}


# ── Helpers ──────────────────────────────────────────────────────────────

def load_text(year, data_dir):
    """Load and return lowercased text for a given year."""
    fpath = os.path.join(data_dir, f"cosyne_{year}.txt")
    if not os.path.exists(fpath):
        return ""
    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().lower()


def count_keyword(text, synonyms):
    """Count occurrences of keyword synonyms in text.

    Short synonyms (<=4 chars) use word-boundary matching to avoid
    false positives; longer synonyms use simple substring counting.
    """
    total = 0
    for syn in synonyms:
        if len(syn) <= 4:
            total += len(re.findall(r'\b' + re.escape(syn) + r'\b', text))
        else:
            total += text.count(syn.lower())
    return total


def smooth(vals, window=3):
    """Simple moving average for noisy time series."""
    result = []
    for i in range(len(vals)):
        start = max(0, i - window // 2)
        end = min(len(vals), i + window // 2 + 1)
        result.append(np.mean(vals[start:end]))
    return result


def add_era_annotations(fig):
    """Add era shading and labels to a plotly figure."""
    eras = [
        (2004, 2010, "Classical Era", "rgba(25,118,210,0.06)"),
        (2011, 2017, "Circuits & Tools", "rgba(46,125,50,0.06)"),
        (2018, 2022, "Manifold Era", "rgba(239,108,0,0.06)"),
        (2023, 2026, "NeuroAI", "rgba(216,67,21,0.06)"),
    ]
    for start, end, label, color in eras:
        fig.add_vrect(x0=start - 0.4, x1=end + 0.4, fillcolor=color,
                      line_width=0, layer="below")
        fig.add_annotation(x=(start + end) / 2, y=1.02, yref="paper",
                          text=f"<b>{label}</b>", showarrow=False,
                          font=dict(size=10, color=PAL['grey']),
                          xanchor="center")


# ── Common plotly layout ─────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    font=dict(family="Georgia, serif", size=13, color=PAL['text']),
    paper_bgcolor=PAL['bg'],
    plot_bgcolor=PAL['bg'],
    margin=dict(l=60, r=30, t=80, b=60),
    hovermode='x unified',
)


# ══════════════════════════════════════════════════════════════════════════
# Main analysis
# ══════════════════════════════════════════════════════════════════════════

def compute_frequencies(data_dir):
    """Compute raw counts and normalized frequencies for all keywords."""
    print("Computing keyword frequencies across 2004-2026...")
    raw_counts = {kw: {} for kw in KEYWORDS}
    total_words = {}

    for year in YEARS:
        text = load_text(year, data_dir)
        words = len(text.split())
        total_words[year] = words
        for kw, synonyms in KEYWORDS.items():
            raw_counts[kw][year] = count_keyword(text, synonyms)
        print(f"  {year}: {words:,} words")

    freq = {}
    for kw in KEYWORDS:
        freq[kw] = {}
        for year in YEARS:
            freq[kw][year] = (raw_counts[kw][year] / total_words[year] * 10000
                              if total_words[year] > 0 else 0)

    return raw_counts, total_words, freq


def generate_plotly_figures(freq, raw_counts, total_words, out_dir):
    """Generate all interactive plotly visualizations."""

    # ── 1. Heatmap ────────────────────────────────────────────────────────
    print("\nGenerating interactive heatmap...")

    heatmap_kws = [kw for kw in KEYWORDS if max(freq[kw].values()) > 1.0]

    def mean_year(kw):
        vals = [freq[kw][y] for y in YEARS]
        total = sum(vals)
        if total == 0:
            return 2015
        return sum(y * v for y, v in zip(YEARS, vals)) / total

    heatmap_kws.sort(key=mean_year)

    matrix = np.array([[freq[kw][y] for y in YEARS] for kw in heatmap_kws])
    row_max = matrix.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1
    matrix_norm = matrix / row_max

    hover = []
    for i, kw in enumerate(heatmap_kws):
        row = []
        for j, y in enumerate(YEARS):
            row.append(f"<b>{kw}</b><br>Year: {y}<br>"
                       f"Frequency: {freq[kw][y]:.1f} per 10k words<br>"
                       f"Raw count: {raw_counts[kw][y]}")
        hover.append(row)

    fig_hm = go.Figure(data=go.Heatmap(
        z=matrix_norm,
        x=[str(y) for y in YEARS],
        y=heatmap_kws,
        hovertext=hover,
        hoverinfo='text',
        colorscale=[
            [0.0, '#FFFFFF'], [0.15, '#FFF8E1'], [0.3, '#FFD54F'],
            [0.5, '#FF9800'], [0.7, '#E65100'], [0.85, '#BF360C'],
            [1.0, '#3E2723']
        ],
        colorbar=dict(title="Relative<br>Frequency", thickness=15, len=0.5),
        xgap=1, ygap=1,
    ))

    fig_hm.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>Cosyne Keyword Evolution (2004\u20132026)</b><br>"
                 "<sup>Frequency of key terms in conference abstracts, "
                 "normalized by row maximum</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        height=max(550, len(heatmap_kws) * 22),
        width=900,
        xaxis=dict(tickangle=-45, dtick=1, gridcolor=PAL['grid']),
        yaxis=dict(autorange='reversed'),
    )

    fig_hm.write_html(os.path.join(out_dir, "heatmap_interactive.html"),
                      include_plotlyjs='cdn')
    fig_hm.write_image(os.path.join(out_dir, "heatmap.png"), scale=2)
    print("  Saved heatmap.png + heatmap_interactive.html")

    # ── 2. AI/ML rise ─────────────────────────────────────────────────────
    print("Generating AI/ML rise chart...")

    ai_kws = ["deep learning", "RNN", "transformer", "LLM",
              "self-supervised", "foundation model", "generative model"]
    ai_colors = ['#D84315', '#E64A19', '#F4511E', '#FF5722',
                 '#FF7043', '#FF8A65', '#FFAB91']

    fig_ai = go.Figure()
    for i, kw in enumerate(ai_kws):
        vals = [freq[kw][y] for y in YEARS]
        if max(vals) > 0.2:
            smoothed = smooth(vals)
            fig_ai.add_trace(go.Scatter(
                x=YEARS, y=smoothed, name=kw, mode='lines+markers',
                line=dict(width=2.5, color=ai_colors[i % len(ai_colors)]),
                marker=dict(size=5),
                hovertemplate=(f"<b>{kw}</b><br>"
                               "%{x}: %{y:.1f} per 10k words<extra></extra>")
            ))

    add_era_annotations(fig_ai)
    fig_ai.add_annotation(x=2012, y=0.2, text="AlexNet<br>(2012)",
                          showarrow=True, arrowhead=2,
                          font=dict(size=9, color=PAL['grey']), ax=0, ay=-40)
    fig_ai.add_annotation(x=2017, y=0.3, text="Attention is<br>All You Need",
                          showarrow=True, arrowhead=2,
                          font=dict(size=9, color=PAL['grey']), ax=0, ay=-50)
    fig_ai.add_annotation(x=2022.5, y=0.5, text="ChatGPT<br>(late 2022)",
                          showarrow=True, arrowhead=2,
                          font=dict(size=9, color=PAL['grey']), ax=0, ay=-40)

    fig_ai.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>The AI Invasion</b><br>"
                 "<sup>Rise of machine learning terminology in "
                 "Cosyne abstracts</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(title="", dtick=2, range=[2003.5, 2026.5],
                   gridcolor=PAL['grid']),
        yaxis=dict(title="Frequency per 10,000 words",
                   gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)',
                    bordercolor=PAL['grid'], borderwidth=1,
                    font=dict(size=11)),
        height=500, width=850,
    )

    fig_ai.write_html(os.path.join(out_dir, "ai_rise_interactive.html"),
                      include_plotlyjs='cdn')
    fig_ai.write_image(os.path.join(out_dir, "ai_rise.png"), scale=2)
    print("  Saved ai_rise.png + ai_rise_interactive.html")

    # ── 3. Paradigm shifts ────────────────────────────────────────────────
    print("Generating paradigm shifts chart...")

    fig_ps = make_subplots(rows=1, cols=2,
                           subplot_titles=("<b>What Faded</b>",
                                           "<b>What Rose</b>"),
                           horizontal_spacing=0.1)

    faders = [("Bayesian", '#90CAF9'), ("information theory", '#64B5F6'),
              ("oscillation", '#42A5F5'), ("fMRI", '#1E88E5')]
    risers = [("manifold", '#2E7D32'), ("latent", '#43A047'),
              ("dimensionality", '#66BB6A'), ("Neuropixels", '#81C784')]

    for kw, color in faders:
        vals = smooth([freq[kw][y] for y in YEARS])
        fig_ps.add_trace(go.Scatter(
            x=YEARS, y=vals, name=kw, mode='lines+markers',
            line=dict(width=2.5, color=color, dash='dot'),
            marker=dict(size=4),
        ), row=1, col=1)

    for kw, color in risers:
        vals = smooth([freq[kw][y] for y in YEARS])
        fig_ps.add_trace(go.Scatter(
            x=YEARS, y=vals, name=kw, mode='lines+markers',
            line=dict(width=2.5, color=color),
            marker=dict(size=4),
        ), row=1, col=2)

    fig_ps.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>Paradigm Shifts</b><br>"
                 "<sup>Declining frameworks vs. emerging analytical "
                 "vocabularies</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        height=450, width=900,
        legend=dict(bgcolor='rgba(255,255,255,0.8)', font=dict(size=10)),
    )
    fig_ps.update_xaxes(dtick=3, gridcolor=PAL['grid'])
    fig_ps.update_yaxes(title_text="Freq / 10k words", gridcolor=PAL['grid'])

    fig_ps.write_html(os.path.join(out_dir, "paradigm_shifts_interactive.html"),
                      include_plotlyjs='cdn')
    fig_ps.write_image(os.path.join(out_dir, "paradigm_shifts.png"), scale=2)
    print("  Saved paradigm_shifts.png + paradigm_shifts_interactive.html")

    # ── 4. Enduring themes ────────────────────────────────────────────────
    print("Generating enduring themes chart...")

    constants = [("behavior", '#1565C0'), ("population", '#1976D2'),
                 ("plasticity", '#1E88E5'), ("circuit", '#2196F3'),
                 ("decision", '#42A5F5'), ("navigation", '#64B5F6'),
                 ("working memory", '#90CAF9')]

    fig_et = go.Figure()
    for kw, color in constants:
        vals = smooth([freq[kw][y] for y in YEARS])
        fig_et.add_trace(go.Scatter(
            x=YEARS, y=vals, name=kw, mode='lines+markers',
            line=dict(width=2.5, color=color), marker=dict(size=4),
        ))

    add_era_annotations(fig_et)
    fig_et.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>The Constants</b><br>"
                 "<sup>Enduring themes of systems neuroscience at Cosyne</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(dtick=2, range=[2003.5, 2026.5], gridcolor=PAL['grid']),
        yaxis=dict(title="Frequency per 10,000 words", gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)'),
        height=500, width=850,
    )

    fig_et.write_html(os.path.join(out_dir, "enduring_themes_interactive.html"),
                      include_plotlyjs='cdn')
    fig_et.write_image(os.path.join(out_dir, "enduring_themes.png"), scale=2)
    print("  Saved enduring_themes.png + enduring_themes_interactive.html")

    # ── 5. Experimental tech ──────────────────────────────────────────────
    print("Generating experimental tech chart...")

    tech = [("optogenetics", '#66BB6A'), ("calcium imaging", '#43A047'),
            ("Neuropixels", '#2E7D32'), ("connectomics", '#1B5E20'),
            ("fMRI", '#A5D6A7'), ("naturalistic", '#81C784')]

    fig_tech = go.Figure()
    for kw, color in tech:
        vals = smooth([freq[kw][y] for y in YEARS])
        if max(vals) > 0.2:
            fig_tech.add_trace(go.Scatter(
                x=YEARS, y=vals, name=kw, mode='lines+markers',
                line=dict(width=2.5, color=color), marker=dict(size=4),
            ))

    add_era_annotations(fig_tech)
    fig_tech.add_annotation(
        x=2018,
        y=max(smooth([freq["Neuropixels"][y] for y in YEARS])) * 0.3,
        text="Neuropixels 1.0<br>released (2017)",
        showarrow=True, arrowhead=2,
        font=dict(size=9, color=PAL['grey']), ax=30, ay=-30)

    fig_tech.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>The Tools That Shaped the Field</b><br>"
                 "<sup>Experimental technologies in Cosyne abstracts</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(dtick=2, range=[2003.5, 2026.5], gridcolor=PAL['grid']),
        yaxis=dict(title="Frequency per 10,000 words", gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)'),
        height=500, width=850,
    )

    fig_tech.write_html(os.path.join(out_dir,
                        "experimental_tech_interactive.html"),
                        include_plotlyjs='cdn')
    fig_tech.write_image(os.path.join(out_dir, "experimental_tech.png"),
                         scale=2)
    print("  Saved experimental_tech.png + experimental_tech_interactive.html")

    # ── 6. Topic share stacked area ───────────────────────────────────────
    print("Generating topic share evolution...")

    cat_freq = {}
    for cat, kw_list in CATEGORIES.items():
        cat_freq[cat] = [sum(freq[kw][y] for kw in kw_list) for y in YEARS]

    cat_colors = {
        'AI/ML Methods': PAL['red'],
        'Core Concepts': PAL['blue'],
        'Experimental Tech': PAL['green'],
        'Model Systems': PAL['purple'],
        'Emerging Topics': PAL['orange'],
    }

    fig_stack = go.Figure()
    for cat in reversed(list(CATEGORIES.keys())):
        fig_stack.add_trace(go.Scatter(
            x=YEARS, y=cat_freq[cat], name=cat,
            mode='lines', stackgroup='one', groupnorm='percent',
            line=dict(width=0.5, color=cat_colors[cat]),
        ))

    fig_stack.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>How Cosyne Topics Have Shifted</b><br>"
                 "<sup>Relative share of topic categories across "
                 "22 years</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(dtick=2, range=[2003.5, 2026.5], gridcolor=PAL['grid']),
        yaxis=dict(title="Share of total keyword frequency (%)",
                   range=[0, 100], gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)', traceorder='reversed'),
        height=500, width=850,
    )

    fig_stack.write_html(os.path.join(out_dir,
                         "topic_share_interactive.html"),
                         include_plotlyjs='cdn')
    fig_stack.write_image(os.path.join(out_dir, "topic_share.png"), scale=2)
    print("  Saved topic_share.png + topic_share_interactive.html")

    # ── 7. Conference growth bar chart ────────────────────────────────────
    print("Generating conference growth chart...")

    wc = [total_words[y] for y in YEARS]
    locations = {
        2004: 'Cold Spring Harbor',
        2005: 'Salt Lake City', 2006: 'Salt Lake City',
        2007: 'Salt Lake City', 2008: 'Salt Lake City',
        2009: 'Salt Lake City', 2010: 'Salt Lake City',
        2011: 'Salt Lake City', 2012: 'Salt Lake City',
        2013: 'Salt Lake City', 2014: 'Salt Lake City',
        2015: 'Salt Lake City', 2016: 'Salt Lake City',
        2017: 'Salt Lake City',
        2018: 'Denver', 2019: 'Lisbon', 2020: 'Denver',
        2021: 'Virtual', 2022: 'Lisbon', 2023: 'Montreal',
        2024: 'Lisbon', 2025: 'Montreal', 2026: 'Lisbon',
    }
    loc_colors = {
        'Cold Spring Harbor': PAL['indigo'],
        'Salt Lake City': PAL['blue'],
        'Denver': PAL['teal'],
        'Lisbon': PAL['red'],
        'Virtual': PAL['grey'],
        'Montreal': PAL['green'],
    }

    fig_growth = go.Figure()

    # Create one trace per location for proper legend
    for loc, color in loc_colors.items():
        years_for_loc = [y for y in YEARS if locations[y] == loc]
        wc_for_loc = [total_words[y] for y in years_for_loc]
        fig_growth.add_trace(go.Bar(
            x=years_for_loc, y=wc_for_loc, name=loc,
            marker_color=color,
            hovertemplate=("<b>%{x}</b> (" + loc + ")<br>"
                           "Program: %{y:,.0f} words<extra></extra>"),
        ))

    fig_growth.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>Cosyne Through the Years</b><br>"
                 "<sup>Conference size (program book word count) "
                 "by location</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(dtick=1, tickangle=-45, gridcolor=PAL['grid']),
        yaxis=dict(title="Total words in program book",
                   gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)', title="Location"),
        height=450, width=900,
        barmode='overlay', bargap=0.15,
    )

    events = {
        2004: ("1st Cosyne", -60), 2008: ("Gender<br>co-chairs", -50),
        2019: ("1st Lisbon", -50), 2021: ("COVID<br>virtual", -40),
        2024: ("20th<br>anniversary", -50),
    }
    for y, (text, ay) in events.items():
        fig_growth.add_annotation(
            x=y, y=total_words[y], text=text,
            showarrow=True, arrowhead=2, ax=0, ay=ay,
            font=dict(size=9, color=PAL['red']))

    fig_growth.write_html(os.path.join(out_dir,
                          "conference_growth_interactive.html"),
                          include_plotlyjs='cdn')
    fig_growth.write_image(os.path.join(out_dir, "conference_growth.png"),
                           scale=2)
    print("  Saved conference_growth.png + conference_growth_interactive.html")

    # ── 8. Emerging topics with projections ───────────────────────────────
    print("Generating emerging topics & prediction chart...")

    emerging = [
        ("interpretability", PAL['red']),
        ("neuromodulation", PAL['orange']),
        ("compositionality", PAL['gold']),
        ("naturalistic", PAL['green']),
        ("dendritic", PAL['teal']),
        ("connectomics", PAL['blue']),
        ("embodiment", PAL['purple']),
    ]

    fig_em = go.Figure()
    for kw, color in emerging:
        vals = [freq[kw][y] for y in YEARS]
        smoothed = smooth(vals)
        fig_em.add_trace(go.Scatter(
            x=YEARS, y=smoothed, name=kw, mode='lines+markers',
            line=dict(width=2.5, color=color), marker=dict(size=4),
        ))

        # Linear extrapolation from last 4 years
        recent = smoothed[-4:]
        slope = np.polyfit(range(4), recent, 1)[0]
        pred_27 = max(0, smoothed[-1] + slope)
        pred_28 = max(0, smoothed[-1] + 2 * slope)
        fig_em.add_trace(go.Scatter(
            x=[2026, 2027, 2028], y=[smoothed[-1], pred_27, pred_28],
            mode='lines', line=dict(width=1.5, color=color, dash='dash'),
            showlegend=False, opacity=0.5,
            hovertemplate=(f"<b>{kw}</b> (projected)<br>"
                           "%{x}: %{y:.1f}<extra></extra>")
        ))

    fig_em.add_vrect(x0=2026.5, x1=2028.5, fillcolor="rgba(0,0,0,0.04)",
                     line_width=0, layer="below")
    fig_em.add_annotation(x=2027.5, y=1.02, yref="paper",
                          text="<b>Projected</b>", showarrow=False,
                          font=dict(size=10, color=PAL['grey']))

    fig_em.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="<b>Where the Field Is Heading</b><br>"
                 "<sup>Emerging topics with trend projections to 2028</sup>",
            x=0.5, xanchor='center', font=dict(size=18)),
        xaxis=dict(dtick=2, range=[2003.5, 2028.5], gridcolor=PAL['grid']),
        yaxis=dict(title="Frequency per 10,000 words",
                   gridcolor=PAL['grid']),
        legend=dict(bgcolor='rgba(255,255,255,0.8)'),
        height=500, width=900,
    )

    fig_em.write_html(os.path.join(out_dir,
                      "emerging_prediction_interactive.html"),
                      include_plotlyjs='cdn')
    fig_em.write_image(os.path.join(out_dir, "emerging_prediction.png"),
                       scale=2)
    print("  Saved emerging_prediction.png + "
          "emerging_prediction_interactive.html")

    return matrix_norm, heatmap_kws, cat_freq


def generate_matplotlib_panels(freq, matrix_norm, heatmap_kws, cat_freq,
                                out_dir):
    """Generate standalone matplotlib figure panels."""
    print("\nGenerating standalone matplotlib panels...")

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Georgia', 'Times New Roman', 'DejaVu Serif'],
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': '#FAFAF8',
        'axes.facecolor': '#FAFAF8',
        'savefig.facecolor': '#FAFAF8',
    })

    # Heatmap panel
    fig, ax = plt.subplots(figsize=(14, max(8, len(heatmap_kws) * 0.35)))
    cmap = LinearSegmentedColormap.from_list("cosyne", [
        "#FFFFFF", "#FFF8E1", "#FFD54F", "#FF9800",
        "#E65100", "#BF360C", "#3E2723"])
    im = ax.imshow(matrix_norm, aspect='auto', cmap=cmap,
                   interpolation='nearest')
    ax.set_xticks(range(len(YEARS)))
    ax.set_xticklabels([str(y) for y in YEARS], rotation=45, ha='right',
                       fontsize=8)
    ax.set_yticks(range(len(heatmap_kws)))
    ax.set_yticklabels(heatmap_kws, fontsize=8)
    ax.set_title("Cosyne Keyword Evolution (2004\u20132026)",
                 fontsize=14, fontweight='bold', pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Relative frequency", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "heatmap_static.png"), dpi=200)
    plt.close(fig)
    print("  Saved heatmap_static.png")


def print_trend_analysis(freq):
    """Print trend analysis and predictions to stdout."""
    print("\n" + "=" * 70)
    print("TREND ANALYSIS & PREDICTIONS")
    print("=" * 70)

    slopes = {}
    for kw in KEYWORDS:
        vals = [freq[kw][y] for y in range(2022, 2027)]
        if len(vals) == 5:
            slope = np.polyfit(range(5), vals, 1)[0]
            slopes[kw] = slope

    print("\nFASTEST GROWING (2022-2026 trend):")
    for kw, s in sorted(slopes.items(), key=lambda x: -x[1])[:10]:
        current = freq[kw][2026]
        print(f"  {kw:>25s}: slope={s:+.2f}/yr, current={current:.1f}")

    print("\nFASTEST DECLINING:")
    for kw, s in sorted(slopes.items(), key=lambda x: x[1])[:10]:
        current = freq[kw][2026]
        print(f"  {kw:>25s}: slope={s:-.2f}/yr, current={current:.1f}")

    print("\nPREDICTED HOT TOPICS FOR 2027-2028:")
    for kw, s in sorted(slopes.items(), key=lambda x: -x[1])[:8]:
        pred_27 = freq[kw][2026] + s
        pred_28 = freq[kw][2026] + 2 * s
        print(f"  {kw:>25s}: 2026={freq[kw][2026]:.1f} "
              f"-> 2027~{pred_27:.1f} -> 2028~{pred_28:.1f}")


def main():
    parser = argparse.ArgumentParser(
        description="Cosyne Keyword Evolution Analysis (2004-2026)")
    parser.add_argument("--data-dir", default="data",
                        help="Directory containing cosyne_YYYY.txt files "
                             "(default: data)")
    parser.add_argument("--out-dir", default="figures",
                        help="Output directory for figures "
                             "(default: figures)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    raw_counts, total_words, freq = compute_frequencies(args.data_dir)

    # Save raw data as JSON
    with open(os.path.join(args.out_dir, "keyword_data.json"), "w") as f:
        json.dump({"years": YEARS, "raw_counts": raw_counts,
                   "frequencies": freq, "total_words": total_words},
                  f, indent=2)

    matrix_norm, heatmap_kws, cat_freq = generate_plotly_figures(
        freq, raw_counts, total_words, args.out_dir)
    generate_matplotlib_panels(freq, matrix_norm, heatmap_kws, cat_freq,
                                args.out_dir)
    print_trend_analysis(freq)

    print(f"\nAll outputs saved to {args.out_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()
