"""
app.py
------
Dashboard Portofolio Streamlit — Workshop Kecerdasan Komputasional
Oleh: Aisha Sabina (3123600058)

Membaca data terstruktur dari `data/notebooks_data.json` dan gambar output
dari `assets/images/` tanpa menjalankan ulang notebook atau training model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
DATA_FILE = ROOT_DIR / "data" / "notebooks_data.json"

# Palet warna editorial selaras dengan warm off-white & blue-to-pink ambient glow
INK_DARK = "#1E1B18"
INK_MUTED = "#5C564E"
ACCENT_BLUE = "#3B6FD8"
ACCENT_ROSE = "#C95B82"
ACCENT_TEAL = "#2A8C82"
ACCENT_AMBER = "#C77D28"
PALETTE = [ACCENT_BLUE, ACCENT_ROSE, ACCENT_TEAL, ACCENT_AMBER, "#6B5CA5", "#3A5A40"]


st.set_page_config(
    page_title="Aisha Sabina · Portofolio Kecerdasan Komputasional",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_editorial_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-paper: #FAF9F6;
            --ink: #1E1B18;
            --ink-muted: #5C564E;
            --card-bg: rgba(255, 255, 255, 0.72);
            --card-border: rgba(30, 27, 24, 0.09);
        }

        /* Latar belakang warm off-white + soft grainy blue-to-pink ambient glow */
        .stApp {
            background-color: #FAF9F6 !important;
            background-image:
                radial-gradient(circle at 12% 14%, rgba(173, 206, 250, 0.42) 0%, rgba(173, 206, 250, 0) 44%),
                radial-gradient(circle at 88% 18%, rgba(246, 189, 214, 0.42) 0%, rgba(246, 189, 214, 0) 46%),
                radial-gradient(circle at 52% 88%, rgba(212, 224, 248, 0.30) 0%, rgba(212, 224, 248, 0) 52%);
            background-attachment: fixed;
            color: #1E1B18;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Subtle paper grain overlay */
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            opacity: 0.032;
            z-index: 0;
            background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)'/%3E%3C/svg%3E");
        }

        /* Hilangkan bar header gelap bawaan Streamlit */
        header[data-testid="stHeader"] {
            background: transparent !important;
            box-shadow: none !important;
        }
        div[data-testid="stToolbar"] {
            background: transparent !important;
        }

        /* Sidebar frosted-paper */
        section[data-testid="stSidebar"] {
            background: rgba(250, 249, 246, 0.86) !important;
            backdrop-filter: blur(16px);
            border-right: 1px solid rgba(30, 27, 24, 0.09);
        }
        /* Jangan override font-family dengan wildcard (*) agar ikon Material Symbols tidak rusak */
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] li {
            color: #1E1B18;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        /* Pastikan ikon collapse/expand sidebar tetap memakai font Material Symbols */
        [data-testid="stIconMaterial"],
        [data-testid="stSidebarCollapseButton"] span,
        [data-testid="stExpandSidebarButton"] span {
            font-family: "Material Symbols Rounded" !important;
            color: #1E1B18 !important;
        }

        /* Spasi & tampilan rapi untuk menu navigasi radio di sidebar */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 0.48rem !important;
            padding-top: 0.25rem;
            padding-bottom: 0.25rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            padding: 0.56rem 0.72rem !important;
            border-radius: 10px !important;
            border: 1px solid transparent !important;
            margin: 0 !important;
            transition: background-color 0.16s ease, border-color 0.16s ease;
            align-items: center !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: rgba(30, 27, 24, 0.05) !important;
            border-color: rgba(30, 27, 24, 0.08) !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: rgba(255, 255, 255, 0.88) !important;
            border-color: rgba(59, 111, 216, 0.26) !important;
            box-shadow: 0 2px 8px rgba(30, 27, 24, 0.04);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 0.88rem !important;
            line-height: 1.4 !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            font-weight: 600 !important;
            color: #1E1B18 !important;
        }

        /* Tipografi Editorial */
        h1, h2, .editorial-serif {
            font-family: 'Instrument Serif', Georgia, serif !important;
            color: #1E1B18 !important;
            font-weight: 400 !important;
            letter-spacing: -0.015em;
        }
        h3, h4 {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: #1E1B18 !important;
            font-weight: 600 !important;
        }
        p, li, span, label {
            color: #1E1B18;
        }
        .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Kartu Frosted-Paper */
        .frosted-card {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(30, 27, 24, 0.09);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 6px 24px rgba(30, 27, 24, 0.04);
            margin-bottom: 1rem;
        }
        .kpi-card {
            background: rgba(255, 255, 255, 0.76);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(30, 27, 24, 0.09);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 16px rgba(30, 27, 24, 0.03);
            height: 100%;
        }
        .kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #5C564E;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 1.85rem;
            line-height: 1.1;
            color: #1E1B18;
        }
        .eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #5C564E;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: clamp(2.3rem, 4.2vw, 3.6rem);
            line-height: 1.05;
            color: #1E1B18;
            margin: 0.15rem 0 0.75rem 0;
        }
        .hero-sub {
            font-size: 1.02rem;
            line-height: 1.65;
            color: #46413B;
            max-width: 72ch;
        }
        .pill {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #1E1B18;
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid rgba(30, 27, 24, 0.14);
            border-radius: 999px;
            padding: 0.24rem 0.7rem;
            margin: 0.18rem 0.25rem 0.18rem 0;
        }
        .cat-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #3B6FD8;
            background: rgba(59, 111, 216, 0.09);
            border: 1px solid rgba(59, 111, 216, 0.22);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
        }
        .gallery-caption {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.86rem;
            color: #46413B;
            margin-top: 0.45rem;
            line-height: 1.45;
        }

        /* Rapikan tombol Streamlit agar senada dengan editorial theme */
        .stButton > button {
            background: rgba(255, 255, 255, 0.82);
            color: #1E1B18;
            border: 1px solid rgba(30, 27, 24, 0.16);
            border-radius: 10px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 500;
            transition: all 0.18s ease;
        }
        .stButton > button:hover {
            background: #1E1B18;
            color: #FAF9F6;
            border-color: #1E1B18;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_portfolio_data() -> dict[str, Any]:
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_editorial_plotly_layout(fig: go.Figure, title: str = "") -> go.Figure:
    """Pastikan seluruh teks, angka, dan legenda grafik Plotly berkontras gelap (#1E1B18)."""
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color=INK_DARK),
            x=0.01,
        ),
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK_DARK),
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.55)",
        legend=dict(
            font=dict(color=INK_DARK, size=11),
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="rgba(30,27,24,0.1)",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=36, r=24, t=56, b=40),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK_DARK, bordercolor=INK_DARK),
    )
    fig.update_xaxes(
        tickfont=dict(color=INK_DARK, size=11),
        title_font=dict(color=INK_DARK, size=12),
        gridcolor="rgba(30,27,24,0.08)",
        linecolor="rgba(30,27,24,0.20)",
    )
    fig.update_yaxes(
        tickfont=dict(color=INK_DARK, size=11),
        title_font=dict(color=INK_DARK, size=12),
        gridcolor="rgba(30,27,24,0.08)",
        linecolor="rgba(30,27,24,0.20)",
    )
    return fig


def render_comparison_chart(table_spec: dict[str, Any]) -> None:
    df = pd.DataFrame(table_spec.get("rows", []))
    if df.empty:
        return

    chart_type = table_spec.get("chart_type", "bar")
    title = table_spec.get("title", "Perbandingan Metrik")
    x_col = table_spec.get("x")
    y_cols = table_spec.get("y", [])
    color_col = table_spec.get("color")

    if chart_type == "table_only" or not x_col or not y_cols:
        st.markdown(f"**{title}**")
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    if chart_type == "grouped_bar" and color_col:
        fig = px.bar(
            df,
            x=x_col,
            y=y_cols[0],
            color=color_col,
            barmode="group",
            color_discrete_sequence=PALETTE,
        )
    elif chart_type == "line":
        fig = go.Figure()
        for idx, yc in enumerate(y_cols):
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=df[yc],
                    mode="lines+markers",
                    name=yc,
                    line=dict(width=2.5, color=PALETTE[idx % len(PALETTE)]),
                    marker=dict(size=7),
                )
            )
        fig.update_xaxes(title_text=x_col)
        fig.update_yaxes(title_text="Nilai Metrik")
    else:
        fig = go.Figure()
        for idx, yc in enumerate(y_cols):
            fig.add_trace(
                go.Bar(
                    x=df[x_col],
                    y=df[yc],
                    name=yc,
                    marker_color=PALETTE[idx % len(PALETTE)],
                )
            )
        fig.update_layout(barmode="group")
        fig.update_xaxes(title_text=x_col)
        fig.update_yaxes(title_text="Nilai")

    fig = apply_editorial_plotly_layout(fig, title=title)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    with st.expander(f"Lihat Tabel Data: {title}", expanded=False):
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_training_curves(training_runs: list[dict[str, Any]]) -> None:
    if not training_runs:
        return
    st.markdown("### Kurva Pelatihan Interaktif (Per Epoch)")
    run_names = [r["name"] for r in training_runs]
    selected_name = (
        st.selectbox("Pilih Skenario Pelatihan:", run_names, key=f"run_sel_{run_names[0]}")
        if len(run_names) > 1
        else run_names[0]
    )
    run = next(r for r in training_runs if r["name"] == selected_name)
    df_ep = pd.DataFrame(run["epochs"])
    if df_ep.empty:
        return

    col1, col2 = st.columns(2)
    with col1:
        if "accuracy" in df_ep.columns or "val_accuracy" in df_ep.columns:
            fig_acc = go.Figure()
            if "accuracy" in df_ep.columns:
                fig_acc.add_trace(
                    go.Scatter(
                        x=df_ep["epoch"],
                        y=df_ep["accuracy"],
                        mode="lines+markers",
                        name="Training Accuracy",
                        line=dict(color=ACCENT_BLUE, width=2.5),
                    )
                )
            if "val_accuracy" in df_ep.columns:
                fig_acc.add_trace(
                    go.Scatter(
                        x=df_ep["epoch"],
                        y=df_ep["val_accuracy"],
                        mode="lines+markers",
                        name="Validation Accuracy",
                        line=dict(color=ACCENT_ROSE, width=2.5),
                    )
                )
            fig_acc.update_xaxes(title_text="Epoch")
            fig_acc.update_yaxes(title_text="Accuracy")
            fig_acc = apply_editorial_plotly_layout(fig_acc, title=f"Akurasi — {selected_name}")
            st.plotly_chart(fig_acc, use_container_width=True, theme=None)

    with col2:
        if "loss" in df_ep.columns or "val_loss" in df_ep.columns:
            fig_loss = go.Figure()
            if "loss" in df_ep.columns:
                fig_loss.add_trace(
                    go.Scatter(
                        x=df_ep["epoch"],
                        y=df_ep["loss"],
                        mode="lines+markers",
                        name="Training Loss",
                        line=dict(color=ACCENT_TEAL, width=2.5),
                    )
                )
            if "val_loss" in df_ep.columns:
                fig_loss.add_trace(
                    go.Scatter(
                        x=df_ep["epoch"],
                        y=df_ep["val_loss"],
                        mode="lines+markers",
                        name="Validation Loss",
                        line=dict(color=ACCENT_AMBER, width=2.5),
                    )
                )
            fig_loss.update_xaxes(title_text="Epoch")
            fig_loss.update_yaxes(title_text="Loss")
            fig_loss = apply_editorial_plotly_layout(fig_loss, title=f"Loss — {selected_name}")
            st.plotly_chart(fig_loss, use_container_width=True, theme=None)


def render_overview_page(data: dict[str, Any]) -> None:
    portfolio = data["portfolio"]
    notebooks = data["notebooks"]

    st.markdown(
        f"""
        <div class="frosted-card">
            <div class="eyebrow">PORTOFOLIO AKADEMIK · {portfolio['author'].upper()} · NIM {portfolio['nim']}</div>
            <div class="hero-title">Workshop Kecerdasan Komputasional</div>
            <p class="hero-sub">
                Dokumentasi terkurasi dari <strong>{portfolio['total_notebooks']} modul eksperimen</strong>
                neural network, deep learning, computer vision, dan pemrosesan sekuens/NLP.
                Seluruh metrik, grafik interaktif, dan <strong>{portfolio['total_images']} visualisasi hasil</strong>
                diekstrak langsung dari output notebook tanpa menjalankan ulang pelatihan model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    all_libs = sorted({lib.split(".")[0] for nb in notebooks for lib in nb["libraries"]})
    kpis = [
        ("Total Modul", f"{portfolio['total_notebooks']} Notebook"),
        ("Visualisasi Output", f"{portfolio['total_images']} Gambar"),
        ("Klaster Topik", f"{len(portfolio['categories'])} Kategori"),
        ("Library Inti", f"{len(all_libs)} Paket"),
    ]
    for col, (lbl, val) in zip((k1, k2, k3, k4), kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Grafik Ringkasan Struktur Eksperimen per Notebook
    overview_df = pd.DataFrame(
        [
            {
                "Modul": nb["menu_label"].split("·")[-1].strip(),
                "Code Cells": nb["cell_stats"]["code_cells"],
                "Markdown Cells": nb["cell_stats"]["markdown_cells"],
                "Visualisasi": nb["cell_stats"]["image_count"],
                "Kategori": nb["category"],
            }
            for nb in notebooks
        ]
    )
    fig_ov = go.Figure()
    fig_ov.add_trace(
        go.Bar(
            x=overview_df["Modul"],
            y=overview_df["Code Cells"],
            name="Code Cells",
            marker_color=ACCENT_BLUE,
        )
    )
    fig_ov.add_trace(
        go.Bar(
            x=overview_df["Modul"],
            y=overview_df["Markdown Cells"],
            name="Markdown Cells",
            marker_color=ACCENT_TEAL,
        )
    )
    fig_ov.add_trace(
        go.Bar(
            x=overview_df["Modul"],
            y=overview_df["Visualisasi"],
            name="Output Gambar",
            marker_color=ACCENT_ROSE,
        )
    )
    fig_ov.update_layout(barmode="group")
    fig_ov.update_xaxes(tickangle=-25)
    fig_ov = apply_editorial_plotly_layout(fig_ov, title="Komposisi Sel & Visualisasi di Seluruh Modul")

    st.markdown('<div class="frosted-card">', unsafe_allow_html=True)
    st.plotly_chart(fig_ov, use_container_width=True, theme=None)
    st.markdown("</div>", unsafe_allow_html=True)

    # Direktori Modul
    st.markdown("## Indeks Modul Eksperimen")
    selected_cat = st.selectbox(
        "Filter berdasarkan kategori:",
        ["Semua Kategori"] + portfolio["categories"],
    )

    filtered = [
        nb for nb in notebooks
        if selected_cat == "Semua Kategori" or nb["category"] == selected_cat
    ]

    for i in range(0, len(filtered), 2):
        cols = st.columns(2)
        for col, nb in zip(cols, filtered[i : i + 2]):
            with col:
                top_metric = (
                    f"{nb['headline_metrics'][0]['label']}: {nb['headline_metrics'][0]['value']}"
                    if nb["headline_metrics"]
                    else f"{nb['cell_stats']['total_cells']} cells"
                )
                st.markdown(
                    f"""
                    <div class="frosted-card">
                        <span class="cat-badge">{nb['category']}</span>
                        <h3 style="margin: 0.6rem 0 0.35rem 0;">{nb['menu_label']}</h3>
                        <p style="color:#46413B; font-size:0.93rem; line-height:1.55; min-height:3.2rem;">
                            {nb['short_desc']}
                        </p>
                        <div class="mono" style="font-size:0.78rem; color:#5C564E; margin-top:0.5rem;">
                            {top_metric} · {nb['cell_stats']['image_count']} visualisasi
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Buka {nb['menu_label']}", key=f"jump_{nb['slug']}", use_container_width=True):
                    st.session_state["active_menu"] = nb["menu_label"]
                    st.rerun()


def render_notebook_page(nb: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="frosted-card">
            <div class="eyebrow">{nb['category']} · FILE: {nb['filename']}</div>
            <div class="hero-title" style="font-size: clamp(2rem, 3.4vw, 2.9rem);">{nb['title']}</div>
            <p class="hero-sub">{nb['short_desc']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Headline KPI Metrics
    if nb["headline_metrics"]:
        mcols = st.columns(len(nb["headline_metrics"]))
        for col, hm in zip(mcols, nb["headline_metrics"]):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{hm['label']}</div>
                        <div class="kpi-value" style="font-size:1.55rem;">{hm['value']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("<br>", unsafe_allow_html=True)

    # Ringkasan Eksperimen, Dataset, Metode, dan Tools/API
    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        findings_html = "".join(f"<li style='margin-bottom:0.4rem;'>{f}</li>" for f in nb["key_findings"])
        st.markdown(
            f"""
            <div class="frosted-card">
                <div class="eyebrow">RINGKASAN EKSPERIMEN & METODOLOGI</div>
                <p><strong>Dataset:</strong><br>{nb['dataset']}</p>
                <p><strong>Metode:</strong><br>{nb['method']}</p>
                <p><strong>Temuan Utama:</strong></p>
                <ul style="padding-left:1.2rem; margin-bottom:0;">{findings_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        pills_html = "".join(f'<span class="pill">{lib}</span>' for lib in nb["libraries"])
        stats = nb["cell_stats"]
        st.markdown(
            f"""
            <div class="frosted-card">
                <div class="eyebrow">TOOLS, LIBRARY & API</div>
                <div style="margin-bottom:1rem;">{pills_html}</div>
                <div class="eyebrow">METADATA NOTEBOOK</div>
                <div class="mono" style="font-size:0.84rem; line-height:1.75; color:#1E1B18;">
                    Total Cells &nbsp;&nbsp;&nbsp;: {stats['total_cells']}<br>
                    Code Cells &nbsp;&nbsp;&nbsp;&nbsp;: {stats['code_cells']}<br>
                    Markdown Cells : {stats['markdown_cells']}<br>
                    Output Gambar &nbsp;: {stats['image_count']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Perbandingan Metrik & Visualisasi Interaktif Plotly
    if nb["comparison_tables"] or nb["training_runs"]:
        st.markdown("## Perbandingan Metrik & Visualisasi Interaktif")
        if nb["training_runs"]:
            st.markdown('<div class="frosted-card">', unsafe_allow_html=True)
            render_training_curves(nb["training_runs"])
            st.markdown("</div>", unsafe_allow_html=True)

        for tbl in nb["comparison_tables"]:
            st.markdown('<div class="frosted-card">', unsafe_allow_html=True)
            render_comparison_chart(tbl)
            st.markdown("</div>", unsafe_allow_html=True)

    # Log Penting (jika ada)
    if nb["important_logs"]:
        with st.expander("Log & Laporan Evaluasi Notebook", expanded=False):
            for idx, log_txt in enumerate(nb["important_logs"], start=1):
                st.caption(f"Output Log #{idx}")
                st.code(log_txt, language="text")

    # Galeri Visualisasi Output Notebook
    st.markdown("## Galeri Output Visualisasi Notebook")
    images = nb["images"]
    if not images:
        st.info("Notebook ini berfokus pada evaluasi metrik numerik dan tidak menghasilkan output gambar.")
    else:
        ncols = 1 if len(images) == 1 else 2
        for i in range(0, len(images), ncols):
            gcols = st.columns(ncols)
            for col, img_item in zip(gcols, images[i : i + ncols]):
                img_abs = ROOT_DIR / img_item["path"]
                with col:
                    st.markdown('<div class="frosted-card">', unsafe_allow_html=True)
                    if img_abs.exists():
                        st.image(str(img_abs), use_container_width=True)
                    else:
                        st.warning(f"Gambar tidak ditemukan: {img_item['path']}")
                    st.markdown(
                        f'<div class="gallery-caption">{img_item["caption"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_editorial_css()
    if not DATA_FILE.exists():
        st.error("File `data/notebooks_data.json` belum ditemukan. Jalankan `python extract_notebooks.py` terlebih dahulu.")
        st.stop()

    data = load_portfolio_data()
    notebooks = data["notebooks"]
    overview_label = "00 · Overview & Portofolio"
    menu_options = [overview_label] + [nb["menu_label"] for nb in notebooks]

    if "active_menu" not in st.session_state or st.session_state["active_menu"] not in menu_options:
        st.session_state["active_menu"] = overview_label

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div class="eyebrow">PORTOFOLIO WORKSHOP</div>
                <div class="editorial-serif" style="font-size:1.75rem; line-height:1.1;">Aisha Sabina</div>
                <div class="mono" style="font-size:0.78rem; color:#5C564E; margin-top:0.2rem;">
                    NIM 3123600058 · 4 D4 IT B
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        selected_menu = st.radio(
            "Navigasi Modul",
            options=menu_options,
            key="active_menu",
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown(
            "<div class='mono' style='font-size:0.72rem; color:#5C564E;'>"
            "Static Extraction Mode · No Model Retraining</div>",
            unsafe_allow_html=True,
        )

    if selected_menu == overview_label:
        render_overview_page(data)
    else:
        nb_match = next(nb for nb in notebooks if nb["menu_label"] == selected_menu)
        render_notebook_page(nb_match)


if __name__ == "__main__":
    main()
