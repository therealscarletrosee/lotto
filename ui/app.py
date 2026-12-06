"""
ui/app.py
---------
Lottery Quantitative Research Platform — Streamlit UI

⚠️  CRITICAL DISCLAIMER ⚠️
═══════════════════════════════════════════════════════════════════════════════
Lottery outcomes are random and independent events governed purely by chance.
This platform performs STATISTICAL ANALYSIS AND SIMULATION ONLY.
It does NOT guarantee, predict, or improve your odds of winning any lottery.
Past patterns are NOT indicative of future results.
Use this tool for educational and research purposes only.
═══════════════════════════════════════════════════════════════════════════════

Run:  streamlit run ui/app.py
"""

import sys
import os

# ── Path resolution (works whether run from root or ui/) ─────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date

from data.loader import (
    load_from_records,
    merge_draws,
    load_from_csv,
    load_from_manual_entry,
    get_game_names,
    get_number_pool,
)
from data.cleaner import filter_by_game, filter_by_date_range, integrity_report
from features.feature_engineering import (
    engineer_features,
    get_feature_columns,
    compute_number_frequencies,
    compute_gap_per_number,
)
from models.markov_model import MarkovModel
from models.clustering import DrawClusterer
from models.poisson_model import PoissonModel
from generator.combination_engine import CombinationEngine, combo_feature_dict
from generator.wheeling import (
    full_wheel, abbreviated_wheel, key_number_wheel,
    tickets_to_dataframe, check_ticket_hits,
)
from data.pcso_fetcher import (
    fetch_results, get_game_options, parse_pasted_results,
    FALLBACK_GAMES, PCSOFetchError, PCSO_URL,
)
from analytics.hot_cold import compute_hot_cold, compute_cold_streak, compute_frequency_timeline

class _TabStop(Exception):
    """Used to exit a tab block early without stopping the whole app."""
    pass


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Lottery QR Platform",
    page_icon="🎰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom dark theme CSS ─────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3, .stMetric label {
        font-family: 'Space Mono', monospace;
    }
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; color: #e6edf3; }

    .disclaimer-box {
        background: linear-gradient(135deg, #ff000015, #ff450010);
        border: 1px solid #f85149;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 16px;
        color: #f85149;
        font-size: 0.82rem;
        font-family: 'Space Mono', monospace;
    }
    .combo-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .number-pill {
        display: inline-block;
        background: #1f6feb;
        color: white;
        border-radius: 50%;
        width: 36px; height: 36px;
        line-height: 36px;
        text-align: center;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 3px;
    }
    .score-bar { height: 6px; border-radius: 3px; background: #238636; margin-top: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

DISCLAIMER_HTML = """
<div class="disclaimer-box">
⚠️ RESEARCH TOOL ONLY — Lottery outcomes are statistically independent random events.
This platform performs historical analysis and simulation. It does <strong>NOT</strong>
predict or improve odds of winning. Results shown are for educational purposes only.
</div>
"""


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        "raw_df": None,
        "filtered_df": None,
        "feature_df": None,
        "pool": None,
        "markov": None,
        "clusterer": None,
        "poisson": None,
        "lstm_model": None,
        "top_combinations": None,
        "backtest_results": None,
        "wheel_tickets": None,
        "result_check_results": None,
        "pcso_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — Data Ingestion + Game Selection
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎰 Lottery QR Platform")
    st.markdown("---")
    st.markdown("### 📂 Data Source")

    data_source = st.radio(
        "Input method", ["Upload CSV", "Manual Entry", "Use Example Data"], index=2
    )

    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload draw history CSV", type=["csv"])
        if uploaded and st.button("Load CSV"):
            try:
                df = load_from_csv(uploaded.read())
                st.session_state.raw_df = df
                st.success(f"✅ Loaded {len(df)} draws.")
            except Exception as e:
                st.error(f"❌ {e}")

    elif data_source == "Manual Entry":
        with st.form("manual_entry"):
            game = st.text_input("Game Name", "Lotto 6/42")
            draw_dt = st.date_input("Draw Date", value=date.today())
            nums = st.text_input("Winning Numbers (dash-separated)", "3-15-22-31-38-42")
            submitted = st.form_submit_button("Add Draw")
        if submitted:
            try:
                df = load_from_manual_entry(
                    game, str(draw_dt), nums, st.session_state.raw_df
                )
                st.session_state.raw_df = df
                st.success("✅ Entry added.")
            except Exception as e:
                st.error(f"❌ {e}")

    else:  # Example data
        if st.button("Load Example Dataset"):
            example_path = os.path.join(ROOT, "example_data.csv")
            try:
                with open(example_path, "r") as f:
                    df = load_from_csv(f.read())
                st.session_state.raw_df = df
                st.success(f"✅ Loaded {len(df)} example draws.")
            except Exception as e:
                st.error(f"❌ Could not load example: {e}")

    # ── Game filter ───────────────────────────────────────────────────────────
    if st.session_state.raw_df is not None:
        st.markdown("---")
        st.markdown("### 🎯 Game Filter")
        games = get_game_names(st.session_state.raw_df)
        selected_game = st.selectbox("Select game", games)

        df_game = filter_by_game(st.session_state.raw_df, selected_game)

        min_d = df_game["draw_date"].min().date()
        max_d = df_game["draw_date"].max().date()
        date_range = st.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )

        if len(date_range) == 2:
            df_filt = filter_by_date_range(
                df_game, str(date_range[0]), str(date_range[1])
            )
        else:
            df_filt = df_game

        st.session_state.filtered_df = df_filt

        pool = get_number_pool(df_filt)
        st.session_state.pool = pool
        pick = st.number_input(
            "Numbers per draw (pick)", min_value=2, max_value=10, value=6
        )

        st.markdown(f"**Draws loaded:** {len(df_filt)}")
        st.markdown(f"**Pool:** {min(pool)}–{max(pool)}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs(
    [
        "📊 Overview",
        "🌡️ Hot & Cold",
        "🎯 Coverage Wheel",
        "✅ Result Checker",
        "📈 Analysis",
        "🤖 Models",
        "🎲 Generator",
        "🔁 Backtest",
        "📤 Export",
        "🌐 PCSO Results",
    ]
)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 0: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("📊 Dataset Overview")

        if st.session_state.filtered_df is None:
            st.info("👈 Load data from the sidebar to get started.")
            raise _TabStop()

        df = st.session_state.filtered_df
        report = integrity_report(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Draws", report["total_draws"])
        col2.metric("Date Range", f"{report['date_range'][0]} → {report['date_range'][1]}")
        col3.metric("Avg Numbers/Draw", report["avg_numbers_per_draw"])
        col4.metric("Pool", f"{report['number_pool_min']}–{report['number_pool_max']}")

        st.markdown("---")
        st.subheader("📋 Recent Draws")
        display_df = df[["draw_date", "game_name", "numbers"]].tail(20).copy()
        display_df["draw_date"] = display_df["draw_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_df, use_container_width=True, hide_index=True)


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 1: ANALYSIS
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[4]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("📈 Statistical Analysis")

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        df = st.session_state.filtered_df
        pool = st.session_state.pool

        # ── Engineer features (cached) ────────────────────────────────────────────
        if st.session_state.feature_df is None:
            with st.spinner("Computing features…"):
                feat_df = engineer_features(df)
                st.session_state.feature_df = feat_df
        else:
            feat_df = st.session_state.feature_df

        # ── Frequency heatmap ─────────────────────────────────────────────────────
        st.subheader("🔥 Number Frequency Heatmap")
        freq = compute_number_frequencies(df, pool)

        # Reshape into grid for heatmap
        grid_cols = 7
        grid_rows = (len(pool) + grid_cols - 1) // grid_cols
        padded = list(freq.values) + [0] * (grid_rows * grid_cols - len(pool))
        padded_nums = list(freq.index) + [None] * (grid_rows * grid_cols - len(pool))
        z = np.array(padded, dtype=float).reshape(grid_rows, grid_cols)
        labels = np.array(padded_nums, dtype=object).reshape(grid_rows, grid_cols)

        fig_heat = go.Figure(
            go.Heatmap(
                z=z,
                text=labels,
                texttemplate="%{text}",
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Count"),
            )
        )
        fig_heat.update_layout(
            plot_bgcolor="#0d1117",
            paper_bgcolor="#0d1117",
            font_color="#e6edf3",
            xaxis=dict(showticklabels=False),
            yaxis=dict(showticklabels=False),
            height=300,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        # ── Feature distributions ─────────────────────────────────────────────────
        st.subheader("📐 Feature Distributions")
        feat_cols = get_feature_columns()
        available = [c for c in feat_cols if c in feat_df.columns]

        sel_feat = st.selectbox("Select feature", available, index=0)
        fig_dist = px.histogram(
            feat_df,
            x=sel_feat,
            nbins=30,
            color_discrete_sequence=["#1f6feb"],
            template="plotly_dark",
        )
        fig_dist.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font_color="#e6edf3",
            height=320,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        # ── Number trends over time ───────────────────────────────────────────────
        st.subheader("📅 Number Trends Over Time")
        sel_nums = st.multiselect(
            "Select numbers to track",
            pool,
            default=pool[:5] if len(pool) >= 5 else pool,
        )

        if sel_nums:
            rows = []
            for _, row in df.iterrows():
                for n in row["numbers_list"]:
                    if n in sel_nums:
                        rows.append({"draw_date": row["draw_date"], "number": n})
            trend_df = pd.DataFrame(rows)
            if not trend_df.empty:
                fig_trend = px.scatter(
                    trend_df,
                    x="draw_date",
                    y="number",
                    color="number",
                    template="plotly_dark",
                    color_continuous_scale="Turbo",
                )
                fig_trend.update_layout(
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    font_color="#e6edf3",
                    height=340,
                    margin=dict(l=10, r=10, t=30, b=10),
                )
                st.plotly_chart(fig_trend, use_container_width=True)

        # ── Gap analysis ──────────────────────────────────────────────────────────
        st.subheader("⏱️ Draws Since Last Appearance (Overdue Analysis)")
        gaps = compute_gap_per_number(df, pool)
        fig_gap = px.bar(
            x=gaps.index,
            y=gaps.values,
            labels={"x": "Number", "y": "Draws Since Last Seen"},
            color=gaps.values,
            color_continuous_scale="RdYlGn_r",
            template="plotly_dark",
        )
        fig_gap.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font_color="#e6edf3",
            height=320,
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_gap, use_container_width=True)


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 2: MODELS
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[5]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("🤖 Model Training & Inspection")

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        df = st.session_state.filtered_df
        feat_df = st.session_state.feature_df
        pool = st.session_state.pool

        col_a, col_b = st.columns(2)

        # ── Markov Chain ──────────────────────────────────────────────────────────
        with col_a:
            st.subheader("🔗 Markov Chain")
            markov_order = st.slider("Transition order", 1, 3, 1)
            if st.button("Train Markov Model"):
                with st.spinner("Building transition matrices…"):
                    markov = MarkovModel(order=markov_order)
                    markov.fit(df)
                    st.session_state.markov = markov
                st.success("✅ Markov model fitted.")

            if st.session_state.markov is not None:
                markov = st.session_state.markov
                probs = markov.transition_probabilities()
                st.markdown("**Marginal transition probabilities (top 15):**")
                top_probs = probs.nlargest(15)
                fig_mk = px.bar(
                    x=top_probs.index.astype(str),
                    y=top_probs.values,
                    labels={"x": "Number", "y": "P(transition)"},
                    color=top_probs.values,
                    color_continuous_scale="Blues",
                    template="plotly_dark",
                )
                fig_mk.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=280,
                    coloraxis_showscale=False, margin=dict(l=5,r=5,t=10,b=5),
                )
                st.plotly_chart(fig_mk, use_container_width=True)

        # ── Poisson / Overdue ─────────────────────────────────────────────────────
        with col_b:
            st.subheader("📉 Poisson Overdue Model")
            if st.button("Fit Poisson Model"):
                with st.spinner("Fitting Poisson rates…"):
                    pm = PoissonModel()
                    pm.fit(df, pool)
                    st.session_state.poisson = pm
                st.success("✅ Poisson model fitted.")

            if st.session_state.poisson is not None:
                pm = st.session_state.poisson
                scores = pm.overdue_scores()
                fig_poi = px.bar(
                    x=scores.index,
                    y=scores.values,
                    labels={"x": "Number", "y": "Overdue Score"},
                    color=scores.values,
                    color_continuous_scale="YlOrRd",
                    template="plotly_dark",
                )
                fig_poi.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=280,
                    coloraxis_showscale=False, margin=dict(l=5,r=5,t=10,b=5),
                )
                st.plotly_chart(fig_poi, use_container_width=True)

        st.markdown("---")

        # ── K-Means Clustering ────────────────────────────────────────────────────
        st.subheader("🔵 K-Means Clustering")
        cl_col1, cl_col2 = st.columns([1, 2])
        with cl_col1:
            k_min = st.slider("K min", 2, 5, 2)
            k_max = st.slider("K max", 3, 15, 8)
            if st.button("Run Clustering"):
                if feat_df is None:
                    st.warning("Engineer features first (go to Analysis tab).")
                else:
                    with st.spinner("Auto-selecting K via silhouette score…"):
                        feat_cols = [c for c in get_feature_columns() if c in feat_df.columns]
                        clusterer = DrawClusterer(k_min=k_min, k_max=k_max)
                        clusterer.fit(feat_df, feat_cols)
                        st.session_state.clusterer = clusterer
                    st.success(
                        f"✅ K={clusterer.optimal_k} selected "
                        f"(silhouette={max(clusterer.silhouette_scores_.values()):.3f})"
                    )

        with cl_col2:
            if st.session_state.clusterer is not None:
                cl = st.session_state.clusterer
                # Silhouette scores by K
                sil_df = pd.DataFrame(
                    list(cl.silhouette_scores_.items()), columns=["K", "Silhouette"]
                )
                fig_sil = px.line(
                    sil_df, x="K", y="Silhouette", markers=True,
                    template="plotly_dark", color_discrete_sequence=["#1f6feb"],
                )
                fig_sil.add_vline(
                    x=cl.optimal_k, line_dash="dash", line_color="#f85149",
                    annotation_text=f"Best K={cl.optimal_k}"
                )
                fig_sil.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=260,
                    margin=dict(l=5,r=5,t=10,b=5),
                )
                st.plotly_chart(fig_sil, use_container_width=True)

        # PCA cluster visualization
        if st.session_state.clusterer is not None and feat_df is not None:
            cl = st.session_state.clusterer
            try:
                pca_df = cl.get_pca_df(feat_df)
                fig_pca = px.scatter(
                    pca_df, x="pc1", y="pc2",
                    color=pca_df["cluster"].astype(str),
                    template="plotly_dark",
                    title="Draw Clusters (PCA 2-D projection)",
                    labels={"pc1": "PC 1", "pc2": "PC 2", "color": "Cluster"},
                )
                fig_pca.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=380,
                    margin=dict(l=5,r=5,t=40,b=5),
                )
                st.plotly_chart(fig_pca, use_container_width=True)
            except Exception as e:
                st.warning(f"PCA plot unavailable: {e}")

        st.markdown("---")

        # ── LSTM ─────────────────────────────────────────────────────────────────
        st.subheader("🧠 LSTM Sequence Model")
        st.markdown(
            """
            > **Why LSTM?** LSTM networks maintain a gated memory cell that learns
            > long-range temporal dependencies in sequences. Here, each draw is a
            > time step and the network learns to predict a probability distribution
            > over numbers from the last *window* draws.
            >
            > **Limitation:** True lottery draws are i.i.d. random. Any apparent
            > sequential structure is sampling noise. LSTM accuracy on unseen draws
            > is expected to be near chance. This model is included for completeness
            > and educational value, not because it adds predictive power.
            """
        )

        lstm_col1, lstm_col2 = st.columns(2)
        with lstm_col1:
            window_size = st.slider("Sequence window", 5, 30, 10)
            lstm_epochs = st.slider("Training epochs", 5, 100, 20)
            lstm_units = st.slider("LSTM units", 32, 256, 64)
            dropout = st.slider("Dropout", 0.1, 0.5, 0.3, step=0.05)

        with lstm_col2:
            if st.button("🧠 Train LSTM"):
                if len(df) <= window_size:
                    st.error(f"Need more than {window_size} draws to train LSTM.")
                else:
                    from models.lstm_model import LSTMModel
                    progress_bar = st.progress(0)
                    status = st.empty()

                    status.text("Building model architecture…")
                    lstm = LSTMModel(
                        pool=pool,
                        window_size=window_size,
                        lstm_units=lstm_units,
                        dropout_rate=dropout,
                    )

                    status.text("Training… (this may take a moment)")
                    try:
                        lstm.fit(df, epochs=lstm_epochs, verbose=0)
                        st.session_state.lstm_model = lstm
                        progress_bar.progress(100)
                        status.text("✅ LSTM trained.")

                        hist = lstm.get_training_history()
                        if hist:
                            hist_df = pd.DataFrame(hist)
                            fig_hist = px.line(
                                hist_df, y=["loss", "val_loss"],
                                template="plotly_dark",
                                labels={"index": "Epoch", "value": "Loss"},
                                color_discrete_map={"loss": "#1f6feb", "val_loss": "#f85149"},
                            )
                            fig_hist.update_layout(
                                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                                font_color="#e6edf3", height=300,
                                margin=dict(l=5,r=5,t=10,b=5),
                            )
                            st.plotly_chart(fig_hist, use_container_width=True)
                    except Exception as e:
                        status.text(f"❌ Training failed: {e}")
                        st.error(str(e))

            if st.session_state.lstm_model is not None:
                lstm = st.session_state.lstm_model
                if len(df) >= window_size:
                    try:
                        lstm_probs = lstm.predict_probabilities(df)
                        top_lstm = lstm_probs.nlargest(15)
                        fig_lstm = px.bar(
                            x=top_lstm.index.astype(str),
                            y=top_lstm.values,
                            labels={"x": "Number", "y": "LSTM Probability"},
                            color=top_lstm.values,
                            color_continuous_scale="Plasma",
                            template="plotly_dark",
                        )
                        fig_lstm.update_layout(
                            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                            font_color="#e6edf3", height=300,
                            coloraxis_showscale=False,
                            margin=dict(l=5,r=5,t=30,b=5),
                            title="LSTM Probability Distribution (Top 15)",
                        )
                        st.plotly_chart(fig_lstm, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not generate LSTM predictions: {e}")


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 3: GENERATOR
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[6]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("🎲 Monte Carlo Combination Generator")

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        df = st.session_state.filtered_df
        pool = st.session_state.pool
        pick_val = int(st.session_state.get("pick", 6))

        st.markdown(
            """
            The generator produces **50,000 random candidate combinations** and scores
            each using a weighted ensemble of four statistical signals.
            Combinations are ranked by their **Hybrid Score** — a weighted average of
            LSTM, Markov, Poisson, and cluster conformity signals.

            > ⚠️ High scores reflect similarity to historical patterns, **not predictive power**.
            """
        )

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.subheader("⚖️ Ensemble Weights")
            w_lstm = st.slider("LSTM weight", 0.0, 1.0, 0.35, step=0.05)
            w_markov = st.slider("Markov weight", 0.0, 1.0, 0.25, step=0.05)
            w_poisson = st.slider("Poisson weight", 0.0, 1.0, 0.25, step=0.05)
            w_cluster = st.slider("Cluster weight", 0.0, 1.0, 0.15, step=0.05)

        with g_col2:
            st.subheader("🔧 Constraints")
            n_candidates = st.select_slider(
                "Candidates to evaluate",
                options=[10_000, 25_000, 50_000, 100_000],
                value=50_000,
            )
            top_n = st.slider("Top N to return", 5, 50, 10)
            max_consec = st.slider("Max consecutive numbers", 1, 4, 2)
            min_odd = st.slider("Min odd numbers", 1, pick_val - 1, 2)

        if st.button("🚀 Generate Combinations", type="primary"):
            # Gather model outputs
            lstm_probs = None
            markov_probs = None
            poisson_probs = None

            if st.session_state.lstm_model is not None:
                try:
                    lstm_probs = st.session_state.lstm_model.predict_probabilities(df)
                except Exception:
                    pass

            if st.session_state.markov is not None:
                try:
                    markov_probs = st.session_state.markov.transition_probabilities()
                except Exception:
                    pass

            if st.session_state.poisson is not None:
                try:
                    poisson_probs = st.session_state.poisson.probability_distribution()
                except Exception:
                    pass

            cluster_scorer = None
            if st.session_state.clusterer is not None:
                cluster_scorer = st.session_state.clusterer.conformity_score

            engine = CombinationEngine(pool=pool, pick=pick_val)
            engine.set_weights(lstm=w_lstm, markov=w_markov, poisson=w_poisson, cluster=w_cluster)

            progress = st.progress(0)
            status = st.empty()

            def update_progress(current, total):
                pct = int(current / total * 100)
                progress.progress(pct)
                status.text(f"Evaluating {current:,} / {total:,} candidates…")

            with st.spinner("Running Monte Carlo simulation…"):
                try:
                    top_combos = engine.generate(
                        n_candidates=n_candidates,
                        top_n=top_n,
                        lstm_probs=lstm_probs,
                        markov_probs=markov_probs,
                        poisson_probs=poisson_probs,
                        cluster_scorer=cluster_scorer,
                        feat_eng_fn=combo_feature_dict,
                        max_consecutive=max_consec,
                        min_odd=min_odd,
                        progress_callback=update_progress,
                    )
                    st.session_state.top_combinations = top_combos
                    progress.progress(100)
                    status.text(f"✅ Generated {len(top_combos)} top combinations.")
                except Exception as e:
                    st.error(f"Generation failed: {e}")

        # ── Display results ───────────────────────────────────────────────────────
        if st.session_state.top_combinations is not None:
            top = st.session_state.top_combinations
            st.markdown("---")
            st.subheader(f"🏆 Top {len(top)} Combinations")
            st.caption("⚠️ Scores reflect historical pattern similarity — NOT predictions.")

            for rank, (_, row) in enumerate(top.iterrows(), 1):
                nums = row["combination"]
                pills = " ".join(
                    f'<span class="number-pill">{n:02d}</span>' for n in nums
                )
                score_pct = int(row["hybrid_score"] * 100 / max(top["hybrid_score"]) * 100)
                st.markdown(
                    f"""
                    <div class="combo-card">
                      <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-family:'Space Mono',monospace; color:#8b949e; font-size:0.8rem;">
                          #{rank}
                        </span>
                        <span style="font-family:'Space Mono',monospace; color:#3fb950; font-size:0.85rem;">
                          Score: {row["hybrid_score"]:.4f}
                        </span>
                      </div>
                      <div style="margin: 8px 0">{pills}</div>
                      <div style="font-size:0.75rem; color:#8b949e;">
                        LSTM: {row["lstm_score"]:.3f} &nbsp;|&nbsp;
                        Markov: {row["markov_score"]:.3f} &nbsp;|&nbsp;
                        Poisson: {row["poisson_score"]:.3f} &nbsp;|&nbsp;
                        Cluster: {row["cluster_score"]:.3f} &nbsp;|&nbsp;
                        Odd: {row["odd_count"]} &nbsp;|&nbsp;
                        Consec: {row["consecutive_count"]}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Score comparison chart
            st.subheader("📊 Score Breakdown by Component")
            score_cols = ["lstm_score", "markov_score", "poisson_score", "cluster_score"]
            score_plot_df = top[score_cols + ["combination_str"]].melt(
                id_vars="combination_str", var_name="Component", value_name="Score"
            )
            fig_scores = px.bar(
                score_plot_df,
                x="combination_str",
                y="Score",
                color="Component",
                barmode="group",
                template="plotly_dark",
                color_discrete_sequence=["#1f6feb", "#3fb950", "#f0883e", "#bc8cff"],
            )
            fig_scores.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font_color="#e6edf3", height=380,
                xaxis_tickangle=-45, margin=dict(l=5,r=5,t=10,b=80),
                legend=dict(orientation="h", y=1.05),
            )
            st.plotly_chart(fig_scores, use_container_width=True)


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 4: BACKTEST
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[7]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("🔁 Backtesting Engine")

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        df = st.session_state.filtered_df
        pool = st.session_state.pool
        pick_val = int(st.session_state.get("pick", 6))

        st.markdown(
            """
            The backtester simulates **rolling-window predictions** over historical data:
            for each test draw, it trains all models on preceding draws, generates
            candidates, and measures how many numbers matched the actual result.

            Results are compared against a **random baseline** (uniform random picks).

            > ⚠️ Historical backtesting is a retrospective exercise.
            > Performance on past data is NOT indicative of future results.
            """
        )

        bt_col1, bt_col2, bt_col3 = st.columns(3)
        with bt_col1:
            min_train = st.slider("Min training draws", 30, 100, 50)
        with bt_col2:
            bt_candidates = st.select_slider("Candidates/draw", [1000, 5000, 10000], value=5000)
        with bt_col3:
            bt_top_n = st.slider("Top N/draw", 1, 10, 3)

        prize_col1, prize_col2 = st.columns(2)
        with prize_col1:
            ticket_cost = st.number_input("Ticket cost (₱)", value=24.0, min_value=1.0)
        with prize_col2:
            prize_3 = st.number_input("Prize for 3 matches", value=20.0)
            prize_4 = st.number_input("Prize for 4 matches", value=200.0)
            prize_5 = st.number_input("Prize for 5 matches", value=50_000.0)
            prize_6 = st.number_input("Prize for 6 matches", value=6_000_000.0)

        if st.button("▶️ Run Backtest", type="primary"):
            from simulation.backtester import Backtester

            prize_table = {3: prize_3, 4: prize_4, 5: prize_5, 6: prize_6}

            bt = Backtester(df=df, pool=pool, pick=pick_val, min_train_size=min_train, step=1)

            def train_fn(train_df, pool):
                """Train all models on given training slice."""
                feat_df = engineer_features(train_df)
                feat_cols = [c for c in get_feature_columns() if c in feat_df.columns]

                markov = MarkovModel(order=1)
                markov.fit(train_df)

                pm = PoissonModel()
                pm.fit(train_df, pool)

                clusterer = DrawClusterer(k_min=2, k_max=5)
                clusterer.fit(feat_df, feat_cols)

                return {
                    "markov_probs": markov.transition_probabilities(),
                    "poisson_probs": pm.probability_distribution(),
                    "cluster_scorer": clusterer.conformity_score,
                    "feat_fn": combo_feature_dict,
                    "lstm_probs": None,  # skip LSTM in backtest for speed
                }

            def generate_fn(models, pool, pick, n_candidates, top_n):
                engine = CombinationEngine(pool=pool, pick=pick)
                engine.set_weights(lstm=0.0, markov=0.35, poisson=0.35, cluster=0.30)
                return engine.generate(
                    n_candidates=n_candidates,
                    top_n=top_n,
                    lstm_probs=models["lstm_probs"],
                    markov_probs=models["markov_probs"],
                    poisson_probs=models["poisson_probs"],
                    cluster_scorer=models["cluster_scorer"],
                    feat_eng_fn=models["feat_fn"],
                )

            bt_progress = st.progress(0)
            bt_status = st.empty()
            total_test_draws = len(df) - min_train

            def bt_callback(current, total):
                pct = int(current / total * 100)
                bt_progress.progress(pct)
                bt_status.text(f"Draw {current}/{total}…")

            with st.spinner("Running backtest simulation…"):
                try:
                    results = bt.run(
                        train_fn=train_fn,
                        generate_fn=generate_fn,
                        n_candidates=bt_candidates,
                        top_n=bt_top_n,
                        ticket_cost=ticket_cost,
                        prize_table=prize_table,
                        progress_callback=bt_callback,
                    )
                    st.session_state.backtest_results = results
                    bt_progress.progress(100)
                    bt_status.text("✅ Backtest complete.")
                except Exception as e:
                    st.error(f"Backtest failed: {e}")

        # ── Display backtest results ──────────────────────────────────────────────
        if st.session_state.backtest_results is not None:
            res = st.session_state.backtest_results
            summary = res["summary"]
            draw_df = res["draw_results"]

            st.markdown("---")
            st.subheader("📊 Backtest Summary")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Draws Tested", summary["total_draws_tested"])
            m2.metric("Model Avg Hits", f"{summary['model_avg_hits']:.3f}")
            m3.metric("Random Avg Hits", f"{summary['random_avg_hits']:.3f}")
            m4.metric(
                "Model vs Random",
                f"{summary['model_avg_hits'] - summary['random_avg_hits']:+.3f}",
            )

            r1, r2 = st.columns(2)
            r1.metric("Final Cumulative ROI (Model)", f"₱{summary['final_cumulative_roi']:,.2f}")
            r2.metric("Final Cumulative ROI (Random)", f"₱{summary['final_random_roi']:,.2f}")

            if not draw_df.empty:
                # Cumulative ROI chart
                fig_roi = go.Figure()
                fig_roi.add_trace(go.Scatter(
                    x=draw_df["draw_date"], y=draw_df["cumulative_roi"],
                    name="Model ROI", line=dict(color="#1f6feb", width=2),
                ))
                fig_roi.add_trace(go.Scatter(
                    x=draw_df["draw_date"], y=draw_df["cumulative_random_roi"],
                    name="Random ROI", line=dict(color="#8b949e", width=1, dash="dash"),
                ))
                fig_roi.add_hline(y=0, line_dash="dot", line_color="#f85149")
                fig_roi.update_layout(
                    title="Cumulative ROI Over Time",
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=380,
                    margin=dict(l=5,r=5,t=40,b=5),
                    legend=dict(orientation="h", y=1.05),
                )
                st.plotly_chart(fig_roi, use_container_width=True)

                # Hit distribution comparison
                model_dist = summary["model_hit_distribution"]
                random_dist = summary["random_hit_distribution"]
                all_keys = sorted(set(list(model_dist.keys()) + list(random_dist.keys())))
                dist_df = pd.DataFrame({
                    "Matches": all_keys,
                    "Model": [model_dist.get(k, 0) for k in all_keys],
                    "Random": [random_dist.get(k, 0) for k in all_keys],
                })
                fig_dist = px.bar(
                    dist_df.melt(id_vars="Matches"),
                    x="Matches", y="value", color="variable", barmode="group",
                    labels={"value": "Frequency", "variable": "Method"},
                    template="plotly_dark",
                    color_discrete_map={"Model": "#1f6feb", "Random": "#8b949e"},
                    title="Hit Count Distribution: Model vs Random",
                )
                fig_dist.update_layout(
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=320,
                    margin=dict(l=5,r=5,t=40,b=5),
                )
                st.plotly_chart(fig_dist, use_container_width=True)

                # Average hits over time
                fig_avg = go.Figure()
                fig_avg.add_trace(go.Scatter(
                    x=draw_df["draw_date"], y=draw_df["avg_hits_top_n"].rolling(10).mean(),
                    name="Model (10-draw MA)", line=dict(color="#3fb950"),
                ))
                fig_avg.add_trace(go.Scatter(
                    x=draw_df["draw_date"], y=draw_df["random_avg_hits"].rolling(10).mean(),
                    name="Random (10-draw MA)", line=dict(color="#8b949e", dash="dash"),
                ))
                fig_avg.update_layout(
                    title="Average Hits Per Draw (10-draw Moving Average)",
                    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                    font_color="#e6edf3", height=340,
                    margin=dict(l=5,r=5,t=40,b=5),
                )
                st.plotly_chart(fig_avg, use_container_width=True)


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 5: EXPORT
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[8]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("📤 Export Results")

        if st.session_state.top_combinations is None:
            st.info("Generate combinations first (Generator tab).")
            raise _TabStop()

        top = st.session_state.top_combinations
        df = st.session_state.filtered_df

        game_name = df["game_name"].iloc[0] if df is not None else "Lottery"
        next_draw = st.date_input("Next Draw Date", value=date.today())
        export_top_n = st.slider("Combinations to export", 1, len(top), min(5, len(top)))

        lines = [
            "=" * 60,
            "  LOTTERY QUANTITATIVE RESEARCH PLATFORM",
            "  Statistical Research Output — NOT a Prediction",
            "=" * 60,
            "",
            f"Game:           {game_name}",
            f"Next Draw Date: {next_draw}",
            f"Generated:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "DISCLAIMER: Lottery outcomes are random and independent.",
            "This output is for statistical research purposes ONLY.",
            "It does NOT guarantee or accurately predict future results.",
            "",
            "-" * 60,
            f"  TOP {export_top_n} RESEARCH COMBINATIONS",
            "-" * 60,
            "",
        ]

        for rank, (_, row) in enumerate(top.head(export_top_n).iterrows(), 1):
            nums_str = " - ".join(f"{n:02d}" for n in row["combination"])
            lines.append(f"  #{rank:>2}  [ {nums_str} ]")
            lines.append(
                f"        Hybrid: {row['hybrid_score']:.4f}  |  "
                f"LSTM: {row['lstm_score']:.3f}  |  "
                f"Markov: {row['markov_score']:.3f}  |  "
                f"Poisson: {row['poisson_score']:.3f}  |  "
                f"Cluster: {row['cluster_score']:.3f}"
            )
            lines.append("")

        lines += [
            "-" * 60,
            "  ⚠️  PLAY RESPONSIBLY. SET A BUDGET. LOTTERY IS GAMBLING.",
            "=" * 60,
            "",
        ]

        export_text = "\n".join(lines)

        st.text_area("Preview", export_text, height=400)

        st.download_button(
            label="⬇️ Download .txt",
            data=export_text,
            file_name=f"lottery_research_{next_draw}.txt",
            mime="text/plain",
        )

        # Also export combinations as CSV
        csv_data = top.head(export_top_n)[
            ["combination_str", "hybrid_score", "lstm_score", "markov_score",
             "poisson_score", "cluster_score", "odd_count", "consecutive_count"]
        ].to_csv(index=False)

        st.download_button(
            label="⬇️ Download .csv",
            data=csv_data,
            file_name=f"lottery_research_{next_draw}.csv",
            mime="text/csv",
        )


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 1: HOT & COLD
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[1]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("🌡️ Hot & Cold Number Tracker")

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        df = st.session_state.filtered_df
        pool = st.session_state.pool

        # ── Controls ──────────────────────────────────────────────────────────────
        hc_col1, hc_col2 = st.columns([1, 3])
        with hc_col1:
            window = st.slider("Recent draws window", 5, min(50, len(df)), min(10, len(df)))

        hc_df = compute_hot_cold(df, pool, window=window)

        # ── Status overview cards ─────────────────────────────────────────────────
        hot = hc_df[hc_df["status"].str.contains("Hot")]
        warm = hc_df[hc_df["status"].str.contains("Warm")]
        cold = hc_df[hc_df["status"].str.contains("Cold|Frozen")]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🔥 Hot Numbers", len(hot))
        c2.metric("♨️ Warm Numbers", len(warm))
        c3.metric("❄️ Cold/Frozen", len(cold))
        c4.metric("📊 Window", f"Last {window} draws")

        # ── Hot/Cold bar chart ────────────────────────────────────────────────────
        st.subheader("🌡️ Temperature Score per Number")
        st.caption("Score > 0 = appearing more than expected | Score < 0 = appearing less than expected")

        color_map = {
            "🔥 Hot": "#f85149",
            "♨️ Warm": "#f0883e",
            "❄️ Cool": "#79c0ff",
            "🌨️ Cold": "#1f6feb",
            "🧊 Frozen": "#0d1117",
        }

        fig_hc = go.Figure()
        for status_label, color in color_map.items():
            sub = hc_df[hc_df["status"] == status_label]
            if not sub.empty:
                fig_hc.add_trace(go.Bar(
                    x=sub["number"].astype(str),
                    y=sub["hot_cold_score"],
                    name=status_label,
                    marker_color=color,
                    text=sub["recent_count"],
                    textposition="outside",
                    hovertemplate="Number: %{x}<br>Score: %{y:.2f}<br>Recent appearances: %{text}<extra></extra>",
                ))

        fig_hc.add_hline(y=0, line_dash="dot", line_color="#8b949e")
        fig_hc.update_layout(
            barmode="relative",
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font_color="#e6edf3", height=400,
            margin=dict(l=5, r=5, t=10, b=5),
            legend=dict(orientation="h", y=1.05),
            xaxis_title="Number", yaxis_title="Hot/Cold Score",
        )
        st.plotly_chart(fig_hc, use_container_width=True)

        # ── Frequency trend over time ─────────────────────────────────────────────
        st.subheader("📅 Rolling Frequency Timeline")
        roll_window = st.slider("Rolling window (draws)", 3, 20, 10, key="roll_win")

        sel_numbers = st.multiselect(
            "Pick numbers to track (leave empty = show top 8 hottest)",
            pool,
            default=[],
            key="hc_trend_sel",
        )

        timeline = compute_frequency_timeline(df, pool, rolling_window=roll_window)

        if not sel_numbers:
            top8 = hc_df.head(8)["number"].tolist()
            sel_numbers = top8

        fig_trend = go.Figure()
        colors = px.colors.qualitative.Plotly
        for i, num in enumerate(sel_numbers):
            if num in timeline.columns:
                fig_trend.add_trace(go.Scatter(
                    x=timeline.index,
                    y=timeline[num],
                    name=f"{num:02d}",
                    line=dict(color=colors[i % len(colors)], width=2),
                    mode="lines",
                ))

        fig_trend.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font_color="#e6edf3", height=380,
            margin=dict(l=5, r=5, t=10, b=5),
            xaxis_title="Draw Date", yaxis_title=f"Appearances in last {roll_window} draws",
            legend=dict(orientation="h", y=1.05),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        # ══════════════════════════════════════════════════════════════════════════
        #  COLD STREAK TABLE — numbers ranked by absence
        # ══════════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("❄️ Number Absence Ranking — Ranked by Draws Since Last Seen")
        st.caption("Rank 1 = number that has been missing the longest. This is for research only — overdue numbers are NOT more likely to appear.")

        cold_df = compute_cold_streak(df, pool)
        cold_df_display = cold_df.copy().reset_index()

        # Color-code the draws_absent column
        def color_absence(val):
            if val == 0:
                return "background-color: #238636; color: white"
            elif val <= 3:
                return "background-color: #2ea043; color: white"
            elif val <= 8:
                return "background-color: #9e6a03; color: white"
            elif val <= 15:
                return "background-color: #da3633; color: white"
            else:
                return "background-color: #6e1c1c; color: white"

        # Format number column with leading zero
        cold_df_display["number"] = cold_df_display["number"].apply(lambda x: f"{x:02d}")

        styled = cold_df_display[["rank", "number", "draws_absent", "last_seen_date",
                                   "all_time_appearances", "absence_label"]].style.map(
            color_absence, subset=["draws_absent"]
        )

        st.dataframe(styled, use_container_width=True, hide_index=True, height=600)

        # Visual bar chart of absence
        st.subheader("📊 Absence Duration — All Numbers")
        fig_cold = go.Figure()
        fig_cold.add_trace(go.Bar(
            x=cold_df_display["number"],
            y=cold_df["draws_absent"].values,
            marker=dict(
                color=cold_df["draws_absent"].values,
                colorscale="RdYlGn_r",
                showscale=True,
                colorbar=dict(title="Draws Absent"),
            ),
            hovertemplate="Number: %{x}<br>Absent: %{y} draws<extra></extra>",
        ))
        fig_cold.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font_color="#e6edf3", height=360,
            margin=dict(l=5, r=5, t=10, b=5),
            xaxis_title="Number", yaxis_title="Draws Since Last Seen",
            xaxis=dict(tickmode="linear"),
        )
        st.plotly_chart(fig_cold, use_container_width=True)

        # ── Full hot/cold detail table ─────────────────────────────────────────────
        with st.expander("📋 Full Hot/Cold Detail Table"):
            display_hc = hc_df.copy()
            display_hc["number"] = display_hc["number"].apply(lambda x: f"{x:02d}")
            st.dataframe(display_hc, use_container_width=True, hide_index=True)


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 2: COVERAGE WHEEL
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[2]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("🎯 Coverage Wheel Optimizer")
        st.markdown("""
        A **wheeling system** lets you play more numbers efficiently. Instead of random picks,
        you choose N numbers and the wheel generates the minimum set of tickets that
        guarantees a minimum match **if your chosen numbers contain the winning ones**.

        > ⚠️ This does NOT increase your odds vs the full lottery pool. It optimizes
        > coverage **within your chosen set** only.
        """)

        if st.session_state.filtered_df is None:
            st.info("Load data first.")
            raise _TabStop()

        pool = st.session_state.pool
        pick_val = 6

        wh_col1, wh_col2 = st.columns(2)

        with wh_col1:
            st.subheader("1️⃣ Choose Your Numbers")
            chosen = st.multiselect(
                "Select numbers to wheel (7–15 recommended for abbreviated wheel)",
                options=pool,
                default=[],
                format_func=lambda x: f"{x:02d}",
            )

            wheel_type = st.radio(
                "Wheel type",
                ["Abbreviated (fewer tickets, partial guarantee)",
                 "Full (all combinations, expensive)",
                 "Key Number (one number in every ticket)"],
                index=0,
            )

        with wh_col2:
            st.subheader("2️⃣ Settings")

            if "Abbreviated" in wheel_type:
                guarantee = st.selectbox("Minimum match guarantee", [3, 4], index=0)
                max_tickets = st.slider("Max tickets to generate", 5, 50, 20)

            elif "Key Number" in wheel_type:
                key_num = st.selectbox(
                    "Key number (appears in EVERY ticket)",
                    options=chosen if chosen else pool,
                    format_func=lambda x: f"{x:02d}",
                )

            st.markdown("---")
            generate_wheel = st.button("🎯 Generate Wheel", type="primary", disabled=len(chosen) < pick_val)

        if len(chosen) < pick_val:
            st.warning(f"Select at least {pick_val} numbers to generate tickets.")

        coverage_pct = st.session_state.get("wheel_coverage_pct", None)

        if generate_wheel and len(chosen) >= pick_val:
            try:
                coverage_pct = None
                if "Full" in wheel_type:
                    if len(chosen) > 20:
                        st.error("Full wheel supports max 20 numbers. Use abbreviated instead.")
                    else:
                        tickets = full_wheel(chosen, pick=pick_val)
                        st.session_state.wheel_tickets = tickets
                elif "Abbreviated" in wheel_type:
                    tickets, coverage_pct = abbreviated_wheel(chosen, pick=pick_val,
                                                               guarantee=guarantee,
                                                               max_tickets=max_tickets)
                    st.session_state.wheel_tickets = tickets
                    st.session_state.wheel_coverage_pct = coverage_pct
                elif "Key Number" in wheel_type:
                    others = [n for n in chosen if n != key_num]
                    tickets = key_number_wheel(key_num, others, pick=pick_val)
                    st.session_state.wheel_tickets = tickets

            except Exception as e:
                st.error(f"Error generating wheel: {e}")

        # ── Display tickets ───────────────────────────────────────────────────────
        if st.session_state.wheel_tickets is not None:
            tickets = st.session_state.wheel_tickets
            tickets_df = tickets_to_dataframe(tickets)

            st.markdown("---")
            st.subheader(f"🎫 Generated Tickets — {len(tickets)} total")

            if coverage_pct is not None:
                st.metric("Set Coverage", f"{coverage_pct}%",
                          help="% of all guarantee-sized subsets covered by this wheel")

            # Display in a visual grid
            num_cols = 3
            rows_list = list(tickets_df.iterrows())
            for row_start in range(0, len(rows_list), num_cols):
                cols = st.columns(num_cols)
                for col_idx, (_, trow) in enumerate(rows_list[row_start:row_start + num_cols]):
                    with cols[col_idx]:
                        pills = " ".join(
                            f'<span style="display:inline-block;background:#1f6feb;color:white;'
                            f'border-radius:50%;width:34px;height:34px;line-height:34px;'
                            f'text-align:center;font-family:Space Mono,monospace;font-size:0.8rem;'
                            f'font-weight:700;margin:2px">{n:02d}</span>'
                            for n in trow["numbers"]
                        )
                        st.markdown(
                            f'<div style="background:#161b22;border:1px solid #30363d;border-radius:8px;'
                            f'padding:10px;margin-bottom:8px">'
                            f'<span style="font-family:Space Mono,monospace;color:#8b949e;font-size:0.75rem">'
                            f'Ticket #{trow["ticket_no"]}</span><br>{pills}</div>',
                            unsafe_allow_html=True,
                        )

            # Download
            csv_out = tickets_df[["ticket_no", "formatted"]].to_csv(index=False)
            st.download_button(
                "⬇️ Download Tickets (.csv)",
                data=csv_out,
                file_name="wheel_tickets.csv",
                mime="text/csv",
            )

            txt_out = "\n".join(
                [f"Ticket #{r['ticket_no']:>3}:  {r['formatted']}" for _, r in tickets_df.iterrows()]
            )
            st.download_button(
                "⬇️ Download Tickets (.txt)",
                data=f"WHEEL TICKETS\nTotal: {len(tickets)}\n\n" + txt_out,
                file_name="wheel_tickets.txt",
                mime="text/plain",
            )


    # ─────────────────────────────────────────────────────────────────────────────
    #  TAB 3: RESULT CHECKER
    # ─────────────────────────────────────────────────────────────────────────────
    except _TabStop:
        pass

with tabs[3]:
    try:
        st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
        st.title("✅ Draw Result Checker")
        st.markdown("Paste the latest draw result and check it against any set of tickets instantly.")

        st.subheader("🎱 Enter Last Draw Result")

        rc_col1, rc_col2 = st.columns([1, 1])
        with rc_col1:
            draw_result_input = st.text_input(
                "Winning numbers (dash or comma separated)",
                placeholder="e.g. 14-35-37-43-44-47",
            )
            draw_result_date = st.text_input("Draw date (optional)", placeholder="e.g. 2026-05-03")

        with rc_col2:
            st.markdown("**Example:** `14-35-37-43-44-47`")
            st.markdown("Numbers can be in any order. Leading zeros OK: `05` = `5`")

        st.subheader("🎫 Enter Your Tickets")
        ticket_input_method = st.radio("Ticket source", [
            "Type tickets manually",
            "Use generated wheel tickets",
            "Use generated combinations (from Generator tab)",
        ])

        tickets_to_check = []

        if ticket_input_method == "Type tickets manually":
            raw_tickets = st.text_area(
                "One ticket per line, numbers dash-separated",
                placeholder="10-15-25-26-34-36\n04-13-15-26-32-34\n05-12-15-26-28-32",
                height=200,
            )
            if raw_tickets.strip():
                for line in raw_tickets.strip().splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        sep = "-" if "-" in line else ","
                        nums = tuple(sorted(int(x.strip()) for x in line.split(sep)))
                        tickets_to_check.append(nums)
                    except Exception:
                        st.warning(f"Could not parse line: `{line}` — skipping.")

        elif ticket_input_method == "Use generated wheel tickets":
            if st.session_state.wheel_tickets:
                tickets_to_check = st.session_state.wheel_tickets
                st.success(f"✅ Loaded {len(tickets_to_check)} wheel tickets.")
            else:
                st.info("No wheel tickets yet — go to Coverage Wheel tab first.")

        else:
            if st.session_state.top_combinations is not None:
                for _, row in st.session_state.top_combinations.iterrows():
                    tickets_to_check.append(row["combination"])
                st.success(f"✅ Loaded {len(tickets_to_check)} generated combinations.")
            else:
                st.info("No combinations yet — go to Generator tab first.")

        # ── Check button ──────────────────────────────────────────────────────────
        if st.button("🔍 Check Results", type="primary"):
            if not draw_result_input.strip():
                st.error("Please enter the draw result first.")
            elif not tickets_to_check:
                st.error("Please enter at least one ticket.")
            else:
                try:
                    sep = "-" if "-" in draw_result_input else ","
                    actual = [int(x.strip()) for x in draw_result_input.strip().split(sep)]

                    results_rows = []
                    for i, ticket in enumerate(tickets_to_check, 1):
                        res = check_ticket_hits(ticket, actual)
                        matched_str = "  ".join(f"{n:02d}" for n in res["matched_numbers"])
                        missed = [n for n in ticket if n not in set(actual)]
                        missed_str = "  ".join(f"{n:02d}" for n in missed)
                        results_rows.append({
                            "Ticket #": i,
                            "Your Numbers": "  ".join(f"{n:02d}" for n in sorted(ticket)),
                            "✅ Matched": matched_str if matched_str else "—",
                            "Hits": res["hit_count"],
                            "❌ Missed": missed_str,
                        })

                    st.session_state.result_check_results = {
                        "actual": actual,
                        "rows": results_rows,
                        "date": draw_result_date,
                    }
                except Exception as e:
                    st.error(f"Could not parse result: {e}")

        # ── Display check results ─────────────────────────────────────────────────
        if st.session_state.result_check_results is not None:
            rr = st.session_state.result_check_results
            actual = rr["actual"]
            rows = rr["rows"]

            st.markdown("---")
            actual_pills = " ".join(
                f'<span style="display:inline-block;background:#238636;color:white;'
                f'border-radius:50%;width:40px;height:40px;line-height:40px;'
                f'text-align:center;font-family:Space Mono,monospace;font-weight:700;'
                f'font-size:0.9rem;margin:3px">{n:02d}</span>'
                for n in sorted(actual)
            )
            st.markdown(
                f'<div style="background:#0d2818;border:2px solid #238636;border-radius:10px;'
                f'padding:16px;margin-bottom:16px">'
                f'<p style="color:#8b949e;font-size:0.8rem;margin:0 0 8px 0">'
                f'WINNING NUMBERS {rr["date"]}</p>{actual_pills}</div>',
                unsafe_allow_html=True,
            )

            results_df = pd.DataFrame(rows)
            max_hits = results_df["Hits"].max()

            # Summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tickets Checked", len(rows))
            m2.metric("Best Hit", f"{max_hits} matches")
            m3.metric("Tickets with 3+", int((results_df["Hits"] >= 3).sum()))
            m4.metric("Tickets with 4+", int((results_df["Hits"] >= 4).sum()))

            # Color rows by hit count
            def color_hits(val):
                if val >= 5:
                    return "background-color: #f0883e; color: black; font-weight: bold"
                elif val >= 4:
                    return "background-color: #238636; color: white; font-weight: bold"
                elif val >= 3:
                    return "background-color: #1f6feb; color: white"
                elif val >= 2:
                    return "background-color: #21262d; color: #8b949e"
                return ""

            styled_results = results_df.style.map(color_hits, subset=["Hits"])
            st.dataframe(styled_results, use_container_width=True, hide_index=True)

            # Hit distribution
            hit_dist = results_df["Hits"].value_counts().sort_index()
            fig_hits = px.bar(
                x=hit_dist.index.astype(str),
                y=hit_dist.values,
                labels={"x": "Hits", "y": "# Tickets"},
                color=hit_dist.values,
                color_continuous_scale="Greens",
                template="plotly_dark",
                title="Hit Distribution Across Your Tickets",
            )
            fig_hits.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font_color="#e6edf3", height=280,
                coloraxis_showscale=False,
                margin=dict(l=5, r=5, t=40, b=5),
            )
            st.plotly_chart(fig_hits, use_container_width=True)

    except _TabStop:
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 9: PCSO RESULTS (live fetch from pcso.gov.ph)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_game_options():
    return get_game_options()


with tabs[9]:
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
    st.title("🌐 PCSO Official Results")
    st.markdown(
        f"Fetch draw results directly from [pcso.gov.ph]({PCSO_URL}). "
        "Pick a game and date range, then load the results into the app "
        "so every other tab can use them."
    )

    try:
        game_options = _cached_game_options()
    except Exception:
        game_options = FALLBACK_GAMES
        st.caption("⚠️ Couldn't read the live game list — using a built-in list.")

    f1, f2, f3 = st.columns(3)
    with f1:
        pcso_game = st.selectbox("Game", game_options,
                                 index=game_options.index("Superlotto 6/49")
                                 if "Superlotto 6/49" in game_options else 0)
    with f2:
        d_from = st.date_input("Date from", value=date(date.today().year, 1, 1), key="pcso_from")
    with f3:
        d_to = st.date_input("Date to", value=date.today(), key="pcso_to")

    if st.button("🔎 Fetch Results", type="primary"):
        with st.spinner("Contacting PCSO…"):
            try:
                st.session_state.pcso_df = fetch_results(pcso_game, d_from, d_to)
            except PCSOFetchError as e:
                st.session_state.pcso_df = None
                st.error(f"❌ {e}")
                st.info("The PCSO site may be down, may have changed, or may be blocking "
                        "automated requests. You can still upload a CSV from the sidebar.")
            except Exception as e:
                st.session_state.pcso_df = None
                st.error(f"❌ Unexpected error: {e}")

    with st.expander("📋 Fetch blocked (403)? Paste results from your browser instead", expanded=False):
        st.markdown(
            f"1. Open [{PCSO_URL}]({PCSO_URL}) in your normal browser and search your game/dates.\n"
            "2. Select the results table rows (drag the mouse over them) and copy (Ctrl+C).\n"
            "3. Paste below and click **Parse pasted results**."
        )
        pasted = st.text_area("Pasted results", height=180,
                              placeholder="Superlotto 6/49\t37-35-44-47-43-14\t5/3/2026\t...")
        if st.button("Parse pasted results"):
            res = parse_pasted_results(pasted, default_game=pcso_game)
            if res.empty:
                st.error("No valid rows found. Each row needs numbers like 37-35-44-47-43-14 and a date like 5/3/2026.")
            else:
                st.session_state.pcso_df = res
                st.rerun()

    pdf = st.session_state.pcso_df
    if pdf is not None:
        if pdf.empty:
            st.warning("No results found for that game and date range.")
        else:
            st.success(f"✅ {len(pdf)} draw(s) found.")
            shown = pdf.copy()
            shown["draw_date"] = pd.to_datetime(shown["draw_date"]).dt.strftime("%Y-%m-%d")
            shown = shown.sort_values("draw_date", ascending=False)
            shown.columns = ["Game", "Draw Date", "Winning Numbers", "Jackpot (Php)", "Winners"]
            st.dataframe(shown, use_container_width=True, hide_index=True)

            b1, b2 = st.columns(2)
            with b1:
                if st.button("➕ Load into app dataset"):
                    try:
                        new_df = load_from_records(pdf)
                        st.session_state.raw_df = merge_draws(st.session_state.raw_df, new_df)
                        st.session_state.feature_df = None
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Could not load: {e}")
            with b2:
                csv_out = pdf[["game_name", "draw_date", "numbers"]].to_csv(index=False)
                st.download_button("⬇️ Download as CSV", data=csv_out,
                                   file_name="pcso_results.csv", mime="text/csv")
            st.caption("After loading, choose the game in the sidebar's Game Filter.")
