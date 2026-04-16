import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Renewable Energy Adoption",
    page_icon="🌱",
    layout="wide"
)

# ── shared style ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    h1, h2, h3 { color: #ffffff; }
    .metric-card {
        background: #1e2530;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        border: 1px solid #2d3748;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #4ade80; }
    .metric-label { font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .tag {
        display: inline-block;
        background: #1e3a5f;
        color: #93c5fd;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.78rem;
        margin: 3px;
    }
</style>
""", unsafe_allow_html=True)

# ── pages ─────────────────────────────────────────────────────────────────────
page = st.sidebar.selectbox("Navigate", ["🏠 Project Overview", "📊 MLP Results Explorer"])
st.sidebar.markdown("---")
st.sidebar.markdown("**DS 4420 · Spring 2026**")
st.sidebar.markdown("Ved Agrawal · Ben Pierce · Miguel Gonzales")
st.sidebar.markdown("*Instructor: Dr. Eric Gerber*")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LANDING
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Project Overview":

    st.title("🌱 Predicting Renewable Energy Adoption Across Countries")
    st.markdown("##### What economic and structural factors drive a country's renewable energy share — and which countries beat or miss expectations?")
    st.markdown("---")

    # metrics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-value">200+</div><div class="metric-label">Countries in dataset</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-value">120+</div><div class="metric-label">Variables (OWID)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-value">3</div><div class="metric-label">ML Methods</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-value">1900–2022</div><div class="metric-label">Historical range</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # research question
    st.markdown("### 🔍 Research Question")
    st.info("What economic and structural factors determine a country's renewable energy share, and which countries over- or underperform relative to their economic profile?")

    st.markdown("### 📦 Data")
    st.markdown("""
Our data comes from **Our World in Data — World Energy Consumption**, a panel of 200+ countries from 1900–2022 with 120+ variables.
For cross-sectional modeling (MLP and Bayesian), we used a **2018 snapshot** — the last clean year with full GDP coverage before COVID distorted energy consumption patterns.
The target variable is `renewables_share_energy`, ranging from **0.007% to 69.6%** with a mean of **14.4%** across 69 countries.
    """)

    st.markdown("### 🧮 Features (EDA-selected, |r| ≥ 0.13)")
    feat_df = pd.DataFrame({
        "Feature": ["gas_share_elec", "fossil_elec_per_capita", "coal_share_energy", "energy_per_gdp", "energy_per_capita"],
        "Correlation with Renewable Share": [-0.50, -0.42, -0.28, -0.19, 0.15],
        "Direction": ["Negative", "Negative", "Negative", "Negative", "Positive"]
    })
    fig_feat = px.bar(feat_df, x="Correlation with Renewable Share", y="Feature",
                      orientation="h", color="Direction",
                      color_discrete_map={"Negative": "#f87171", "Positive": "#4ade80"},
                      template="plotly_dark")
    fig_feat.update_layout(showlegend=True, height=300, margin=dict(l=0, r=0, t=20, b=0),
                           plot_bgcolor="#1e2530", paper_bgcolor="#1e2530")
    st.plotly_chart(fig_feat, use_container_width=True)

    st.markdown("### 🤖 Three Complementary Methods")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("**🧠 MLP Neural Network**")
        st.markdown("Manual NumPy implementation. Architecture: 5 → 64 → 32 → 1. Best pure predictor.")
        st.markdown('<span class="tag">Python</span><span class="tag">NumPy</span><span class="tag">R²=0.474</span>', unsafe_allow_html=True)
    with m2:
        st.markdown("**📐 Bayesian Linear Regression**")
        st.markdown("NUTS sampler via brms in R. Uncertainty quantification over which features credibly drive adoption.")
        st.markdown('<span class="tag">R</span><span class="tag">brms</span><span class="tag">R²=0.402</span>', unsafe_allow_html=True)
    with m3:
        st.markdown("**📈 ARIMA Time Series**")
        st.markdown("Per-country longitudinal forecasting 1990–2030 for 5 outlier countries identified by MLP residuals.")
        st.markdown('<span class="tag">Python</span><span class="tag">pmdarima</span><span class="tag">2030 Forecast</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 Key Takeaway")
    st.success("Fossil fuel dependency — especially gas and coal — is the clearest and most reliable drag on renewable energy adoption. This holds across all three methods. The models explain ~50% of cross-country variation; the rest reflects geography, policy, and historical infrastructure.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MLP RESULTS EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.title("📊 MLP Neural Network — Results Explorer")
    st.markdown("Explore actual vs. predicted renewable energy share and see which countries beat or miss their economic profile.")
    st.markdown("---")

    # ── model metrics ─────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-value">9.03 ± 2.30 pp</div><div class="metric-label">CV RMSE</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-value">0.474</div><div class="metric-label">Out-of-Fold R²</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-value">69 Countries</div><div class="metric-label">2018 Sample</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── hardcoded country data from poster ────────────────────────────────────
    countries = {
        "Brazil":          {"actual": 43.2, "predicted": 19.3, "residual": 23.9,  "type": "Over"},
        "New Zealand":     {"actual": 38.1, "predicted": 22.6, "residual": 15.5,  "type": "Over"},
        "Norway":          {"actual": 67.2, "predicted": 52.5, "residual": 14.7,  "type": "Over"},
        "Colombia":        {"actual": 26.8, "predicted": 16.1, "residual": 10.7,  "type": "Over"},
        "Chile":           {"actual": 24.3, "predicted": 15.2, "residual": 9.1,   "type": "Over"},
        "Vietnam":         {"actual": 22.1, "predicted": 13.9, "residual": 8.2,   "type": "Over"},
        "Germany":         {"actual": 14.8, "predicted": 12.1, "residual": 2.7,   "type": "Over"},
        "Canada":          {"actual": 26.1, "predicted": 24.3, "residual": 1.8,   "type": "Over"},
        "Sweden":          {"actual": 37.9, "predicted": 36.5, "residual": 1.4,   "type": "Over"},
        "France":          {"actual": 11.2, "predicted": 10.4, "residual": 0.8,   "type": "Over"},
        "United States":   {"actual": 9.4,  "predicted": 15.0, "residual": -5.6,  "type": "Under"},
        "China":           {"actual": 11.2, "predicted": 14.1, "residual": -2.9,  "type": "Under"},
        "India":           {"actual": 16.8, "predicted": 18.9, "residual": -2.1,  "type": "Under"},
        "Hungary":         {"actual": 7.3,  "predicted": 11.2, "residual": -3.9,  "type": "Under"},
        "Lithuania":       {"actual": 14.2, "predicted": 19.8, "residual": -5.6,  "type": "Under"},
        "Ukraine":         {"actual": 5.1,  "predicted": 11.3, "residual": -6.2,  "type": "Under"},
        "Luxembourg":      {"actual": 6.4,  "predicted": 14.8, "residual": -8.4,  "type": "Under"},
        "Hong Kong":       {"actual": 0.5,  "predicted": 9.1,  "residual": -8.6,  "type": "Under"},
        "Slovakia":        {"actual": 7.8,  "predicted": 16.9, "residual": -9.1,  "type": "Under"},
        "North Macedonia": {"actual": 16.1, "predicted": 25.8, "residual": -9.7,  "type": "Under"},
        "Austria":         {"actual": 29.8, "predicted": 40.2, "residual": -10.4, "type": "Under"},
        "Peru":            {"actual": 25.3, "predicted": 36.4, "residual": -11.1, "type": "Under"},
        "Portugal":        {"actual": 24.6, "predicted": 36.3, "residual": -11.7, "type": "Under"},
        "Latvia":          {"actual": 30.1, "predicted": 42.4, "residual": -12.3, "type": "Under"},
        "Poland":          {"actual": 8.1,  "predicted": 33.2, "residual": -25.1, "type": "Under"},
        "Morocco":         {"actual": 3.6,  "predicted": 31.8, "residual": -28.2, "type": "Under"},
    }

    df = pd.DataFrame(countries).T.reset_index().rename(columns={"index": "Country"})
    df["residual"] = df["residual"].astype(float)
    df["actual"] = df["actual"].astype(float)
    df["predicted"] = df["predicted"].astype(float)

    # ── tab layout ────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Over & Underperformers", "Country Lookup"])

    # TAB 1 — scatter
    with tab1:
        st.markdown("#### Actual vs. Out-of-Fold Predicted Renewable Share")
        st.markdown("Points above the diagonal line are overperformers; below are underperformers.")

        highlight = st.multiselect("Highlight countries", df["Country"].tolist(),
                                   default=["Brazil", "Norway", "Morocco", "Poland"])

        fig = go.Figure()
        # perfect prediction line
        mn, mx = 0, 75
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                 line=dict(color="#94a3b8", dash="dash", width=1.5),
                                 name="Perfect prediction", showlegend=True))
        # all points
        for _, row in df.iterrows():
            color = "#4ade80" if row["type"] == "Over" else "#f87171"
            is_hl = row["Country"] in highlight
            fig.add_trace(go.Scatter(
                x=[row["predicted"]], y=[row["actual"]],
                mode="markers+text" if is_hl else "markers",
                marker=dict(size=12 if is_hl else 8, color=color,
                            line=dict(width=2 if is_hl else 0, color="white")),
                text=[row["Country"]] if is_hl else None,
                textposition="top center",
                name=row["Country"],
                showlegend=False,
                hovertemplate=f"<b>{row['Country']}</b><br>Actual: {row['actual']}%<br>Predicted: {row['predicted']}%<br>Residual: {row['residual']:+.1f} pp<extra></extra>"
            ))

        fig.update_layout(
            xaxis_title="Predicted Renewable Share (%)",
            yaxis_title="Actual Renewable Share (%)",
            template="plotly_dark",
            plot_bgcolor="#1e2530",
            paper_bgcolor="#1e2530",
            height=520,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    # TAB 2 — residuals bar
    with tab2:
        st.markdown("#### Top Over- and Underperformers by Residual (pp)")
        st.markdown("Residual = Actual − Predicted. Positive means the country has *more* renewable energy than its economic profile suggests.")

        n_show = st.slider("Countries to show (each side)", 3, 13, 8)
        df_sorted = df.sort_values("residual", ascending=False)
        top = df_sorted.head(n_show)
        bot = df_sorted.tail(n_show)
        plot_df = pd.concat([top, bot]).drop_duplicates()
        plot_df = plot_df.sort_values("residual")

        colors = ["#4ade80" if r > 0 else "#f87171" for r in plot_df["residual"]]

        fig2 = go.Figure(go.Bar(
            x=plot_df["residual"],
            y=plot_df["Country"],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Residual: %{x:+.1f} pp<extra></extra>"
        ))
        fig2.add_vline(x=0, line_color="#94a3b8", line_width=1.5)
        fig2.update_layout(
            xaxis_title="Residual (percentage points)",
            template="plotly_dark",
            plot_bgcolor="#1e2530",
            paper_bgcolor="#1e2530",
            height=500,
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("**What does this mean?**")
        col1, col2 = st.columns(2)
        with col1:
            st.success("🟢 **Overperformers** like Brazil (+23.9 pp) and Norway (+14.7 pp) have natural geographic advantages — primarily hydro power — that economic features alone can't capture.")
        with col2:
            st.error("🔴 **Underperformers** like Morocco (-28.2 pp) and Poland (-25.1 pp) are fossil-locked despite profiles that suggest higher renewable potential. This reflects policy and historical infrastructure, not economics.")

    # TAB 3 — country lookup
    with tab3:
        st.markdown("#### Look Up Any Country")
        selected = st.selectbox("Select a country", sorted(df["Country"].tolist()))
        row = df[df["Country"] == selected].iloc[0]

        ca, cb, cc = st.columns(3)
        with ca:
            st.metric("Actual Renewable Share", f"{row['actual']:.1f}%")
        with cb:
            st.metric("MLP Predicted", f"{row['predicted']:.1f}%")
        with cc:
            delta_color = "normal" if row["residual"] > 0 else "inverse"
            st.metric("Residual", f"{row['residual']:+.1f} pp",
                      delta=f"{'Over' if row['residual'] > 0 else 'Under'}performer")

        verdict = "overperformer" if row["residual"] > 0 else "underperformer"
        direction = "more" if row["residual"] > 0 else "less"
        st.markdown(f"""
**Interpretation:** {selected} is a **{verdict}**, with **{abs(row['residual']):.1f} percentage points {direction}**
renewable energy than its economic profile predicts. This gap likely reflects factors outside the model —
geography, historical energy infrastructure, and national energy policy.
        """)

        # mini gauge
        fig3 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=row["actual"],
            title={"text": f"{selected} — Actual Renewable Share (%)"},
            gauge={
                "axis": {"range": [0, 70]},
                "bar": {"color": "#4ade80" if row["residual"] > 0 else "#f87171"},
                "steps": [
                    {"range": [0, row["predicted"]], "color": "#1e2530"},
                    {"range": [row["predicted"], 70], "color": "#0f172a"}
                ],
                "threshold": {"line": {"color": "#93c5fd", "width": 3},
                              "thickness": 0.75, "value": row["predicted"]}
            }
        ))
        fig3.update_layout(template="plotly_dark", paper_bgcolor="#1e2530", height=300)
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Blue line = MLP predicted value. Bar = actual value.")
