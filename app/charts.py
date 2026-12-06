# ===== charts.py: CHARTS SHARED BY THE SCENARIO LAB AND JOURNEY RISK (Plotly) =====
"""Charts shared by the Scenario Lab and Journey Risk pages."""
import plotly.graph_objects as go
import streamlit as st

import core

# Colours for slight, serious and fatal
SEV_COLOURS = ["#d99a00", "#d9621a", "#c8102e"]


# Format a ratio as 'times', e.g. 2.0× (two decimals below 1, e.g. 0.45×)
def times(x):
    return f"{x:.2f}×" if x < 1 else f"{x:.1f}×"


# Two headline numbers: chance of fatal, and of killed or seriously injured, vs the average
def risk_metrics(r, priors):
    """Two headline numbers: chance of a fatal outcome, and of a death or serious injury, vs the average."""
    p = r["proba"]
    m1, m2 = st.columns(2)
    m1.metric("Fatal", f"{p[2]:.2%}", f"{(r['fatal_x_avg'] - 1) * 100:+.0f}% vs average", delta_color="inverse",
              help=f"{times(r['fatal_x_avg'])} the national average fatal share of {priors[2]:.2%}")
    m2.metric("Killed or seriously injured", f"{r['ksi']:.1%}", f"{(r['ksi_x_avg'] - 1) * 100:+.0f}% vs average",
              delta_color="inverse", help=f"{times(r['ksi_x_avg'])} the national average")


# Bar chart of the three probabilities (slight, serious, fatal)
def probability_bars(p, labels, key):
    fig = go.Figure(go.Bar(x=p * 100, y=labels, orientation="h", marker_color=SEV_COLOURS,
                           text=[f"{v:.1%}" for v in p], textposition="outside"))
    fig.update_layout(height=170, margin=dict(l=0, r=40, t=10, b=10), yaxis=dict(autorange="reversed"),
                      xaxis=dict(range=[0, 105], title="% chance if a collision happens"))
    st.plotly_chart(fig, width="stretch", key=key)


# SHAP bar chart: red bars pushed the risk up, green bars pulled it down
def shap_bars(contrib, X, labels, target, key, top_n=8):
    """Horizontal bars of the biggest SHAP contributions, labelled with the scenario's actual values."""
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n)[::-1]
    names = [core.describe(f, X.iloc[0][f], labels) for f in top.index]
    fig = go.Figure(go.Bar(x=top.values * 100, y=names, orientation="h",
                           marker_color=["#c8102e" if v > 0 else "#21894d" for v in top.values],
                           text=[f"{v*100:+.1f}" for v in top.values], textposition="outside"))
    fig.update_layout(height=320, margin=dict(l=0, r=40, t=10, b=10), xaxis_title=f"push on the model's {target.lower()} score (points)")
    st.plotly_chart(fig, width="stretch", key=key)
    st.caption("Red raised the score, green lowered it (SHAP values). They show what the model relies on, not what causes crashes.")


# 'What you might crash with': chance of death or serious injury for each option
def crash_with_bars(rows, chosen, key):
    """Chance of a death or serious injury for each 'what you might crash with' option, highest first."""
    rows = sorted(rows, key=lambda r: r[1])
    fig = go.Figure(go.Bar(x=[r[1] * 100 for r in rows], y=[r[0] for r in rows], orientation="h",
                           marker_color=["#1d4f9c" if r[0] == chosen else "#9fb3d1" for r in rows],
                           text=[f"{r[1]:.0%} (fatal {r[2]:.1%})" for r in rows], textposition="outside"))
    fig.update_layout(height=320, margin=dict(l=0, r=90, t=10, b=10),
                      xaxis=dict(title="% chance someone is killed or seriously injured", range=[0, max(r[1] for r in rows) * 130]))
    st.plotly_chart(fig, width="stretch", key=key)
    st.caption("Dark blue is the option you picked. Everything else about the scenario stays the same.")
