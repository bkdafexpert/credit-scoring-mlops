"""Tableau de bord de production : disponibilité, latence, scores et dérive des données.

Lancement : docker compose up -d dashboard, puis http://localhost:8511
"""

import json
import os
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import psycopg
import streamlit as st
from psycopg.rows import dict_row

from credit_scoring import monitoring as m

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"
ICONS = {"stable": "🟢 stable", "à surveiller": "🟠 à surveiller", "alerte": "🔴 alerte"}
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))


def connect() -> psycopg.Connection:
    # Lecture seule : le tableau de bord ne peut rien modifier
    return psycopg.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=5,
        options="-c default_transaction_read_only=on -c statement_timeout=15000",
    )  # fmt: skip


@st.cache_data(ttl=60)
def bounds() -> tuple[datetime | None, datetime | None]:
    with connect() as conn:
        row = conn.execute("SELECT min(created_at) AS first, max(created_at) AS last FROM predictions").fetchone()
    return row["first"], row["last"]


@st.cache_data(ttl=60, show_spinner="Lecture des appels…")
def load(start: datetime, end: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    with connect() as conn:
        return m.to_frame(conn.execute(m.QUERY, {"start": start, "end": end}).fetchall())


def figure(title: str, unit: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title={"text": title, "font": {"size": 15}}, height=290, margin={"l": 10, "r": 10, "t": 60, "b": 10},
        plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified", separators=", ",
        legend={"orientation": "h", "y": 1.12, "x": 0}, font={"color": INK},
    )  # fmt: skip
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", automargin=True)
    fig.update_yaxes(gridcolor=GRID, ticksuffix=unit, rangemode="tozero", zeroline=False, automargin=True)
    return fig


def daily(health: pd.DataFrame, title: str, series: dict, unit: str, limit: float | None = None, scale=1) -> go.Figure:
    fig = figure(title, unit)
    days = [d.strftime("%d/%m") for d in health.index]
    for (column, name), color in zip(series.items(), (BLUE, ORANGE), strict=False):
        fig.add_scatter(
            x=days, y=health[column] * scale, name=name, mode="lines+markers", line={"color": color, "width": 2},
            marker={"size": 8}, hovertemplate="%{y:.1f}" + unit, showlegend=len(series) > 1,
        )  # fmt: skip
    if limit is not None:
        fig.add_hline(
            y=limit,
            line={"color": INK, "width": 1, "dash": "dash"},
            annotation_text="seuil d'alerte",
            annotation_position="top left",
        )
    return fig


def score_figure(reference: dict, scores: pd.Series) -> go.Figure:
    summary = reference[m.SCORE]
    edges = [0, *summary["edges"], 1]
    labels = [f"{a:.2f}–{b:.2f}".replace(".", ",") for a, b in zip(edges, edges[1:], strict=False)]
    shares = m._shares(scores, summary["edges"])[:-1]
    fig = figure("Répartition des scores (pointillés : référence, 10 % par tranche)", " %")
    fig.add_bar(x=labels, y=shares * 100, marker={"color": BLUE, "cornerradius": 4}, hovertemplate="%{y:.1f} %",
                name="Production")  # fmt: skip
    fig.add_hline(y=10, line={"color": INK, "width": 1, "dash": "dash"})
    fig.update_layout(bargap=0.15, showlegend=False)
    return fig


def drift_figure(table: pd.DataFrame) -> go.Figure:
    top = table.head(12).iloc[::-1]
    fig = figure("Les 12 plus fortes dérives (PSI)")
    fig.add_bar(x=top["psi"], y=top["variable"], orientation="h", marker={"color": BLUE, "cornerradius": 4},
                hovertemplate="%{x:.2f}<extra></extra>")  # fmt: skip
    fig.add_vline(x=m.PSI_ALERT, line={"color": INK, "width": 1, "dash": "dash"})
    fig.add_annotation(x=m.PSI_ALERT, y=1.05, yref="paper", text="seuil d'alerte", showarrow=False, xanchor="left")
    fig.update_layout(height=430, hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig


def psi_by_day(reference: dict, features: pd.DataFrame, calls: pd.DataFrame, variable: str) -> pd.DataFrame:
    values, summary = (
        (calls[m.SCORE].dropna(), reference[m.SCORE])
        if variable == m.SCORE
        else (features[variable], reference["features"][variable])
    )
    groups = values.groupby(calls.loc[values.index, "jour"])
    return pd.DataFrame({"psi": {day: m.psi(summary, g) for day, g in groups if len(g) >= m.MIN_ROWS}})


def main() -> None:
    st.set_page_config("Suivi du scoring crédit", "📊", layout="wide")
    st.title("Suivi du scoring crédit en production")
    if note := os.environ.get("DASHBOARD_NOTE"):
        st.info(note, icon="ℹ️")
    reference = json.loads((MODEL_DIR / "reference.json").read_text())
    try:
        first, last = bounds()
    except psycopg.Error:
        st.error("Base de données injoignable : vérifier DATABASE_URL et l'état de PostgreSQL.")
        return
    if last is None:
        st.warning("Aucun appel enregistré pour l'instant.")
        return

    first_day, last_day = first.astimezone(UTC).date(), last.astimezone(UTC).date()
    period = st.date_input(
        "Période (UTC)", (max(first_day, last_day - timedelta(days=13)), last_day), first_day, last_day,
        format="DD/MM/YYYY",
    )  # fmt: skip
    if len(period) != 2:
        st.stop()  # l'utilisateur n'a choisi que la première date
    start = datetime.combine(period[0], time.min, UTC)
    calls, features = load(start, datetime.combine(period[1], time.min, UTC) + timedelta(days=1))
    if calls.empty:
        st.warning("Aucun appel sur cette période.")
        return

    scores = calls.loc[features.index, m.SCORE]
    enough = len(features) >= m.MIN_ROWS
    drift = m.drift_table(reference, features, scores) if enough else pd.DataFrame()
    health = m.daily_health(calls)

    refusal = (calls["decision"].dropna() == "refusé").mean() if len(scores) else float("nan")
    error_rate, p95 = (calls["status_code"] >= 400).mean(), calls["latency_ms"].quantile(0.95)
    tiles = st.columns(5)
    tiles[0].metric("Appels", f"{len(calls):,}".replace(",", " "))
    tiles[1].metric("Appels en erreur", f"{error_rate:.1%}".replace(".", ","))
    tiles[2].metric("Latence p95", f"{p95:.0f} ms", help="95 % des appels sont plus rapides")
    tiles[3].metric(
        "Crédits refusés", f"{refusal:.0%}", f"{(refusal - reference['refusal_rate']) * 100:+.0f} pts / référence",
        delta_color="off",
    )  # fmt: skip
    drifted = int((drift["niveau"] == "alerte").sum()) if enough else None
    tiles[4].metric("Variables en dérive forte", "–" if drifted is None else f"{drifted} / {len(drift)}")

    st.subheader("Anomalies")
    messages = m.alerts(calls, drift, reference)
    if messages:
        st.warning("\n".join(f"- {text}" for text in messages), icon="⚠️")
    else:
        st.success("Aucune anomalie sur la période.", icon="✅")

    st.subheader("Fonctionnement de l'API")
    left, middle, right = st.columns(3)
    left.plotly_chart(
        daily(health, "Appels en erreur", {"taux_erreur": "erreurs"}, " %", m.MAX_ERROR_RATE * 100, 100), theme=None
    )
    middle.plotly_chart(
        daily(health, "Latence de l'API", {"latence_p50": "médiane", "latence_p95": "p95"}, " ms", m.MAX_P95_MS),
        theme=None,
    )
    right.plotly_chart(
        daily(health, "Temps de calcul du modèle", {"inference_p50": "médiane", "inference_p95": "p95"}, " ms"),
        theme=None,
    )

    st.subheader("Scores et décisions")
    left, right = st.columns(2)
    if len(scores):
        left.plotly_chart(score_figure(reference, scores), theme=None)
    right.plotly_chart(daily(health, "Crédits refusés", {"taux_refus": "refus"}, " %", scale=100), theme=None)

    st.subheader("Dérive des données")
    if not enough:
        st.info(f"Il faut au moins {m.MIN_ROWS} appels réussis pour mesurer une dérive.")
        return
    st.caption("PSI : écart de répartition avec la référence. Moins de 0,10 : stable. Plus de 0,25 : dérive forte.")
    left, right = st.columns(2)
    left.plotly_chart(drift_figure(drift), theme=None)
    with right:
        variable = st.selectbox("Évolution d'une variable", drift["variable"])
        by_day = psi_by_day(reference, features, calls, variable)
        if by_day.empty:
            st.info(f"Moins de {m.MIN_ROWS} appels par jour : pas de mesure quotidienne.")
        else:
            st.plotly_chart(daily(by_day, f"PSI par jour : {variable}", {"psi": "PSI"}, "", m.PSI_ALERT), theme=None)
    with st.expander("Voir les chiffres"):
        table = drift.assign(niveau=drift["niveau"].map(ICONS))
        for column in ("manquants_reference", "manquants_production"):
            table[column] *= 100
        percent = st.column_config.NumberColumn(format="%.1f %%")
        st.dataframe(
            table, hide_index=True,
            column_config={"psi": st.column_config.NumberColumn("PSI", format="%.3f"),
                           "manquants_reference": percent, "manquants_production": percent},
        )  # fmt: skip
        st.dataframe(health.round(3))


if __name__ == "__main__":
    main()
