"""Platform: a live dashboard of the reviews received and classified.

1. Start the platform:  .venv\\Scripts\\python -m streamlit run app.py
2. Send reviews:        .venv\\Scripts\\python send_reviews.py
The model is already trained (model.pt): the platform only predicts.
"""
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from receiver import start_receiver

BLUE, ORANGE, GRAY = "#338ced", "#e76624", "#9c9c9c"  # Real, Fake, reference lines
ICONS = {"Real": "🔵", "Fake": "🟠"}
RELATIONS = ["Même utilisateur", "Même produit et mois", "Même produit et note"]
DATASET_FAKE = 14.5  # % of fake reviews in YelpChi, to compare with the live value
MAX_POINTS = 200     # the time graphs show the latest reviews only
HEIGHT = 270

st.set_page_config(page_title="Détection de faux avis", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle et du graphe…")
def get_store():
    """Model, graph and receiver are started once, then shared by every page."""
    return start_receiver()


# ---------- Graphs ----------

def class_color():
    """Same color for Real and Fake in every graph."""
    return alt.Color("prediction:N", title=None, legend=alt.Legend(orient="top", offset=4, padding=0),
                     scale=alt.Scale(domain=["Real", "Fake"], range=[BLUE, ORANGE]))


def time_axis():
    return alt.X("time:T", title=None,
                 axis=alt.Axis(format="%H:%M:%S", grid=False, tickCount=4, labelOverlap=True))


def reference_line(value, text):
    """Dashed horizontal line with its name."""
    data = alt.Chart(pd.DataFrame({"y": [value], "text": [text]}))
    line = data.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=GRAY).encode(y="y:Q")
    label = data.mark_text(align="left", dx=4, dy=-8, color=GRAY).encode(
        x=alt.value(0), y="y:Q", text="text:N")
    return line + label


def proba_chart(df, threshold):
    """One point per review: above the line, it is classified Fake."""
    points = alt.Chart(df).mark_circle(size=110, opacity=1).encode(
        x=time_axis(),
        y=alt.Y("proba:Q", title="%", scale=alt.Scale(domain=[0, 100])),
        color=class_color(),
        tooltip=[alt.Tooltip("review_id:N", title="Avis"),
                 alt.Tooltip("prediction:N", title="Prédiction"),
                 alt.Tooltip("proba:Q", title="Probabilité fake (%)", format=".1f"),
                 alt.Tooltip("time:T", title="Heure", format="%H:%M:%S")])
    return (reference_line(threshold, f"Seuil : {threshold:.1f} %") + points
            ).properties(height=330)


def total_chart(df):
    """Number of Real and Fake reviews since the start."""
    long = df.melt(id_vars="time", value_vars=["Real", "Fake"],
                   var_name="prediction", value_name="total")
    return alt.Chart(long).mark_line(
        interpolate="step-after", strokeWidth=2, point=alt.OverlayMarkDef(size=45)).encode(
        x=time_axis(),
        y=alt.Y("total:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
        color=class_color(),
        tooltip=[alt.Tooltip("prediction:N", title="Classe"),
                 alt.Tooltip("total:Q", title="Total"),
                 alt.Tooltip("time:T", title="Heure", format="%H:%M:%S")]
    ).properties(height=HEIGHT)


def rate_chart(df):
    """% of fake since the start, compared with the whole dataset."""
    line = alt.Chart(df).mark_line(
        color=ORANGE, strokeWidth=2, point=alt.OverlayMarkDef(size=45, color=ORANGE)).encode(
        x=time_axis(),
        y=alt.Y("rate:Q", title="%", scale=alt.Scale(domainMin=0)),
        tooltip=[alt.Tooltip("rate:Q", title="Part de fake (%)", format=".1f"),
                 alt.Tooltip("time:T", title="Heure", format="%H:%M:%S")])
    return (reference_line(DATASET_FAKE, f"Jeu de données : {DATASET_FAKE} %") + line
            ).properties(height=HEIGHT)


def distribution_chart(df):
    """How many reviews in each range of probability."""
    start = (df["proba"] // 10 * 10).clip(upper=90).astype(int)  # 0, 10, ... 90
    count = (df.assign(start=start)
             .groupby(["start", "prediction"]).size().reset_index(name="count"))
    count["middle"] = count["start"] + 5  # each bar is centered on its range
    count["range"] = count["start"].astype(str) + "–" + (count["start"] + 10).astype(str)
    return alt.Chart(count).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X("middle:Q", title="Probabilité d'être fake (%)",
                scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(values=list(range(0, 101, 20)), grid=False)),
        y=alt.Y("count:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
        color=class_color(),
        tooltip=[alt.Tooltip("range:N", title="Probabilité (%)"),
                 alt.Tooltip("prediction:N", title="Prédiction"),
                 alt.Tooltip("count:Q", title="Avis")]
    ).properties(height=HEIGHT)


def links_chart(links):
    """Links of the latest review in the graph, for each relation."""
    base = alt.Chart(pd.DataFrame({"relation": RELATIONS, "links": links})).encode(
        x=alt.X("links:Q", title="Nombre d'avis liés",
                axis=alt.Axis(tickMinStep=1, tickCount=4, format="d")),
        y=alt.Y("relation:N", title=None, sort=RELATIONS, axis=alt.Axis(labelLimit=170)),
        tooltip=[alt.Tooltip("relation:N", title="Relation"),
                 alt.Tooltip("links:Q", title="Avis liés")])
    bars = base.mark_bar(size=20, cornerRadiusEnd=4, color=GRAY)
    values = base.mark_text(align="left", dx=5, color="#efefef").encode(text="links:Q")
    return (bars + values).properties(height=HEIGHT)


def panel(column, title, chart, help_text):
    with column.container(border=True):
        st.markdown(f"**{title}**", help=help_text)
        st.altair_chart(chart, width="stretch")


# ---------- Page ----------

store = get_store()
st.title("Détection de faux avis en temps réel")


@st.fragment(run_every=1)  # this part of the page refreshes itself every second
def dashboard():
    events = store.list_events()
    n_total = len(events)
    n_fake = sum(e["prediction"] == "Fake" for e in events)
    minute_ago = (datetime.now() - timedelta(minutes=1)).isoformat()
    per_minute = sum(e["time"] >= minute_ago for e in events)

    # 1. Key figures
    tiles = st.columns(6)
    tiles[0].metric("Avis reçus", n_total, border=True)
    tiles[1].metric("🔵 Real", n_total - n_fake, border=True)
    tiles[2].metric("🟠 Fake", n_fake, border=True)
    tiles[3].metric("Part de fake", f"{100 * n_fake / n_total:.1f} %" if n_total else "–",
                    border=True)
    tiles[4].metric("Avis par minute", per_minute, border=True,
                    help="Avis reçus pendant les 60 dernières secondes")
    tiles[5].metric("Temps d'analyse moyen",
                    f"{sum(e['duration_ms'] for e in events) / n_total:.0f} ms"
                    if n_total else "–", border=True)
    if not events:
        st.info("En attente d'avis… Lancez send_reviews.py pour en envoyer.")
        return

    # Running totals, computed on all the reviews received
    df = pd.DataFrame(events)
    df["time"] = pd.to_datetime(df["time"])
    df["proba"] = 100 * df["proba_fake"]
    df["Fake"] = (df["prediction"] == "Fake").cumsum()
    df["Real"] = (df["prediction"] == "Real").cumsum()
    df["rate"] = 100 * df["Fake"] / (df["Fake"] + df["Real"])
    recent = df.tail(MAX_POINTS)

    # 2. Main graph, and real-time events (newest first)
    left, right = st.columns([3, 2])
    panel(left, "Probabilité d'être fake de chaque avis",
          proba_chart(recent, 100 * store.resources["threshold"]),
          "Au-dessus du seuil, l'avis est classé Fake. Le seuil a été choisi sur la validation.")
    with right.container(border=True):
        last = events[-1]
        st.markdown(f"**Événements en temps réel**  \nDernier avis : {last['review_id']} → "
                    f"{ICONS[last['prediction']]} **{last['prediction']}** "
                    f"({100 * last['proba_fake']:.1f} %)")
        st.dataframe(pd.DataFrame({
            "Heure": recent["time"].dt.strftime("%H:%M:%S"),
            "Avis": recent["review_id"].astype(str),
            "Prédiction": recent["prediction"].map(lambda p: f"{ICONS[p]} {p}"),
            "Proba. fake": recent["proba"].map("{:.1f} %".format),
        }).iloc[::-1], hide_index=True, width="stretch", height=305)

    # 3. Other statistics
    columns = st.columns(4)
    panel(columns[0], "Total par classe", total_chart(recent),
          "Nombre d'avis Real et Fake depuis le début.")
    panel(columns[1], "Évolution de la part de fake", rate_chart(recent),
          "Part des avis classés Fake depuis le début, comparée au jeu de données YelpChi.")
    panel(columns[2], "Répartition des probabilités", distribution_chart(df),
          "Près de 0 ou de 100, le modèle est sûr de lui ; au milieu, il hésite.")
    panel(columns[3], f"Liens de l'avis {last['review_id']}", links_chart(last["links"]),
          "Avis reliés au dernier avis reçu dans le graphe. GraphSAGE utilise ces voisins.")
    st.caption("Le modèle peut se tromper : ces statistiques décrivent ses prédictions, "
               "pas la vérité.")

    # 4. Download or start again from zero
    download, reset = st.columns(2)
    results = pd.DataFrame(events)[["time", "review_id", "prediction", "proba_fake"]]
    download.download_button("Télécharger les résultats (CSV)",
                             results.to_csv(index=False).encode("utf-8"),
                             file_name="resultats.csv", mime="text/csv", width="stretch")
    reset.button("Réinitialiser", on_click=store.clear, width="stretch")


dashboard()
