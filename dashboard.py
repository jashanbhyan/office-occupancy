"""
Office Occupancy Analytics Dashboard
Run with:  streamlit run dashboard.py
Opens by itself in your browser (http://localhost:8501) - no Voila needed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
TARGET = "Occupancy"
NAVY, BLUE, GREY = "#102a43", "#2f6f9f", "#8a9bad"
GREEN, RED = BLUE, GREY  # occupied / unoccupied
px.defaults.color_discrete_sequence = [BLUE, GREY, NAVY, "#6fa8c9", "#c2ced9"]
px.defaults.template = "plotly_white"

st.set_page_config(page_title="Office Occupancy Analytics",
                   page_icon="🏢", layout="wide")

# ---------- styling ----------
st.markdown(
    """
<style>
.stApp {background:#f4f6f8;}
[data-testid="stSidebar"] {background:#102a43;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#fff;}
.block-container {padding-top:3.5rem; max-width:1250px;}
.hero {background:#1f4e79; padding:28px 32px; border-radius:20px; color:white; margin-bottom:18px;}
.hero h1 {margin:0; padding:0; font-size:2.1rem; color:white;}
.hero p {margin:6px 0 0; color:#dbe7f3;}
.kpi {border-radius:14px; padding:18px 20px; color:#102a43;}
.kpi .l {font-size:.95rem;}
.kpi .v {font-size:2rem; font-weight:700; line-height:1.2;}
.result {border-radius:16px; padding:26px; text-align:center; color:#102a43;}
.result h1 {margin:0; font-size:2rem; color:#102a43;}
[data-testid="stPlotlyChart"] {background:#fff; border-radius:14px; overflow:hidden;}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label, value, color):
    return (f'<div class="kpi" style="background:{color}"><div class="l">{label}'
            f'</div><div class="v">{value}</div></div>')


# ---------- data ----------
def find_data_dir():
    here = Path(__file__).resolve().parent
    for p in [here / "data", here.parent / "data", here / "../data",
              Path.cwd() / "data", Path.cwd().parent / "data", here]:
        if (p / "datatraining.txt").exists():
            return p
    return None


@st.cache_data(show_spinner="Loading data...")
def load_data(folder: str):
    d = Path(folder)
    out = {}
    for key, name in [("Training", "datatraining.txt"),
                      ("Test 1", "datatest.txt"),
                      ("Test 2", "datatest2.txt")]:
        df = pd.read_csv(d / name)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["Dataset"] = key
        out[key] = df
    return out


@st.cache_resource(show_spinner="Training 4 models (one time only)...")
def train_models(folder: str):
    data = load_data(folder)
    tr, t1, t2 = data["Training"], data["Test 1"], data["Test 2"]
    scaler = StandardScaler().fit(tr[FEATURES])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=10,
                                                random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10,
                                                min_samples_split=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100,
                                                        learning_rate=0.1,
                                                        max_depth=3, random_state=42),
    }

    def prep(name, X):
        return scaler.transform(X) if name == "Logistic Regression" else X.values

    rows, store = [], {}
    for name, m in models.items():
        m.fit(prep(name, tr[FEATURES]), tr[TARGET])
        for tname, te in [("Test 1", t1), ("Test 2", t2)]:
            X, y = te[FEATURES], te[TARGET].astype(int)
            pred = m.predict(prep(name, X))
            prob = m.predict_proba(prep(name, X))[:, 1]
            rows.append({
                "Model": name, "Test set": tname,
                "Accuracy": accuracy_score(y, pred),
                "Precision": precision_score(y, pred, zero_division=0),
                "Recall": recall_score(y, pred, zero_division=0),
                "F1 Score": f1_score(y, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y, prob),
            })
            store[(name, tname)] = (y.values, pred, prob)
    return models, scaler, pd.DataFrame(rows), store


def predict_one(models, scaler, name, values):
    X = pd.DataFrame([values], columns=FEATURES)
    Xp = scaler.transform(X) if name == "Logistic Regression" else X.values
    m = models[name]
    return m.predict_proba(Xp)[0][list(m.classes_).index(1)]


# ---------- page ----------
folder = find_data_dir()
if folder is None:
    st.error("Could not find `datatraining.txt`. Put the `data` folder next to this "
             "file (or one level above it) and rerun.")
    st.stop()

data = load_data(str(folder))
models, scaler, results, store = train_models(str(folder))
all_df = pd.concat(data.values(), ignore_index=True)

st.markdown(
    """<div class="hero"><h1>🏢 Office Occupancy Analytics</h1>
<p>Sensor monitoring · Model evaluation · Live occupancy prediction</p></div>""",
    unsafe_allow_html=True)

with st.sidebar:
    st.header("Filters")
    ds_sel = st.multiselect("Datasets", list(data), default=list(data))
    test_sel = st.radio("Evaluate models on", ["Test 1", "Test 2"], horizontal=True)
    st.caption("Filters apply to Overview and Sensors tabs.")

df = all_df[all_df["Dataset"].isin(ds_sel)]
if df.empty:
    st.warning("Select at least one dataset in the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🌡️ Sensors", "🤖 Models", "🎯 Live Prediction"])

# ----- Overview -----
with tab1:
    occ = int((df[TARGET] == 1).sum())
    c = st.columns(4)
    c[0].markdown(kpi("Total records", f"{len(df):,}", "#dce8f2"), unsafe_allow_html=True)
    c[1].markdown(kpi("Occupied", f"{occ:,}", "#d3e9e1"), unsafe_allow_html=True)
    c[2].markdown(kpi("Unoccupied", f"{len(df) - occ:,}", "#d5dee8"), unsafe_allow_html=True)
    c[3].markdown(kpi("Occupancy rate", f"{occ / len(df):.1%}", "#e6ebf0"), unsafe_allow_html=True)
    st.write("")

    l, r = st.columns([1, 2])
    pie = px.pie(df.assign(S=df[TARGET].map({0: "Unoccupied", 1: "Occupied"})),
                 names="S", hole=0.55, color="S",
                 color_discrete_map={"Occupied": GREEN, "Unoccupied": RED})
    pie.update_layout(title="Occupancy split", height=360, margin=dict(t=50, b=10))
    l.plotly_chart(pie, width="stretch")

    avg = (df.groupby(TARGET)[FEATURES].mean().reset_index()
           .assign(S=lambda x: x[TARGET].map({0: "Unoccupied", 1: "Occupied"}))
           .melt(id_vars=["S", TARGET], var_name="Sensor", value_name="Average"))
    bar = px.bar(avg, x="Sensor", y="Average", color="S", barmode="group",
                 text_auto=".1f",
                 color_discrete_map={"Occupied": GREEN, "Unoccupied": RED})
    bar.update_layout(title="Average sensor reading by status", height=360,
                      margin=dict(t=50, b=10), legend_title="")
    r.plotly_chart(bar, width="stretch")

    hourly = (df.groupby(df["date"].dt.hour)[TARGET].mean() * 100).reset_index()
    busy = px.bar(hourly, x="date", y=TARGET,
                  labels={"date": "Hour of day", TARGET: "% of readings occupied"})
    busy.update_traces(marker_color=[BLUE if v >= 50 else GREY for v in hourly[TARGET]])
    busy.update_layout(title="When is the office busy?", height=340, margin=dict(t=50, b=10))
    st.plotly_chart(busy, width="stretch")

# ----- Sensors -----
with tab2:
    sensor = st.selectbox("Sensor", FEATURES)
    # downsample for speed
    d = df.sort_values("date")
    d = d.iloc[:: max(1, len(d) // 4000)]
    line = px.line(d, x="date", y=sensor, color="Dataset")
    line.update_layout(title=f"{sensor} over time", height=380, hovermode="x unified",
                       margin=dict(t=50, b=10))
    st.plotly_chart(line, width="stretch")

    a, b = st.columns(2)
    box = px.box(df.assign(S=df[TARGET].map({0: "Unoccupied", 1: "Occupied"})),
                 x="S", y=sensor, color="S",
                 color_discrete_map={"Occupied": GREEN, "Unoccupied": RED})
    box.update_layout(title=f"{sensor} by occupancy", showlegend=False, height=380,
                      xaxis_title="")
    a.plotly_chart(box, width="stretch")

    corr = df[FEATURES + [TARGET]].corr()
    heat = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                     color_continuous_scale="RdBu_r")
    heat.update_layout(title="Correlation heatmap", height=380)
    b.plotly_chart(heat, width="stretch")

# ----- Models -----
with tab3:
    sub = results[results["Test set"] == test_sel].sort_values("F1 Score", ascending=False)
    best = sub.iloc[0]
    st.markdown(
        f'<div class="hero" style="background:#102a43">'
        f'<b>🏆 Best on {test_sel}: {best["Model"]}</b><br>'
        f'F1 {best["F1 Score"]:.2%} · Accuracy {best["Accuracy"]:.2%} · '
        f'Recall {best["Recall"]:.2%} · ROC-AUC {best["ROC-AUC"]:.2%}</div>',
        unsafe_allow_html=True)

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    comp = sub.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
    fig = px.bar(comp, x="Model", y="Score", color="Metric", barmode="group")
    fig.update_layout(height=400, yaxis_range=[0, 1.05], margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    chosen = a.selectbox("Model", list(models), index=0)
    y, pred, _ = store[(chosen, test_sel)]
    cm = confusion_matrix(y, pred, labels=[0, 1])
    cmf = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    x=["Pred. Unoccupied", "Pred. Occupied"],
                    y=["Actual Unoccupied", "Actual Occupied"])
    cmf.update_layout(title=f"{chosen} confusion matrix", height=380,
                      coloraxis_showscale=False)
    a.plotly_chart(cmf, width="stretch")

    roc = go.Figure()
    for name in models:
        yy, _, pp = store[(name, test_sel)]
        f, t, _ = roc_curve(yy, pp)
        roc.add_scatter(x=f, y=t, mode="lines", name=name)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                    line=dict(dash="dash", color="gray"))
    roc.update_layout(title="ROC curves", height=380, xaxis_title="False positive rate",
                      yaxis_title="True positive rate", margin=dict(t=50))
    b.write("")
    b.plotly_chart(roc, width="stretch")

    st.dataframe(sub.set_index("Model").drop(columns="Test set").style.format("{:.3f}"),
                 width="stretch")

# ----- Live prediction -----
with tab4:
    st.subheader("Enter sensor readings")
    lo, hi = all_df[FEATURES].min(), all_df[FEATURES].max()
    med = all_df[FEATURES].median()
    c1, c2 = st.columns(2)
    vals = [
        c1.slider("Temperature (°C)", float(lo.Temperature), float(hi.Temperature),
                  float(med.Temperature), 0.1),
        c1.slider("Humidity (%)", float(lo.Humidity), float(hi.Humidity),
                  float(med.Humidity), 0.1),
        c2.slider("Light (lux)", float(lo.Light), float(hi.Light), float(med.Light), 1.0),
        c2.slider("CO₂ (ppm)", float(lo.CO2), float(hi.CO2), float(med.CO2), 1.0),
    ]
    mname = st.selectbox("Model", list(models), index=2, key="live_model")
    p = predict_one(models, scaler, mname, vals)
    occupied = p >= 0.5
    st.markdown(
        f'<div class="result" style="background:{"#d3e9e1" if occupied else "#d5dee8"}">'
        f'<h1>{"OFFICE OCCUPIED" if occupied else "OFFICE UNOCCUPIED"}</h1>'
        f'<p>Occupancy probability: <b>{p:.1%}</b> · {mname}</p></div>',
        unsafe_allow_html=True)
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": GREEN if occupied else RED},
               "threshold": {"line": {"color": NAVY, "width": 3}, "value": 50}}))
    gauge.update_layout(height=260, margin=dict(t=30, b=0))
    st.plotly_chart(gauge, width="stretch")
