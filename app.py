from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ---------- Lightweight metric helpers (no scikit-learn needed) ----------
def accuracy_score(y_true, y_pred):
    y_true, y_pred = pd.Series(y_true).reset_index(drop=True), pd.Series(y_pred).reset_index(drop=True)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def confusion_matrix(y_true, y_pred, labels):
    ct = pd.crosstab(pd.Series(y_true, name="a").reset_index(drop=True),
                     pd.Series(y_pred, name="p").reset_index(drop=True))
    return ct.reindex(index=labels, columns=labels, fill_value=0).to_numpy()


def _per_class(y_true, y_pred):
    y_true, y_pred = pd.Series(y_true).reset_index(drop=True), pd.Series(y_pred).reset_index(drop=True)
    rows = []
    for label in sorted(set(y_true) | set(y_pred)):
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append((p, r, f, int((y_true == label).sum())))
    return rows


def _weighted(y_true, y_pred, idx):
    rows = _per_class(y_true, y_pred)
    support = sum(r[3] for r in rows)
    return sum(r[idx] * r[3] for r in rows) / support if support else 0.0


def precision_score(y_true, y_pred, **_):
    return _weighted(y_true, y_pred, 0)


def recall_score(y_true, y_pred, **_):
    return _weighted(y_true, y_pred, 1)


def f1_score(y_true, y_pred, **_):
    return _weighted(y_true, y_pred, 2)

st.set_page_config(
    page_title="Deepfake Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASETS = [
    APP_DIR / "deepfake_dashboard_demo_dataset.csv",
    APP_DIR / "deepfake_dashboard_demo_dataset (1).csv",
]
REQUIRED_COLUMNS = [
    "Media_ID", "Media_Type", "Actual_Label", "Predicted_Label",
    "Confidence", "Model", "Detection_Date", "Manipulation_Type", "Dataset_Source",
]
LABEL_COLORS = {"Deepfake": "#ff6b6b", "Real": "#42c6a5"}
CHART_MARGIN = dict(t=20, b=20, l=10, r=10)

# ---------- Styling ----------
st.markdown("""
<style>
    [data-testid="stMetric"] {
        background: #1b2230;
        border: 1px solid #30394b;
        padding: 16px;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"] {color: #b8c3d6;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Deepfake Detection Analytics")
st.caption("Explore media classifications, model predictions, confidence scores and detection trends.")


# ---------- Load data ----------
def _clean(data: pd.DataFrame) -> pd.DataFrame:
    data.columns = [str(c).strip() for c in data.columns]
    missing = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    for col in ["Media_ID", "Media_Type", "Actual_Label", "Predicted_Label",
                "Model", "Manipulation_Type", "Dataset_Source"]:
        data[col] = data[col].astype("string").str.strip()

    data["Confidence"] = pd.to_numeric(data["Confidence"], errors="coerce")
    # Accept confidences given as percentages (e.g. 87.5) as well as fractions (0.875)
    if data["Confidence"].max(skipna=True) > 1:
        data["Confidence"] = data["Confidence"] / 100
    data["Detection_Date"] = pd.to_datetime(data["Detection_Date"], errors="coerce")
    data["Manipulation_Type"] = data["Manipulation_Type"].replace("", pd.NA).fillna("None")
    data = data.dropna(subset=["Actual_Label", "Predicted_Label", "Confidence"])
    data["Correct"] = data["Actual_Label"] == data["Predicted_Label"]
    return data.reset_index(drop=True)


@st.cache_data
def load_csv(source) -> pd.DataFrame:
    # keep_default_na=False so the literal text "None" (no manipulation) is not turned into NaN
    data = pd.read_csv(source, keep_default_na=False, na_values=["", "NA", "NaN", "nan", "null"])
    return _clean(data)


with st.sidebar:
    st.header("⚙️ Dashboard controls")
    uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])
    st.caption("If you do not upload a file, the app uses the demo CSV stored beside app.py.")

try:
    if uploaded_file is not None:
        df = load_csv(uploaded_file)
    else:
        default_path = next((p for p in DEFAULT_DATASETS if p.exists()), None)
        if default_path is None:
            raise FileNotFoundError
        df = load_csv(str(default_path))
except FileNotFoundError:
    st.error("Dataset file not found. Upload your CSV in the sidebar, or place it in the same folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

if df.empty:
    st.error("The dataset has no usable rows.")
    st.stop()

# ---------- Sidebar filters ----------
with st.sidebar:
    st.subheader("Filter records")

    def options(col):
        return sorted(df[col].dropna().unique().tolist())

    media_options = options("Media_Type")
    model_options = options("Model")
    actual_options = options("Actual_Label")
    predicted_options = options("Predicted_Label")
    source_options = options("Dataset_Source")
    manip_options = options("Manipulation_Type")

    selected_media = st.multiselect("Media type", media_options, default=media_options)
    selected_models = st.multiselect("Detection model", model_options, default=model_options)
    selected_actual = st.multiselect("Actual label", actual_options, default=actual_options)
    selected_predicted = st.multiselect("Predicted label", predicted_options, default=predicted_options)
    selected_sources = st.multiselect("Dataset source", source_options, default=source_options)
    selected_manip = st.multiselect("Manipulation type", manip_options, default=manip_options)

    conf_range = st.slider("Confidence range", 0.0, 1.0, (0.0, 1.0), step=0.01)

    valid_dates = df["Detection_Date"].dropna()
    if not valid_dates.empty:
        date_range = st.date_input(
            "Detection date range",
            value=(valid_dates.min().date(), valid_dates.max().date()),
            min_value=valid_dates.min().date(),
            max_value=valid_dates.max().date(),
        )
    else:
        date_range = None

filtered = df[
    df["Media_Type"].isin(selected_media)
    & df["Model"].isin(selected_models)
    & df["Actual_Label"].isin(selected_actual)
    & df["Predicted_Label"].isin(selected_predicted)
    & df["Dataset_Source"].isin(selected_sources)
    & df["Manipulation_Type"].isin(selected_manip)
    & df["Confidence"].between(conf_range[0], conf_range[1])
].copy()

if date_range and isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date = pd.Timestamp(date_range[0])
    end_date = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
    filtered = filtered[(filtered["Detection_Date"] >= start_date) & (filtered["Detection_Date"] < end_date)]

if filtered.empty:
    st.warning("No records match the selected filters. Change or clear the filters in the sidebar.")
    st.stop()

# ---------- KPI calculations ----------
y_true = filtered["Actual_Label"].astype(str)
y_pred = filtered["Predicted_Label"].astype(str)
labels = sorted(set(y_true.unique()) | set(y_pred.unique()))
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

total = len(filtered)
deepfake_count = int((filtered["Actual_Label"] == "Deepfake").sum())
real_count = int((filtered["Actual_Label"] == "Real").sum())
avg_conf = filtered["Confidence"].mean()
missed_fakes = int(((filtered["Actual_Label"] == "Deepfake") & (filtered["Predicted_Label"] == "Real")).sum())
false_alarms = int(((filtered["Actual_Label"] == "Real") & (filtered["Predicted_Label"] == "Deepfake")).sum())

st.subheader("Dataset overview")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total records", f"{total:,}")
k2.metric("Actual deepfakes", f"{deepfake_count:,}")
k3.metric("Actual real media", f"{real_count:,}")
k4.metric("Prediction accuracy", f"{accuracy:.1%}")
k5.metric("Average confidence", f"{avg_conf:.1%}")
st.caption(f"Showing {total:,} of {len(df):,} records after applying filters.")


def style(fig, **kwargs):
    fig.update_layout(template="plotly_dark", margin=CHART_MARGIN, **kwargs)
    return fig


tab_overview, tab_eval, tab_conf, tab_data = st.tabs(
    ["📊 Overview", "🎯 Model evaluation", "📈 Confidence analysis", "🗂️ Data explorer"]
)

# ---------- Overview ----------
with tab_overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Actual label distribution")
        label_counts = filtered["Actual_Label"].value_counts().rename_axis("Label").reset_index(name="Records")
        fig = px.pie(label_counts, names="Label", values="Records", hole=0.55,
                     color="Label", color_discrete_map=LABEL_COLORS)
        st.plotly_chart(style(fig, legend_title_text=""), width="stretch")

    with right:
        st.subheader("Media type distribution")
        media_counts = filtered["Media_Type"].value_counts().rename_axis("Media type").reset_index(name="Records")
        fig = px.bar(media_counts, x="Media type", y="Records", text="Records",
                     color="Media type", color_discrete_sequence=["#5b8ff9", "#61ddaa", "#f6bd16"])
        st.plotly_chart(style(fig, showlegend=False), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Manipulation type")
        manipulation = filtered["Manipulation_Type"].value_counts().rename_axis("Manipulation").reset_index(name="Records")
        fig = px.bar(manipulation, x="Records", y="Manipulation", orientation="h",
                     color="Records", color_continuous_scale="Teal")
        st.plotly_chart(style(fig, coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}),
                        width="stretch")

    with right:
        st.subheader("Detection records over time")
        trend_data = filtered.dropna(subset=["Detection_Date"]).copy()
        if not trend_data.empty:
            trend_data["Month"] = trend_data["Detection_Date"].dt.to_period("M").dt.to_timestamp()
            monthly = trend_data.groupby(["Month", "Actual_Label"]).size().reset_index(name="Records")
            fig = px.line(monthly, x="Month", y="Records", color="Actual_Label", markers=True,
                          color_discrete_map=LABEL_COLORS)
            st.plotly_chart(style(fig, xaxis_title="Month", yaxis_title="Number of records",
                                  legend_title_text=""), width="stretch")
        else:
            st.info("No valid dates available for the selected records.")

    st.subheader("Media type by dataset source")
    src = filtered.groupby(["Dataset_Source", "Media_Type"]).size().reset_index(name="Records")
    fig = px.bar(src, x="Dataset_Source", y="Records", color="Media_Type", barmode="group",
                 color_discrete_sequence=["#5b8ff9", "#61ddaa", "#f6bd16"])
    st.plotly_chart(style(fig, xaxis_title="Dataset source", legend_title_text="Media type"), width="stretch")

# ---------- Model evaluation ----------
with tab_eval:
    st.subheader("Model evaluation")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy", f"{accuracy:.1%}")
    m2.metric("Weighted precision", f"{precision:.1%}")
    m3.metric("Weighted recall", f"{recall:.1%}")
    m4.metric("Weighted F1-score", f"{f1:.1%}")
    m5.metric("Missed deepfakes", f"{missed_fakes:,}", help="Actual Deepfake predicted as Real (false negatives)")
    m6.metric("False alarms", f"{false_alarms:,}", help="Actual Real predicted as Deepfake (false positives)")
    st.caption("Metrics compare Actual_Label with Predicted_Label for the currently filtered records. "
               "Weighted averages account for class size.")

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("**Confusion matrix**")
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        fig = px.imshow(cm_df, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Predicted label", y="Actual label", color="Records"))
        st.plotly_chart(style(fig), width="stretch")

    with right:
        st.markdown("**Performance by model**")
        model_perf = (
            filtered.groupby("Model")
            .apply(lambda g: pd.Series({
                "Records": len(g),
                "Accuracy": accuracy_score(g["Actual_Label"].astype(str), g["Predicted_Label"].astype(str)),
                "F1-score": f1_score(g["Actual_Label"].astype(str), g["Predicted_Label"].astype(str),
                                     average="weighted", zero_division=0),
                "Average confidence": g["Confidence"].mean(),
            }), include_groups=False)
            .reset_index()
            .sort_values("Accuracy", ascending=False)
        )
        model_perf["Records"] = model_perf["Records"].astype(int)
        fig = px.bar(model_perf, x="Model", y="Accuracy",
                     text=model_perf["Accuracy"].map(lambda x: f"{x:.1%}"),
                     range_y=[0, 1], color="Accuracy", color_continuous_scale="Viridis")
        st.plotly_chart(style(fig, coloraxis_showscale=False, yaxis_tickformat=".0%"), width="stretch")
        st.dataframe(
            model_perf, width="stretch", hide_index=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", format="percent", min_value=0, max_value=1),
                "F1-score": st.column_config.NumberColumn("F1-score", format="percent"),
                "Average confidence": st.column_config.NumberColumn("Average confidence", format="percent"),
            },
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Accuracy by media type and model**")
        acc_media = filtered.groupby(["Media_Type", "Model"])["Correct"].mean().reset_index(name="Accuracy")
        pivot = acc_media.pivot(index="Media_Type", columns="Model", values="Accuracy")
        fig = px.imshow(pivot, text_auto=".1%", aspect="auto", color_continuous_scale="Viridis",
                        zmin=0, zmax=1, labels=dict(x="Model", y="Media type", color="Accuracy"))
        st.plotly_chart(style(fig), width="stretch")
    with right:
        st.markdown("**Detection rate by manipulation type** (actual deepfakes only)")
        fakes = filtered[filtered["Actual_Label"] == "Deepfake"]
        if not fakes.empty:
            det = fakes.groupby("Manipulation_Type")["Correct"].mean().reset_index(name="Detection rate")
            fig = px.bar(det.sort_values("Detection rate"), x="Detection rate", y="Manipulation_Type",
                         orientation="h", text=det.sort_values("Detection rate")["Detection rate"].map(lambda x: f"{x:.1%}"),
                         range_x=[0, 1], color_discrete_sequence=["#ff6b6b"])
            st.plotly_chart(style(fig, xaxis_tickformat=".0%", yaxis_title="Manipulation type"), width="stretch")
        else:
            st.info("No actual deepfakes in the current selection.")

# ---------- Confidence ----------
with tab_conf:
    st.subheader("Confidence score analysis")
    left, right = st.columns(2)
    with left:
        st.markdown("**Confidence distribution by actual label**")
        fig = px.histogram(filtered, x="Confidence", color="Actual_Label", nbins=25,
                           barmode="overlay", opacity=0.75, color_discrete_map=LABEL_COLORS)
        st.plotly_chart(style(fig, xaxis_tickformat=".0%", legend_title_text=""), width="stretch")
    with right:
        st.markdown("**Confidence: correct vs incorrect predictions**")
        box_data = filtered.assign(Outcome=filtered["Correct"].map({True: "Correct", False: "Incorrect"}))
        fig = px.box(box_data, x="Model", y="Confidence", color="Outcome",
                     color_discrete_map={"Correct": "#42c6a5", "Incorrect": "#ff6b6b"})
        st.plotly_chart(style(fig, yaxis_tickformat=".0%", legend_title_text=""), width="stretch")

# ---------- Data explorer ----------
with tab_data:
    st.subheader("Explore detection records")
    search_text = st.text_input("Search by Media ID")
    only_errors = st.checkbox("Show only misclassified records")
    table_data = filtered.copy()
    if search_text:
        table_data = table_data[table_data["Media_ID"].astype(str).str.contains(search_text, case=False, na=False, regex=False)]
    if only_errors:
        table_data = table_data[~table_data["Correct"]]

    st.dataframe(
        table_data[REQUIRED_COLUMNS + ["Correct"]], width="stretch", hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", format="percent", min_value=0, max_value=1),
            "Detection_Date": st.column_config.DateColumn("Detection_Date", format="YYYY-MM-DD"),
        },
    )
    st.caption(f"{len(table_data):,} records shown.")

    csv_bytes = table_data[REQUIRED_COLUMNS].to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
    st.download_button(
        "⬇️ Download filtered records as CSV",
        data=csv_bytes,
        file_name="deepfake_filtered_records.csv",
        mime="text/csv",
    )

st.caption("Note: This dashboard analyses the labels and predictions already present in the CSV. "
           "It does not independently detect deepfakes from uploaded images, videos or audio.")
