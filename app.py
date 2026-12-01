import io
import re

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="Job Market Trends", page_icon="📈", layout="wide")

ROLE_RULES = {
    "ML/AI Engineer": r"machine learning|ml engineer|ai engineer|deep learning|nlp|computer vision|llm",
    "Data Scientist": r"data scientist",
    "Data Analyst": r"data analyst|business analyst|bi analyst|analytics",
    "Data Engineer": r"data engineer|etl|big data",
    "Software/Backend": r"backend|software engineer|developer|full stack|java|python developer",
}
SKILLS = ["python", "sql", "pytorch", "tensorflow", "llm", "rag", "langchain",
          "spark", "aws", "docker", "power bi", "tableau", "hugging face"]


def clean(text):
    text = re.sub(r"http\S+|[^a-z\s+#]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def weak_label(title):
    t = str(title).lower()
    for label, pattern in ROLE_RULES.items():
        if re.search(pattern, t):
            return label
    return None


@st.cache_data(show_spinner="Loading and cleaning data...")
def load_df(data: bytes):
    df = pd.read_csv(io.BytesIO(data))
    need = {"title", "description", "date"}
    if not need.issubset(df.columns):
        return None, sorted(need - set(df.columns))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["title", "description", "date"])
    df = df.drop_duplicates(subset=["title", "description"]).reset_index(drop=True)
    df["clean_desc"] = df["description"].apply(clean)
    df["role"] = df["title"].apply(weak_label)
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    for s in SKILLS:
        df["skill_" + s] = df["clean_desc"].str.contains(rf"\b{re.escape(s)}\b", regex=True)
    return df, []


@st.cache_data(show_spinner="Training Naive Bayes and Logistic Regression...")
def train(clean_desc: pd.Series, role: pd.Series):
    mask = role.notna()
    X, y = clean_desc[mask], role[mask]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", min_df=3)
    Xtr, Xte = vec.fit_transform(X_tr), vec.transform(X_te)
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }
    scores = {}
    for name, m in models.items():
        m.fit(Xtr, y_tr)
        p = m.predict(Xte)
        scores[name] = {"right_out_of_100": round((p == y_te).mean() * 100, 1),
                        "macro_f1": round(f1_score(y_te, p, average="macro"), 3)}
    pred_all = models["Naive Bayes"].predict(vec.transform(clean_desc))
    return scores, pd.Series(pred_all, index=clean_desc.index)


# ---------------- Sidebar ----------------
st.sidebar.title("Controls")
up = st.sidebar.file_uploader("Upload your own CSV (title, description, date)", type="csv")
using_demo = up is None
data = up.getvalue() if up else open("jobs.csv", "rb").read()
df, missing = load_df(data)
if df is None:
    st.error(f"CSV is missing columns: {', '.join(missing)}")
    st.stop()

dmin, dmax = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if len(date_range) != 2:
    st.stop()
window = st.sidebar.slider("Smoothing (months)", 1, 6, 3)
skills_sel = st.sidebar.multiselect("Skills to compare", SKILLS, default=["llm", "rag", "tensorflow", "tableau"])

f = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]

# ---------------- Header ----------------
st.title("📈 Job Market Trend Analysis")
st.caption("Naive Bayes labels job postings. The trends come from counting those labels month by month.")
if using_demo:
    st.warning("Showing **synthetic demo data**. Trends are built in and are not real market findings. Upload a real CSV in the sidebar.")

if f["month"].nunique() < 2:
    st.info("Pick a wider date range: at least 2 months are needed for trends.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Postings in range", f"{len(f):,}")
c2.metric("Months covered", f["month"].nunique())
c3.metric("Skills tracked", len(SKILLS))

tab1, tab2, tab3, tab4 = st.tabs(["Skill trends", "Role trends", "Model scores", "Data"])

# ---------------- Skill trends ----------------
with tab1:
    share = pd.DataFrame({s: f.groupby("month")["skill_" + s].mean() * 100 for s in SKILLS})
    if skills_sel:
        st.subheader("Share of postings mentioning each skill (%)")
        st.line_chart(share[skills_sel].rolling(window, min_periods=1).mean())
    else:
        st.info("Pick at least one skill in the sidebar.")

    n = min(3, len(share) // 2)
    start, end = share.head(n).mean(), share.tail(n).mean()
    table = pd.DataFrame({"First months": start.round(1), "Last months": end.round(1)})
    table["Change (points)"] = (end - start).round(1)
    table["Trend"] = np.where(table["Change (points)"] > 1, "UP", np.where(table["Change (points)"] < -1, "DOWN", "FLAT"))
    st.subheader(f"Out of 100 postings: first {n} months vs last {n} months")
    st.dataframe(table.sort_values("Change (points)", ascending=False), width="stretch")

# ---------------- Role trends ----------------
with tab2:
    scores, pred = train(df["clean_desc"], df["role"])
    f2 = f.assign(pred_role=pred.loc[f.index])
    counts = f2.groupby(["month", "pred_role"]).size().unstack(fill_value=0)
    role_share = counts.div(counts.sum(axis=1), axis=0) * 100
    st.subheader("Predicted role share (%)")
    st.line_chart(role_share.rolling(window, min_periods=1).mean())
    first, last = role_share.head(n).mean(), role_share.tail(n).mean()
    st.dataframe(pd.DataFrame({"First months": first.round(1), "Last months": last.round(1),
                               "Change (points)": (last - first).round(1)}), width="stretch")

# ---------------- Model scores ----------------
with tab3:
    st.subheader("How many postings each model got right (out of 100)")
    cols = st.columns(len(scores))
    for col, (name, s) in zip(cols, scores.items()):
        col.metric(name, f"{s['right_out_of_100']:.0f} / 100", help=f"macro-F1 {s['macro_f1']}")
    st.bar_chart(pd.Series({k: v["right_out_of_100"] for k, v in scores.items()}))
    st.caption("Trained on description text only, with labels weakly derived from job titles. Models are trained on the full dataset, not the date range.")

# ---------------- Data ----------------
with tab4:
    st.dataframe(f[["title", "date", "description"]].head(200), width="stretch")
