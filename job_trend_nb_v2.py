"""
Job Market Trend Analysis with Naive Bayes
Expected CSV columns: title, description, date   (rename in CONFIG if different)
Run: python job_trend_nb.py
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

# ---------------- CONFIG ----------------
CSV_PATH = "jobs.csv"
TITLE_COL, DESC_COL, DATE_COL = "title", "description", "date"

# Weak labels from job title (order matters: first match wins)
ROLE_RULES = {
    "ML/AI Engineer": r"machine learning|ml engineer|ai engineer|deep learning|nlp|computer vision|llm",
    "Data Scientist": r"data scientist",
    "Data Analyst": r"data analyst|business analyst|bi analyst|analytics",
    "Data Engineer": r"data engineer|etl|big data",
    "Software/Backend": r"backend|software engineer|developer|full stack|java|python developer",
}

# Skills to track over time (keyword frequency, often more insightful than a model)
SKILLS = ["python", "sql", "pytorch", "tensorflow", "llm", "rag", "langchain",
          "spark", "aws", "docker", "power bi", "tableau", "hugging face"]
# ----------------------------------------


def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|[^a-z\s+#]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def weak_label(title: str):
    t = str(title).lower()
    for label, pattern in ROLE_RULES.items():
        if re.search(pattern, t):
            return label
    return None


def main():
    df = pd.read_csv(CSV_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, DESC_COL, TITLE_COL])

    # Dedupe reposted jobs 🔁
    df = df.drop_duplicates(subset=[TITLE_COL, DESC_COL])

    df["clean_desc"] = df[DESC_COL].apply(clean)
    df["role"] = df[TITLE_COL].apply(weak_label)

    labeled = df.dropna(subset=["role"])
    print(f"Labeled rows: {len(labeled)} / {len(df)}")
    print(labeled["role"].value_counts(), "\n")

    # ---------- Train + compare models ----------
    X_train, X_test, y_train, y_test = train_test_split(
        labeled["clean_desc"], labeled["role"],
        test_size=0.2, stratify=labeled["role"], random_state=42,
    )
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                          stop_words="english", min_df=3)
    Xtr, Xte = vec.fit_transform(X_train), vec.transform(X_test)

    models = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }
    best_name, best_model, best_f1 = None, None, -1
    for name, model in models.items():
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        f1 = f1_score(y_test, preds, average="macro")
        acc = (preds == y_test).mean()
        print(f"=== {name} ===")
        print(f"   Got ~{acc*100:.0f} out of 100 postings right")
        print(classification_report(y_test, preds))
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    # Keep NB as the "star" for the project, but note who won 😏
    print(f"Best by macro-F1: {best_name}")
    nb = models["MultinomialNB"]

    # ---------- Predict role for ALL postings ----------
    df["pred_role"] = nb.predict(vec.transform(df["clean_desc"]))
    df["month"] = df[DATE_COL].dt.to_period("M").dt.to_timestamp()

    # ---------- Trend 1: role share over time ----------
    role_counts = df.groupby(["month", "pred_role"]).size().unstack(fill_value=0)
    role_share = role_counts.div(role_counts.sum(axis=1), axis=0)
    role_share.rolling(3, min_periods=1).mean().plot(figsize=(10, 5))
    plt.title("Predicted role share over time (3-month rolling avg)")
    plt.ylabel("Share of postings")
    plt.tight_layout()
    plt.savefig("role_trends.png", dpi=150)
    plt.close()

    # ---------- Trend 2: skill frequency over time ----------
    skill_share = pd.DataFrame(index=sorted(df["month"].unique()))
    for skill in SKILLS:
        pat = rf"\b{re.escape(skill)}\b"
        has = df["clean_desc"].str.contains(pat, regex=True)
        skill_share[skill] = has.groupby(df["month"]).mean()

    # Easy numbers: avg share in first 3 months vs last 3 months
    start = skill_share.head(3).mean() * 100
    end = skill_share.tail(3).mean() * 100
    change = (end - start).sort_values(ascending=False)

    print("\nSKILL TRENDS (out of 100 postings, first 3 months -> last 3 months)")
    for skill, diff in change.items():
        arrow = "UP  " if diff > 1 else ("DOWN" if diff < -1 else "FLAT")
        print(f"  {arrow} {skill:<13} {start[skill]:5.1f} -> {end[skill]:5.1f}  ({diff:+.1f} points)")

    slopes = change  # used below to pick the top skills for the chart

    top = slopes.head(5).index
    skill_share[top].rolling(3, min_periods=1).mean().plot(figsize=(10, 5))
    plt.title("Top rising skills in job postings")
    plt.ylabel("Share of postings mentioning skill")
    plt.tight_layout()
    plt.savefig("skill_trends.png", dpi=150)
    plt.close()

    role_share.to_csv("role_share_by_month.csv")
    skill_share.to_csv("skill_share_by_month.csv")
    print("\nSaved: role_trends.png, skill_trends.png, and 2 CSVs ✅")


if __name__ == "__main__":
    main()
