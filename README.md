# Job Market Trend Analysis (Naive Bayes + Streamlit)

Which AI/ML roles and skills are rising in the job market?

Naive Bayes labels each job posting with a role. Trends come from counting those labels (and skill mentions) month by month. Logistic Regression is trained alongside it as a comparison.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Data
- `jobs.csv` is **synthetic demo data** with trends built in. It is not real market data.
- Upload your own CSV in the sidebar with columns: `title`, `description`, `date`.

## How it works
1. Clean text, drop duplicate postings
2. Weak role labels from job titles (model trains on description only, so it never sees the title)
3. TF-IDF + Multinomial Naive Bayes vs Logistic Regression
4. Monthly role share and skill share, smoothed with a rolling average
5. Trend table: first N months vs last N months, in points out of 100 postings

## Deploy
Push this folder to GitHub, then deploy on Streamlit Community Cloud with `app.py` as the entry point.
