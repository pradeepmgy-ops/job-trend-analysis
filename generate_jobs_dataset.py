"""Synthetic Indian job postings dataset (2024-01 to 2026-10) with built-in trends."""
import random
import numpy as np
import pandas as pd

random.seed(42); np.random.seed(42)

MONTHS = pd.date_range("2024-01-01", "2026-10-01", freq="MS")
N = len(MONTHS)

ROLES = {
    "ML/AI Engineer": ["Machine Learning Engineer", "AI Engineer", "NLP Engineer", "Deep Learning Engineer", "Computer Vision Engineer", "LLM Engineer"],
    "Data Scientist": ["Data Scientist", "Senior Data Scientist", "Junior Data Scientist"],
    "Data Analyst": ["Data Analyst", "Business Analyst", "BI Analyst", "Analytics Associate"],
    "Data Engineer": ["Data Engineer", "Big Data Engineer", "ETL Developer", "Senior Data Engineer"],
    "Software/Backend": ["Backend Developer", "Software Engineer", "Full Stack Developer", "Java Developer", "Python Developer"],
}
ROLE_TEXT = {
    "ML/AI Engineer": ["train and deploy machine learning models", "build neural network pipelines", "optimize model inference latency", "fine-tune transformer models", "productionize ML systems with MLOps"],
    "Data Scientist": ["perform statistical analysis and hypothesis testing", "build predictive models for business problems", "run A/B experiments and present insights", "engineer features and tune models"],
    "Data Analyst": ["build dashboards and weekly reports", "analyze business metrics and KPIs", "clean data and present insights to stakeholders", "write queries to support decision making"],
    "Data Engineer": ["design scalable data pipelines", "maintain data warehouse and orchestration jobs", "build batch and streaming ingestion", "optimize ETL performance"],
    "Software/Backend": ["develop REST APIs and microservices", "write clean maintainable backend code", "design database schemas and services", "participate in code reviews and system design"],
}
FILLER = ["Join a fast growing team.", "Work with cross functional teams.", "Strong communication skills required.", "Hybrid work culture.",
          "Competitive compensation and learning budget.", "Ownership mindset is a must.", "Immediate joiners preferred.", "Exposure to agile practices."]
GENERIC = ["collaborate with product and engineering teams", "work with large datasets", "deliver high quality solutions", "solve complex technical problems", "document and present your work"]
COMPANIES = ["Zenvora", "Kalpa Labs", "NimbusWorks", "Bharat Analytics", "QuantLeaf", "Orbitek", "Datasutra", "Pixelforge", "Metrix AI", "CloudNest"]
CITIES = ["Bangalore", "Hyderabad", "Pune", "Chennai", "Mumbai", "Gurugram", "Noida", "Kolkata"]
LEVELS = [("fresher", "0-1 years"), ("mid", "2-5 years"), ("senior", "6+ years")]

# Skill probability: (start, end) linearly interpolated -> baked-in trends
SKILL_P = {
    "python": (0.70, 0.72), "sql": (0.55, 0.53), "pytorch": (0.12, 0.22), "tensorflow": (0.20, 0.09),
    "llm": (0.02, 0.28), "rag": (0.00, 0.18), "langchain": (0.01, 0.15), "hugging face": (0.03, 0.14),
    "spark": (0.14, 0.13), "aws": (0.25, 0.30), "docker": (0.15, 0.20),
    "power bi": (0.14, 0.15), "tableau": (0.15, 0.07),
}
# Role mix at start and end
MIX_START = np.array([0.12, 0.18, 0.28, 0.17, 0.25])
MIX_END   = np.array([0.26, 0.15, 0.17, 0.17, 0.25])
ROLE_KEYS = list(ROLES)
# role-skill affinity so models have signal
BOOST = {"ML/AI Engineer": ["pytorch","tensorflow","llm","rag","langchain","hugging face"],
         "Data Analyst": ["power bi","tableau","sql"], "Data Engineer": ["spark","aws","sql","docker"],
         "Data Scientist": ["python","sql"], "Software/Backend": ["docker","aws"]}

rows = []
for i, m in enumerate(MONTHS):
    t = i / (N - 1)
    n_posts = int(np.random.normal(320, 25) * (1 + 0.25 * t))
    mix = MIX_START * (1 - t) + MIX_END * t
    mix /= mix.sum()
    for _ in range(n_posts):
        role = np.random.choice(ROLE_KEYS, p=mix)
        title = random.choice(ROLES[role])
        # 8% of titles are generic/noisy to keep it realistic
        lvl, yrs = random.choice(LEVELS)
        skills = []
        for s, (a, b) in SKILL_P.items():
            p = a * (1 - t) + b * t
            if s in BOOST[role]: p = min(0.95, p * 1.8 + 0.05)
            elif role == "Software/Backend" and s in ("pytorch","tensorflow","llm","rag","langchain","hugging face"): p *= 0.2
            if random.random() < p: skills.append(s)
        random.shuffle(skills)
        def duty(r=role):
            x = random.random()
            if x < 0.30: r = random.choice(ROLE_KEYS)          # overlapping duties across roles
            elif x < 0.45: return random.choice(GENERIC)       # vague generic duty
            return random.choice(ROLE_TEXT[r])
        desc = (f"{random.choice(COMPANIES)} is hiring in {random.choice(CITIES)}. "
                f"You will {duty()} and {duty()}. "
                f"Experience: {yrs} ({lvl}). Required skills: {', '.join(skills) if skills else 'strong fundamentals'}. "
                f"{random.choice(FILLER)} {random.choice(FILLER)} Ref {random.randint(10000,99999)}.")
        day = random.randint(1, 28)
        rows.append({"title": title, "description": desc, "date": m.replace(day=day).strftime("%Y-%m-%d"),
                     "company": random.choice(COMPANIES), "location": random.choice(CITIES), "seniority": lvl})

df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.to_csv("jobs.csv", index=False)
print(df.shape); print(df.head(3).to_string())
