import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from transformers import pipeline


# ================= PAGE CONFIG =================
st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.title("🧠 AI Data Analyst")


# ================= LOAD LLM =================
@st.cache_resource
def load_llm():
    return pipeline(
        "text-generation",
        model="microsoft/phi-2"
    )

llm = load_llm()


# ================= SIMPLE RAG =================
def retrieve_rag_context(query):

    with open("ml_knowledge.txt", "r") as f:
        docs = f.read().split("\n")

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(docs + [query])

    sims = cosine_similarity(X[-1], X[:-1])[0]
    top_idx = sims.argsort()[-3:]

    context = " ".join([docs[i] for i in top_idx])

    return context


# ================= LLM FUNCTION =================
def generate_llm_insight(task, leaderboard, imp_df):

    best_model = leaderboard.iloc[0]["Model"]

    feature_text = (
        imp_df.to_string(index=False)
        if not imp_df.empty
        else "Feature importance not available."
    )

    rag_query = f"{task} {best_model}"
    rag_context = retrieve_rag_context(rag_query)

    prompt = f"""
Use the following machine learning knowledge to explain model performance.

Knowledge:
{rag_context}

Task Type: {task}

Best Model: {best_model}

Leaderboard:
{leaderboard.to_string(index=False)}

Important Features:
{feature_text}

Write a short analytical paragraph explaining why the best model performed better.
Do not write code.
"""

    output = llm(
        prompt,
        max_new_tokens=140,
        temperature=0.7,
        do_sample=True,
        return_full_text=False
    )

    text = output[0]["generated_text"]

    # CLEAN OUTPUT
    bad_words = ["import", "pd.", "sklearn", "Solution", "Step"]
    for w in bad_words:
        if w in text:
            text = text.split(w)[0]

    return text.strip()


# ================= FILE UPLOAD =================
file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if file:

    df = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)

    st.divider()

    # ================= EDA =================
    st.subheader("📊 Exploratory Data Analysis")

    st.write("Missing Values")
    st.dataframe(df.isnull().sum())

    num_df = df.select_dtypes(include="number")

    if not num_df.empty:

        st.write("Correlation Matrix")
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(num_df.corr(), cmap="coolwarm", ax=ax)
        st.pyplot(fig)

        st.write("Outlier Detection")
        for col in num_df.columns[:3]:
            fig2, ax2 = plt.subplots()
            sns.boxplot(x=num_df[col], ax=ax2)
            st.pyplot(fig2)

    st.divider()

    target = st.selectbox("Select Target Column", df.columns)

    if st.button("Run AutoML"):

        df_clean = df.dropna()

        X = df_clean.drop(columns=[target])
        y = df_clean[target]

        X = pd.get_dummies(X)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        task = "classification" if y.dtype == "object" or y.nunique() < 20 else "regression"
        st.success(f"Detected Task: {task}")

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        results = []

        if task == "classification":

            models = {
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Random Forest": RandomForestClassifier(),
                "SVM": SVC(),
                "Decision Tree": DecisionTreeClassifier()
            }

            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                score = accuracy_score(y_test, preds)
                results.append((name, score))

        else:

            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest": RandomForestRegressor(),
                "SVR": SVR(),
                "Decision Tree": DecisionTreeRegressor()
            }

            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                score = r2_score(y_test, preds)
                results.append((name, score))

        leaderboard = pd.DataFrame(results, columns=["Model","Score"]).sort_values("Score", ascending=False)

        st.subheader("🏆 Model Leaderboard")
        st.dataframe(leaderboard)

        best_model = leaderboard.iloc[0]["Model"]
        st.success(f"Recommended Model: {best_model}")

        imp_df = pd.DataFrame()

        if "Random Forest" in best_model:

            if task == "classification":
                fm = RandomForestClassifier()
            else:
                fm = RandomForestRegressor()

            fm.fit(X.values, y)

            imp_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": fm.feature_importances_
            }).sort_values("Importance", ascending=False).head(10)

            st.subheader("📌 Feature Importance")
            st.dataframe(imp_df)

            fig_imp, ax_imp = plt.subplots()
            sns.barplot(x="Importance", y="Feature", data=imp_df, ax=ax_imp)
            st.pyplot(fig_imp)

        st.subheader("🧠 AI Analyst Insight")

        try:
            insight = generate_llm_insight(task, leaderboard, imp_df)
            st.success(insight)
        except Exception as e:
            st.warning(f"LLM Insight error: {e}")