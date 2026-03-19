# AI Quantitative Data Analyst (AutoML + RAG + LLM)

An intelligent data analyst system that performs automated exploratory data analysis, model selection, explainable AI insights, and Retrieval-Augmented LLM reasoning.

## Main Features

- Dataset-agnostic CSV upload
- Automated EDA (missing values, correlation, outlier detection)
- AutoML model comparison (Classification + Regression)
- Model leaderboard and recommendation
- Feature importance visualization
- LLM-based analytical explanation
- Lightweight Retrieval Augmented Generation (RAG) for grounded reasoning

## Tech Used

- Streamlit
- Scikit-learn
- Transformers (HuggingFace)
- Pandas / Seaborn / Matplotlib
- TF-IDF Retrieval (RAG)

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py