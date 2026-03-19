import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (KFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")


def print_header(msg):
    print("\n" + "=" * 80)
    print(msg)
    print("=" * 80 + "\n")


def infer_task(y):
    if y.dtype in ["int64", "int32", "int16", "int8"]:
        if y.nunique() <= 15:
            return "classification"
        else:
            return "regression"
    if y.dtype in ["float64", "float32", "float16"]:
        return "regression"
    if y.dtype == "object" or pd.api.types.is_categorical_dtype(y):
        return "classification"
    return "regression"


def eda_report(df: pd.DataFrame, target: str):
    print_header("Exploratory Data Analysis (EDA)")
    print("Shape:", df.shape)
    print("Columns:")
    print(df.dtypes)

    missing = df.isnull().sum().sort_values(ascending=False)
    print("\nMissing values (non-zero):")
    print(missing[missing > 0])

    print("\nTarget distribution:")
    print(df[target].describe(include="all"))

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if target in num_cols:
        num_cols.remove(target)
    if target in cat_cols:
        cat_cols.remove(target)

    if num_cols:
        print_header("Numeric summary")
        print(df[num_cols].describe().T)

    if cat_cols:
        print_header("Categorical summary")
        for col in cat_cols:
            print(f"  {col}: {df[col].nunique()} unique")

    print_header("Correlation matrix (numeric)")
    corr = df[num_cols + [target]] if target in num_cols else df[num_cols]
    if not corr.empty:
        corr_matrix = corr.corr()
        print(corr_matrix[target].sort_values(ascending=False) if target in corr.columns else corr_matrix)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation matrix")
        plt.tight_layout()
        plt.savefig("eda_correlation.png")
        print("Saved correlation heatmap to eda_correlation.png")

    print_header("Sample plots")
    for col in (num_cols[:3] + cat_cols[:3]):
        plt.figure(figsize=(6, 4))
        if col in num_cols:
            sns.histplot(df[col].dropna(), kde=True)
            plt.title(f"Histogram: {col}")
        else:
            sns.countplot(y=col, data=df, order=df[col].value_counts().iloc[:15].index)
            plt.title(f"Countplot: {col}")
        plt.tight_layout()
        safe_name = col.replace(" ", "_").replace("/", "_")
        plt.savefig(f"eda_{safe_name}.png")
    print("Saved first 6 feature plots (hist/count) as eda_*.png")


def build_pipeline(df, target):
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])

    return X, y, preprocessor


def evaluate_models(X, y, preprocessor, task):
    models = []
    scoring = "r2" if task == "regression" else "accuracy"

    if task == "classification":
        models = [
            ("LogisticRegression", LogisticRegression(max_iter=500, solver="liblinear")),
            ("RandomForestClassifier", RandomForestClassifier(n_estimators=100, random_state=42)),
            ("SVC", SVC(kernel="rbf", probability=True)),
            ("DecisionTreeClassifier", DecisionTreeClassifier(random_state=42)),
        ]
    else:
        models = [
            ("LinearRegression", LinearRegression()),
            ("RandomForestRegressor", RandomForestRegressor(n_estimators=100, random_state=42)),
            ("SVR", SVR()),
            ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=42)),
        ]

    from sklearn.pipeline import Pipeline

    results = []

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, estimator in models:
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ])
        cv_scores = cross_val_score(pipe, X, y, cv=kf, scoring=scoring, n_jobs=-1)
        mean_score = float(np.mean(cv_scores))
        std_score = float(np.std(cv_scores))
        results.append((name, mean_score, std_score, pipe))
        print(f"{name}: {scoring} = {mean_score:.4f} ± {std_score:.4f}")

    if task == "classification":
        results.sort(key=lambda x: x[1], reverse=True)
    else:
        results.sort(key=lambda x: x[1], reverse=True)

    return results


def train_and_report(best_pipe, X, y, task):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if task=="classification" else None)

    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    print_header("Best model performance on hold-out test set")
    from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score

    if task == "classification":
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification report:\n", classification_report(y_test, y_pred))
    else:
        print("MAE:", mean_absolute_error(y_test, y_pred))
        print("MSE:", mean_squared_error(y_test, y_pred))
        print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
        print("R2:", r2_score(y_test, y_pred))

    return best_pipe


def main():
    parser = argparse.ArgumentParser(description="AI Data Analyst: EDA + model recommendation")
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    parser.add_argument("--target", required=True, help="Name of target variable column")
    parser.add_argument("--task", choices=["auto", "classification", "regression"], default="auto", help="Task type")

    args = parser.parse_args()
    data_path = Path(args.data)

    if not data_path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")

    df = pd.read_csv(data_path)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in data")

    eda_report(df, args.target)

    y = df[args.target]
    task = args.task
    if task == "auto":
        task = infer_task(y)
    print_header(f"Detected task: {task}")

    X, y, preprocessor = build_pipeline(df, args.target)

    results = evaluate_models(X, y, preprocessor, task)

    best_name, best_score, best_std, best_pipe = results[0]
    print_header(f"Recommended model: {best_name}")
    print(f"Cross-validation score ({'r2' if task=='regression' else 'accuracy'}): {best_score:.4f} ± {best_std:.4f}")

    trained_model = train_and_report(best_pipe, X, y, task)

    model_file = "best_model.pkl"
    try:
        import joblib

        joblib.dump(trained_model, model_file)
        print(f"Saved trained model to {model_file}")
    except ImportError:
        print("joblib not installed - skipping model serialization")


if __name__ == "__main__":
    main()
