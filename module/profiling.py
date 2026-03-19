import pandas as pd

def dataset_profile(df):

    profile = {}

    profile["rows"] = df.shape[0]
    profile["columns"] = df.shape[1]

    profile["missing_percent"] = (df.isnull().mean()*100).to_dict()

    profile["numeric_columns"] = list(
        df.select_dtypes(include='number').columns
    )

    profile["categorical_columns"] = list(
        df.select_dtypes(include='object').columns
    )

    return profile