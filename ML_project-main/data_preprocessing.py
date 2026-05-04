import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA


def load_data(path):
    return pd.read_csv(path)


def describe_data(df):
    print(df.head())
    print(df.info())
    print(df.describe())
    print("Shape:", df.shape)


def check_missing(df):
    print(df.isnull().sum())


def unique_values(df):
    print(df.nunique())


def remove_duplicates(df):
    df = df.drop_duplicates()
    return df


def handle_missing(df):
    imputer = SimpleImputer(strategy='mean')
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    return df


def standardize_labels(df):
    text_cols = df.select_dtypes(include='object').columns
    for col in text_cols:
        df[col] = df[col].str.strip().str.lower()
    return df


def encode_data(df):
    return pd.get_dummies(df, drop_first=True)


def minmax_scale(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    return pd.DataFrame(scaled, columns=df.columns)


def apply_pca(df, n=2):
    pca = PCA(n_components=n)
    df_pca = pca.fit_transform(df)

    print("\nPCA Variance Ratio:")
    print(pca.explained_variance_ratio_)

    return pd.DataFrame(df_pca, columns=[f'PC{i+1}' for i in range(n)])