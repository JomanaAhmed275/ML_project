import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataPreprocessor:

    def __init__(self, file_path):
        self.df = pd.read_csv(file_path)
        self.encoders = {}
        self.scaler = StandardScaler()

    # =======================
    # 1. EXPLORE
    # =======================
    def explore_data(self):
        print(self.df.head())
        print(self.df.info())
        print(self.df.describe())
        return self.df

    # =======================
    # 2. FIX DATA TYPES
    # =======================
    def fix_data_types(self):

        self.df['unit_price'] = (
            self.df['unit_price']
            .astype(str)
            .str.replace('$', '', regex=False)
            .str.replace(',', '', regex=False)
        )

        self.df['unit_price'] = pd.to_numeric(self.df['unit_price'], errors='coerce')
        self.df['quantity'] = pd.to_numeric(self.df['quantity'], errors='coerce')

        return self.df

    # =======================
    # 3. CLEAN CATEGORICALS
    # =======================
    def clean_categoricals(self):

        for col in ['product_category', 'region', 'payment_method']:
            self.df[col] = (
                self.df[col]
                .astype(str)
                .str.strip()
                .str.title()
            )

        return self.df

    # =======================
    # 4. HANDLE INVALID VALUES
    # =======================
    def handle_invalid_values(self):

        self.df.loc[self.df['unit_price'] < 0, 'unit_price'] = np.nan
        self.df.loc[~self.df['customer_rating'].between(1, 5), 'customer_rating'] = np.nan
        self.df.loc[~self.df['discount'].between(0, 1), 'discount'] = np.nan

        return self.df

    # =======================
    # 5. HANDLE MISSING VALUES
    # =======================
    def handle_missing_values(self):

        num_cols = [
            'unit_price', 'quantity', 'discount',
            'delivery_days', 'customer_rating', 'revenue'
        ]

        for col in num_cols:
            self.df[col] = self.df[col].fillna(self.df[col].median())

        for col in ['payment_method', 'region', 'product_category']:
            self.df[col] = self.df[col].fillna(self.df[col].mode()[0])

        return self.df

    # =======================
    # 6. DATE FEATURE (FIXED)
    # =======================
    def clean_date(self):

        self.df['order_date'] = pd.to_datetime(
            self.df['order_date'],
            errors='coerce'
        )

        self.df = self.df.dropna(subset=['order_date'])

        self.df['month'] = self.df['order_date'].dt.month

        self.df.drop('order_date', axis=1, inplace=True)

        return self.df

    # =======================
    # 7. OUTLIERS
    # =======================
    def remove_outliers(self):

        cols = ['unit_price', 'revenue', 'quantity', 'delivery_days']

        self.df = self.df.dropna(subset=cols)

        for col in cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1

            self.df = self.df[
                self.df[col].between(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
            ]

        return self.df

    # =======================
    # 8. DROP IDS
    # =======================
    def drop_columns(self):

        self.df.drop(['order_id', 'customer_id'], axis=1, inplace=True)

        return self.df

    # =======================
    # 9. SAVE CLEAN DATA
    # =======================
    def save_clean_for_eda(self):
        self.df.to_csv("data/clean_data.csv", index=False)

    # =======================
    # 10. ENCODING
    # =======================
    def encode_data(self):

        for col in ['product_category', 'region', 'payment_method']:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.encoders[col] = le

        return self.df

    # =======================
    # 11. SCALING
    # =======================
    def scale_data(self):

        numeric_cols = [
            'unit_price', 'quantity', 'discount',
            'delivery_days', 'customer_rating', 'month'
        ]

        self.df[numeric_cols] = self.scaler.fit_transform(self.df[numeric_cols])

        return self.df

    # =======================
    # 12. SAVE FOR ML
    # =======================
    def save_model_data(self):
        self.df.to_csv("data/model_data.csv", index=False)

    # =======================
    # 13. SPLIT
    # =======================
    def get_features_target(self):

        X = self.df.drop('revenue', axis=1)
        y = self.df['revenue']

        return X, y