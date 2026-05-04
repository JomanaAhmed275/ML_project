from data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor("data/ecommerce_sales_dirty_5000.csv")

# ======================
# STEP 1: CLEANING
# ======================
preprocessor.explore_data()
preprocessor.fix_data_types()
preprocessor.clean_categoricals()
preprocessor.handle_invalid_values()
preprocessor.handle_missing_values()
preprocessor.clean_date()
preprocessor.remove_outliers()
preprocessor.drop_columns()

# ======================
# SAVE FOR EDA
# ======================
preprocessor.save_clean_for_eda()

print("\nCLEAN DATA READY FOR EDA")
print(preprocessor.df.head())


# ======================
# STEP 2: MODEL PREPARATION
# ======================
preprocessor.encode_data()
preprocessor.scale_data()

# ======================
# SAVE FOR ML
# ======================
preprocessor.save_model_data()

print("\nMODEL DATA READY")
print(preprocessor.df.head())