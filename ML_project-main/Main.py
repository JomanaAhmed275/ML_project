from data_preprocessing import *

def main():
    df = load_data("Data/Movie_Revenue.csv")

    target_col = "revenue_million"

    # Exploration
    describe_data(df)
    check_missing(df)
    unique_values(df)

    # Cleaning
    df = remove_duplicates(df)
    df = standardize_labels(df)
    df = handle_missing(df)

    # Save before encoding
    df.to_csv("before_processing.csv", index=False)

    # Encoding
    df_encoded = encode_data(df)

    # Split target
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]

    # Scaling
    X_scaled = minmax_scale(X)

    # PCA
    X_pca = apply_pca(X_scaled)

    # Final dataset
    final_df = X_scaled.copy()
    final_df[target_col] = y

    final_df.to_csv("after_processing.csv", index=False)

    print("\nProcessing Done ✅")


main()