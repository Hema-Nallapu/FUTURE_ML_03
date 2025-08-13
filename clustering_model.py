

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pickle
import os

DATA_FILE = "Mall_Customers.csv"   # Make sure this file is in the same folder
MODEL_FILE = "kmeans_model.pkl"
SCALER_FILE = "scaler.pkl"
COLUMNS_FILE = "model_columns.pkl"

def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"{DATA_FILE} not found. Please place it in this folder."
        )

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    # Select numeric features
    feature_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    X = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True))

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-Means clustering
    k = 5
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    # Silhouette score
    s_score = silhouette_score(X_scaled, kmeans.labels_)
    print(f"Silhouette Score: {round(s_score, 4)}")

    # Save artifacts
    pickle.dump(kmeans, open(MODEL_FILE, "wb"))
    pickle.dump(scaler, open(SCALER_FILE, "wb"))
    pickle.dump(feature_cols, open(COLUMNS_FILE, "wb"))

    print(f"Model saved as {MODEL_FILE}, Scaler saved as {SCALER_FILE}, Columns saved as {COLUMNS_FILE}")

if __name__ == "__main__":
    main()
