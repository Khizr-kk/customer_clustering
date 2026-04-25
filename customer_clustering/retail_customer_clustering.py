"""Retail Store Customer Clustering
Minor Project – groups customers into segments using K-Means and visualises them with PCA.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def main():
    # 1. Load data
    df = pd.read_csv("retail_customers.csv")
    print("First few rows of the dataset:")
    print(df.head())

    # 2. Select numeric features for clustering
    features = ["total_spent", "num_transactions", "avg_basket_value", "recency_days"]
    X = df[features].copy()

    # Fill missing values (simple median strategy)
    X = X.fillna(X.median(numeric_only=True))

    # 3. Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. K-Means clustering
    k = 4  # you can experiment with 3–6
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # 5. PCA for 2D visualisation
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_scaled)
    df["pc1"] = components[:, 0]
    df["pc2"] = components[:, 1]

    # 6. Plot clusters
    plt.figure(figsize=(8, 6))
    for c in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == c]
        plt.scatter(subset["pc1"], subset["pc2"], label=f"Cluster {c}", alpha=0.7)

    plt.title("Customer Segments (PCA + K-Means)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 7. Cluster profiling
    profile = df.groupby("cluster")[features].mean().round(2)
    print("\nCluster profile (mean values):")
    print(profile)

if __name__ == "__main__":
    main()
