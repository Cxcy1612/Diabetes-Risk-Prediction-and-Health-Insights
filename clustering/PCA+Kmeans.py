import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

from dataprocess.config import (
    CLUSTER_DATA,
    CLUSTER_PLOTS_DIR,
    CLUSTER_TABLES_DIR
)

# =====================================================
# GLOBAL CONFIG
# =====================================================

RANDOM_STATE = 42
FINAL_K = 4


# =====================================================
# LOAD DATA
# =====================================================

def load_cluster_data():

    print("\nLoading health dataset...")

    df = pd.read_parquet(CLUSTER_DATA)

    print(f"Dataset shape: {df.shape}")

    return df


# =====================================================
# RUN FINAL KMEANS
# =====================================================

def run_kmeans(X, k):

    print(f"\nRunning FINAL KMeans (k={k})...")

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    clusters = model.fit_predict(X)

    return clusters, model


# =====================================================
# CLUSTER QUALITY METRICS
# =====================================================

def clustering_metrics(X, clusters):

    print("\n==============================")
    print(" CLUSTERING QUALITY METRICS")
    print("==============================")

    sil = silhouette_score(X, clusters)
    ch = calinski_harabasz_score(X, clusters)
    db = davies_bouldin_score(X, clusters)

    print(f"Silhouette Score: {sil:.3f}")
    print(f"Calinski-Harabasz Index: {ch:.1f}")
    print(f"Davies-Bouldin Index: {db:.3f}")

    print("\nInterpretation:")
    print(" • Silhouette → higher is better (0.1–0.3 common in health data)")
    print(" • Calinski-Harabasz → higher is better")
    print(" • Davies-Bouldin → LOWER is better")

    return sil, ch, db


# =====================================================
# CLUSTER DISTRIBUTION
# =====================================================

def cluster_distribution(clusters):

    print("\n==============================")
    print(" CLUSTER DISTRIBUTION")
    print("==============================")

    counts = pd.Series(clusters).value_counts().sort_index()
    total = len(clusters)

    for c, n in counts.items():

        pct = n / total * 100
        bar = "█" * int(pct / 2)

        print(f"Cluster {c}: {n:,} ({pct:.1f}%) {bar}")


# =====================================================
# PCA VISUALIZATION
# =====================================================

def plot_pca(X, clusters):

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    explained = pca.explained_variance_ratio_ * 100

    print("\n==============================")
    print(" PCA EXPLAINED VARIANCE")
    print("==============================")

    print(f"PC1: {explained[0]:.2f}%")
    print(f"PC2: {explained[1]:.2f}%")
    print(f"Total variance retained: {explained.sum():.2f}%")

    plt.figure(figsize=(8,6))

    plt.scatter(
        X_pca[:,0],
        X_pca[:,1],
        c=clusters,
        cmap="viridis",
        alpha=0.5
    )

    plt.title("Population Segments (PCA)")
    plt.xlabel(f"PC1 ({explained[0]:.1f}%)")
    plt.ylabel(f"PC2 ({explained[1]:.1f}%)")

    plt.savefig(CLUSTER_PLOTS_DIR / "health_pca.png", dpi=300)
    plt.close()

    print(" PCA saved.")


# =====================================================
# CLUSTER PROFILES
# =====================================================

def profile_clusters(df, clusters):

    df_profile = df.copy()
    df_profile["cluster"] = clusters

    profile = df_profile.groupby("cluster").mean()

    print("\n==============================")
    print(" CLUSTER PROFILES")
    print("==============================")

    print(profile.round(2))

    profile.to_csv(
        CLUSTER_TABLES_DIR / "health_cluster_profiles.csv"
    )

    return df_profile, profile


# =====================================================
# AUTO INTERPRETATION
# =====================================================

def interpret_clusters(cluster_profile):

    overall_mean = cluster_profile.mean()
    interpretations = []

    print("\n==============================")
    print(" CLUSTER INTERPRETATION")
    print("==============================")

    for cluster_id in cluster_profile.index:

        row = cluster_profile.loc[cluster_id]

        high = [
            f for f in cluster_profile.columns
            if row[f] > overall_mean[f] * 1.15
        ]

        low = [
            f for f in cluster_profile.columns
            if row[f] < overall_mean[f] * 0.85
        ]

        text = f"\nCluster {cluster_id}:\n"

        if high:
            text += f" ↑ Higher: {', '.join(high)}\n"

        if low:
            text += f" ↓ Lower: {', '.join(low)}\n"

        risk_flags = ["BMI","HighBP","HighChol","HeartDiseaseorAttack"]

        risk_score = sum(
            row.get(f,0) > overall_mean.get(f,0)
            for f in risk_flags
        )

        if risk_score >= 2:
            text += "  HIGH-RISK population.\n"
        else:
            text += "  Lower-risk group.\n"

        print(text)

        interpretations.append({
            "cluster": cluster_id,
            "interpretation": text
        })

    pd.DataFrame(interpretations).to_csv(
        CLUSTER_TABLES_DIR / "cluster_interpretation.csv",
        index=False
    )


# =====================================================
# HEATMAP
# =====================================================

def plot_heatmap(profile):

    plt.figure(figsize=(10,8))

    sns.heatmap(
        profile.T,
        cmap="RdYlGn",
        center=0,
        linewidths=0.5
    )

    plt.title("Cluster Health Profiles")

    plt.savefig(
        CLUSTER_PLOTS_DIR / "health_cluster_heatmap.png",
        dpi=300
    )

    plt.close()

    print(" Heatmap saved.")


# =====================================================
# SAVE FINAL DATASET
# =====================================================

def save_results(df_profile):

    df_profile.to_csv(
        CLUSTER_TABLES_DIR / "population_with_clusters.csv",
        index=False
    )

    print(" Full clustered dataset saved.")


# =====================================================
# MAIN PIPELINE
# =====================================================

def run_pipeline():

    print("\n==============================")
    print(" HEALTH RISK SEGMENTATION")
    print("==============================")

    df = load_cluster_data()
    X = df.values

    print(f"\n Using FIXED K = {FINAL_K}")

    clusters, model = run_kmeans(X, FINAL_K)

    clustering_metrics(X, clusters)
    cluster_distribution(clusters)
    plot_pca(X, clusters)

    df_profile, profile = profile_clusters(df, clusters)
    interpret_clusters(profile)
    plot_heatmap(profile)
    save_results(df_profile)

    print("\n HEALTH SEGMENTATION COMPLETED")


if __name__ == "__main__":
    run_pipeline()
