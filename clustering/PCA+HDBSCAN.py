import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import hdbscan

from dataprocess.config import (
    CLUSTER_DATA,
    CLUSTER_PLOTS_DIR,
    CLUSTER_TABLES_DIR
)

RANDOM_STATE = 42


# =====================================================
# LOAD
# =====================================================

def load_data():

    print("\nLoading dataset...")
    df = pd.read_parquet(CLUSTER_DATA)

    print("Shape:", df.shape)

    return df


# =====================================================
# SCALE
# =====================================================

def scale_data(df):

    print("\nScaling features...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    return X_scaled


# =====================================================
#  SMART PCA (AUTO VARIANCE)
# =====================================================

def run_pca(X):

    print("\nRunning PCA (auto variance search)...")

    candidate_variance = [0.70, 0.80, 0.85]

    best_pca = None
    best_X = None
    best_dim = 999

    for var in candidate_variance:

        pca = PCA(
            n_components=var,
            random_state=RANDOM_STATE
        )

        X_pca = pca.fit_transform(X)

        dim = X_pca.shape[1]

        print(f"Variance={var} → {dim} dims")

        if dim < best_dim:
            best_dim = dim
            best_pca = pca
            best_X = X_pca

    print(
        f"\n Selected PCA: {best_dim} dimensions "
        f"({best_pca.explained_variance_ratio_.sum()*100:.2f}% variance)"
    )

    return best_X


# =====================================================
#  AUTO HDBSCAN
# =====================================================

def auto_hdbscan(X):

    print("\n==============================")
    print(" AUTO-TUNING HDBSCAN (PCA)")
    print("==============================")

    min_cluster_sizes = [200, 500, 1000, 2000]
    min_samples_list = [5, 10, 20]

    results = []

    for mcs in min_cluster_sizes:
        for ms in min_samples_list:

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                metric='euclidean',
                cluster_selection_method='eom'
            )

            labels = clusterer.fit_predict(X)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_ratio = np.mean(labels == -1)

            mask = labels != -1

            if n_clusters > 1 and mask.sum() > 0:

                sil = silhouette_score(
                    X[mask],
                    labels[mask]
                )
            else:
                sil = -1

            print(
                f"mcs={mcs}, ms={ms} | "
                f"clusters={n_clusters} | "
                f"noise={noise_ratio:.2%} | "
                f"sil={sil:.3f}"
            )

            #  smarter scoring
            score = sil - abs(noise_ratio - 0.15)

            results.append({
                "min_cluster_size": mcs,
                "min_samples": ms,
                "clusters": n_clusters,
                "noise_ratio": noise_ratio,
                "silhouette": sil,
                "score": score
            })

    df = pd.DataFrame(results).sort_values(
        "score",
        ascending=False
    )

    df.to_csv(CLUSTER_TABLES_DIR / "pca_hdbscan_tuning.csv", index=False)

    return df


# =====================================================
# PICK BEST
# =====================================================

def pick_best(results):

    best = results.iloc[0]

    print("\n BEST CONFIG:")
    print(best)

    return best


# =====================================================
# FINAL MODEL
# =====================================================

def run_final_hdbscan(X, best):

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=int(best["min_cluster_size"]),
        min_samples=int(best["min_samples"]),
        metric='euclidean'
    )

    labels = clusterer.fit_predict(X)

    print("\nCluster persistence:")
    print(clusterer.cluster_persistence_)

    return labels


# =====================================================
# DISTRIBUTION
# =====================================================

def cluster_distribution(labels):

    print("\nCluster Distribution:")

    counts = pd.Series(labels).value_counts().sort_index()

    for c, n in counts.items():

        if c == -1:
            print(f"Noise: {n:,}")
        else:
            print(f"Cluster {c}: {n:,}")


# =====================================================
# VISUALIZATION (PCA → 2D)
# =====================================================

def visualize_clusters(X, labels):

    print("\nGenerating visualization...")

    pca_2d = PCA(n_components=2)
    X_2d = pca_2d.fit_transform(X)

    plt.figure(figsize=(8,6))

    plt.scatter(
        X_2d[:,0],
        X_2d[:,1],
        c=labels,
        cmap="tab10",
        s=3,
        alpha=0.6
    )

    plt.title("PCA + HDBSCAN Clusters")

    plt.savefig(
        CLUSTER_PLOTS_DIR / "pca_hdbscan.png",
        dpi=300
    )

    plt.close()

    print(" Visualization saved.")


# =====================================================
# PROFILE
# =====================================================

def profile_clusters(df, labels):

    df_clustered = df.copy()
    df_clustered["cluster"] = labels

    profile = (
        df_clustered[df_clustered["cluster"] != -1]
        .groupby("cluster")
        .mean()
        .round(2)
    )

    profile.to_csv(
        CLUSTER_TABLES_DIR / "pca_hdbscan_profiles.csv"
    )

    print("\nCluster Profiles:")
    print(profile)

    return df_clustered


# =====================================================
# MAIN
# =====================================================

def run_pipeline():

    print("\n==============================")
    print(" PCA + HDBSCAN PIPELINE")
    print("==============================")

    df = load_data()

    X_scaled = scale_data(df)

    X_pca = run_pca(X_scaled)

    tuning = auto_hdbscan(X_pca)

    best = pick_best(tuning)

    labels = run_final_hdbscan(X_pca, best)

    cluster_distribution(labels)

    visualize_clusters(X_pca, labels)

    df_clustered = profile_clusters(df, labels)

    df_clustered.to_csv(
        CLUSTER_TABLES_DIR / "population_pca_hdbscan.csv",
        index=False
    )

    print("\n PIPELINE COMPLETED")


if __name__ == "__main__":
    run_pipeline()
