import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from config import RAW_REPORTS_DIR, POST_REPORTS_DIR

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


# =====================================
# MASTER FUNCTION
# =====================================

def run_data_understanding(df, target, stage="raw"):

    print(f"\n Dataset Shape ({stage}): {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ⭐⭐⭐⭐⭐ 使用 config 控制路径
    if stage == "raw":
        REPORT_DIR = RAW_REPORTS_DIR
    else:
        REPORT_DIR = POST_REPORTS_DIR

    generate_table_overview(df, REPORT_DIR)
    plot_class_distribution(df, target, REPORT_DIR)
    plot_feature_distributions(df, REPORT_DIR)
    plot_target_relationships(df, target, REPORT_DIR)
    binary_vs_target(df, target, REPORT_DIR)
    correlation_heatmap(df, REPORT_DIR)
    health_kde(df, target, REPORT_DIR)

    print(f"\n FULL {stage.upper()} DATA REPORT GENERATED")

    return df


# =====================================
# TABLE OVERVIEW
# =====================================

def generate_table_overview(df, report_dir):

    overview = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_%": (df.isna().sum()/len(df))*100,
        "unique": df.nunique()
    })

    overview.sort_values("missing_%", ascending=False)\
        .to_csv(report_dir / "table_overview.csv")

    print(" Table overview saved.")


# =====================================
# CLASS IMBALANCE
# =====================================

def plot_class_distribution(df, target, report_dir):

    plt.figure(figsize=(6,4))

    sns.countplot(x=target, data=df)

    plt.title("Diabetes Class Distribution")

    plt.savefig(report_dir / "class_distribution.png",
                dpi=300,
                bbox_inches="tight")

    plt.close()

    df[target].value_counts(normalize=True)\
        .to_csv(report_dir / "class_ratio.csv")

    print(" Class distribution saved.")


# =====================================
# FEATURE DISTRIBUTIONS
# =====================================

def plot_feature_distributions(df, report_dir):

    numeric_cols = ['BMI','MentHlth','PhysHlth']
    cat_cols = ['Age','Education','Income']

    fig, axes = plt.subplots(2, 3, figsize=(18,10))

    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col], bins=30, kde=True, ax=axes[0,i])
        axes[0,i].set_title(col)

    for i, col in enumerate(cat_cols):
        sns.countplot(data=df, x=col, ax=axes[1,i])
        axes[1,i].tick_params(axis='x', rotation=45)

    plt.suptitle("Feature Distributions")

    plt.savefig(report_dir / "feature_distributions.png",
                dpi=300,
                bbox_inches="tight")

    plt.close()

    print(" Feature distributions saved.")


# =====================================
# TARGET RELATIONSHIPS
# =====================================

def plot_target_relationships(df, target, report_dir):

    fig, axes = plt.subplots(1,2, figsize=(12,5))

    sns.boxplot(x=target, y='BMI', data=df, ax=axes[0])
    sns.boxplot(x=target, y='Age', data=df, ax=axes[1])

    plt.savefig(report_dir / "target_relationships.png",
                dpi=300,
                bbox_inches="tight")

    plt.close()

    print(" Target relationships saved.")


# =====================================
# BINARY FEATURE ANALYSIS
# =====================================

def binary_vs_target(df, target, report_dir):

    binary_features = ['HighBP','HighChol','HeartDiseaseorAttack']

    for col in binary_features:

        ctab = pd.crosstab(
            df[col],
            df[target],
            normalize='index'
        )

        ctab.to_csv(report_dir / f"{col}_vs_target.csv")

        ctab.plot(kind='bar', stacked=True, figsize=(6,4))
        plt.title(f"{col} vs Diabetes")

        plt.savefig(report_dir / f"{col}_vs_target.png",
                    dpi=300,
                    bbox_inches="tight")

        plt.close()

    print(" Binary feature analysis saved.")


# =====================================
# CORRELATION
# =====================================

def correlation_heatmap(df, report_dir):

    plt.figure(figsize=(12,8))

    sns.heatmap(df.corr(),
                cmap='coolwarm',
                center=0)

    plt.title("Correlation Matrix")

    plt.savefig(report_dir / "correlation_matrix.png",
                dpi=300,
                bbox_inches="tight")

    plt.close()

    print(" Correlation heatmap saved.")


# =====================================
# KDE HEALTH ANALYSIS
# =====================================

def health_kde(df, target, report_dir):

    diabetes_labels = {
        0: "No Diabetes",
        1: "Prediabetes",
        2: "Diabetes"
    }

    health_features = [
        'BMI','Age','MentHlth',
        'PhysHlth','GenHlth','Income'
    ]

    fig, axes = plt.subplots(2,3, figsize=(16,10))
    axes = axes.flatten()

    for i, col in enumerate(health_features):

        for d in [0,1,2]:

            data = df[df[target]==d][col]

            sns.kdeplot(
                data.clip(upper=data.quantile(0.99)),
                ax=axes[i],
                label=diabetes_labels[d],
                fill=True,
                alpha=0.3
            )

        axes[i].set_title(col)

    plt.suptitle("Health Feature Distribution by Diabetes")

    plt.savefig(report_dir / "health_kde.png",
                dpi=300,
                bbox_inches="tight")

    plt.close()

    print(" KDE health analysis saved.")
