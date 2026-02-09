from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "supervised" / "diabetes_supervised.parquet"


def load_supervised_dataset(target):

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}\n\n"
            f"Check that your project structure is:\n"
            f"project_root/data/processed/supervised/"
        )

    df = pd.read_parquet(DATA_PATH)

    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in dataset.")

    X = df.drop(columns=[target])
    y = df[target]

    print("\nDataset Loaded Successfully")
    print("Shape:", df.shape)

    return X, y

