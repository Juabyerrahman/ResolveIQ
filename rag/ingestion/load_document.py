
from pathlib import Path
import pandas as pd

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Locate the raw dataset
DATA_PATH = BASE_DIR / "data" / "raw" / "conversations.csv"


def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path, encoding="utf-8-sig")
    print("Shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)

    print("Dataset loaded successfully!")
    return df


if __name__ == "__main__":
    df = load_dataset(DATA_PATH)

    print(df.head())
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
