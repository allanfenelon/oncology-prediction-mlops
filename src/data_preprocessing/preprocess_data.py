import logging
import os
from pathlib import Path
import yaml

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger("src.data_preprocessing.preprocess_data")

def load_data(file_path: str) -> pd.DataFrame:
    path = Path(file_path)

    logger.info("loading raw data from %s...", path)

    try:
        if not path.exists():
            logger.error("File not found: %s", path)
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            logger.error("Path is not a file: %s", path)
            raise ValueError(f"Path is not a file: {path}")
        df = pd.read_csv(path)

        if df.empty:
            logger.error("Loaded dataframe is empty: %s", path)
            raise ValueError("Dataframe is empty")
        logger.info(
            "Data fetched successfully from %s | shape=%s",
            path,
            df.shape
        )
        return df
    except Exception as e:
        logger.exception("Failed to fetch data from %s", path)
        raise e
    
def load_params() -> dict[str, float | int]:
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f) 
    return params["preprocess_data"]

def split_data(df: pd.DataFrame, test_size: float, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the DataFrame into training and testing sets"""
    params = load_params()
    test_size = params["test_size"]
    random_state = params["random_seed"]
    logger.info("Splitting data into train and test sets with test_size=%s and random_state=%s...", test_size, random_state)
    train_data, test_data = train_test_split(df, test_size=test_size, random_state=random_state)
    logger.info("Data split successfully | train shape=%s | test shape=%s", train_data.shape, test_data.shape)
    return train_data, test_data

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data by dropping rows with missing values"""
    logger.info("Preprocessing data by dropping rows with missing values...")
    preprocessed_df = df.dropna()
    logger.info("Data preprocessed successfully | shape=%s", preprocessed_df.shape)
    return preprocessed_df

def save_artifacts(train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
    """Save the preprocessed training and testing data as joblib files"""
    data_dir = "data/preprocessed"
    os.makedirs(data_dir, exist_ok=True)
    logger.info(f"Saving processed data to {data_dir}")

    train_path = os.path.join(data_dir, "train_preprocessed.csv")
    test_path = os.path.join(data_dir, "test_preprocessed.csv")

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    logger.info(f"Processed data saved successfully to {data_dir}")

def main():
    raw_data_path = "data/raw/cancer_data.csv"
    df = load_data(raw_data_path)
    train_data, test_data = split_data(df, test_size=0.2, random_state=42)
    preprocessed_train_data = preprocess_data(train_data)
    preprocessed_test_data = preprocess_data(test_data)
    save_artifacts(preprocessed_train_data, preprocessed_test_data)

if __name__ == "__main__":
    main()