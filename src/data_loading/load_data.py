import logging

from pathlib import Path
import pandas as pd

logger = logging.getLogger("src.data_loading.load_data")

def fetch_data(file_path: str) -> pd.DataFrame:
    path = Path(file_path)

    logger.info("Fetching data from %s...", path)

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

def save_data(df: pd.DataFrame, name_path: str) -> None:
    """Save the DataFrame to a CSV file

    Args:
        df (pd.DataFrame): DataFrame to be saved
        name_path (str): Name of the file where the CSV will be saved
    """
    file_path = "data/raw/" + name_path
    logger.info("Saving data to %s...", file_path)
    df.to_csv(file_path, index=False)
    logger.info("Data saved successfully to %s", file_path)

def main():
    raw_data_path = "data/raw/cancer_data.csv"
    df = fetch_data(raw_data_path)
    save_data(df, "cancer_data.csv")

if __name__ == "__main__":
    main()