import pandas as pd
import os
from sklearn.model_selection import train_test_split


def load_data(data_url: str) -> pd.DataFrame:
    try:
        return pd.read_csv(data_url)
    except pd.errors.ParserError as e:
        print(f"Error: Failed to parse the CSV file from {data_url}.")
        raise
    except Exception as e:
        print("Error: An unexpected error occurred while loading the data.")
        raise


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    try:
        # drop unwanted columns
        df = df.drop(columns=['tweet_id'])

        # filter and copy to avoid SettingWithCopyWarning
        final_df = df[df['sentiment'].isin(['happiness', 'sadness'])].copy()

        # map sentiment to binary labels
        final_df['sentiment'] = (
            final_df['sentiment']
            .replace({'happiness': 1, 'sadness': 0})
            .astype(int)   # explicit, avoids future warning
        )
        return final_df

    except KeyError as e:
        print(f"Error: Missing column {e} in the dataframe.")
        raise
    except Exception as e:
        print("Error: An unexpected error occurred during preprocessing.")
        raise


def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    try:
        raw_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_path, exist_ok=True)

        train_data.to_csv(os.path.join(raw_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(raw_path, "test.csv"), index=False)
    except Exception as e:
        print("Error: An unexpected error occurred while saving the data.")
        raise


def main():
    try:
        df = load_data(
            data_url='https://raw.githubusercontent.com/entbappy/Branching-tutorial/refs/heads/master/tweet_emotions.csv'
        )
        final_df = preprocess_data(df)
        train_data, test_data = train_test_split(final_df, test_size=0.2, random_state=42)
        save_data(train_data, test_data, data_path='data')
    except Exception as e:
        print(f"Error: {e}")
        print("Failed to complete the data ingestion process.")


if __name__ == '__main__':
    main()
