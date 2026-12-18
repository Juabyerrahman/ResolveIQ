
import pandas as pd
import re



def handle_missing_values(df):

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

   
    return df



def remove_duplicates(df):

    duplicate_count = df.duplicated().sum()

    print("\nDuplicate records:", duplicate_count)

    df = df.drop_duplicates()

    return df



def normalize_text(text):

    if not isinstance(text, str):
        return text

    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    return text



def normalize_columns(df):

    text_columns = [
        "context",
        "question",
        "answer",
        "Annotated_Summary"
    ]

    for column in text_columns:
        df[column] = df[column].apply(normalize_text)

    return df



def validate_data(df):

    required_columns = [
        "id",
        "thread_id",
        "question",
        "answer",
        "Annotated_Summary"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    print("\nDataset validation successful!")

    return df



def preprocess_data(df):

    df = handle_missing_values(df)

    df = remove_duplicates(df)

    df = normalize_columns(df)

    df = validate_data(df)

    print("\nPreprocessing completed!")

    return df
