import re
import pandas as pd

def clean_text(text: str) -> str:
    """
    cleaning raw text by removing extra spaces, multiple commas,
    special characters, and normalizing casing.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()  # normalize 
    text = re.sub(r"\s+", " ", text)  # remove extra spaces
    text = re.sub(r",+", ",", text)  # collapse multiple commas
    text = re.sub(r"[^a-z0-9,.\s]", "", text)  # keep alphanumeric + basic punctuation
    
    return text.strip()

def load_and_clean_data(parquet_path: str, column: str = "answer"):
    """
    Loads parquet dataset, cleans text, and returns list of tokenized sentences.
    """
    df = pd.read_parquet(parquet_path)
    df[column] = df[column].astype(str).apply(clean_text)
    sentences = [row.split() for row in df[column].tolist()]
    return sentences
