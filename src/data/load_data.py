# Lifecycle stage 3 — Data Understanding
 
import pandas as pd

def load_data(path):
    df = pd.read_csv(path, encoding="latin1")

    # Rename columns
    df.rename(columns={
        "v1": "label",
        "v2": "email_text"
    }, inplace=True)

    # Keep only required columns
    df = df[["label", "email_text"]]

    return df
