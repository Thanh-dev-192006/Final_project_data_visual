"""Cleaning and splitting of the Telco churn data.

Each function does ONE small thing and returns a new DataFrame (the input is never changed).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as cfg


def load_raw():
    """Read the original CSV (as downloaded, untouched)."""
    return pd.read_csv(cfg.RAW_CSV)


def drop_id_column(df):
    """customerID only identifies a row, it carries no information about churn."""
    return df.drop(columns=[cfg.ID_COL])


def encode_target(df):
    """Turn the target from text (Yes / No) into numbers (1 / 0)."""
    df = df.copy()
    df[cfg.TARGET] = df[cfg.TARGET].map({"Yes": 1, "No": 0})
    return df


def fix_total_charges(df):
    """TotalCharges is read as text because 11 rows are blank.

    Those 11 customers have tenure == 0 (nothing billed yet).
    Strategy comes from config: "zero" = fill with 0, "drop" = remove the rows.
    """
    df = df.copy()

    # Blank text -> missing value -> number
    text = df["TotalCharges"].str.strip()
    text = text.replace("", np.nan)
    df["TotalCharges"] = pd.to_numeric(text)

    if cfg.TOTALCHARGES_BLANK_STRATEGY == "zero":
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    elif cfg.TOTALCHARGES_BLANK_STRATEGY == "drop":
        df = df.dropna(subset=["TotalCharges"])
    else:
        raise ValueError("TOTALCHARGES_BLANK_STRATEGY must be 'zero' or 'drop'")

    return df


def merge_no_service_levels(df):
    """Merge 'No internet service' and 'No phone service' into 'No'.

    InternetService and PhoneService already say the customer has no such service,
    so the extra level only repeats that information.
    """
    return df.replace(["No internet service", "No phone service"], "No")


def clean(df):
    """Run every cleaning step in order."""
    df = drop_id_column(df)
    df = encode_target(df)
    df = fix_total_charges(df)

    if cfg.COLLAPSE_NO_SERVICE:
        df = merge_no_service_levels(df)

    return df.reset_index(drop=True)


def split_train_test(df):
    """Stratified split: train and test keep the same churn rate."""
    train, test = train_test_split(
        df,
        test_size=cfg.TEST_SIZE,
        stratify=df[cfg.TARGET],
        random_state=cfg.SEED,
    )

    return train.reset_index(drop=True), test.reset_index(drop=True)
