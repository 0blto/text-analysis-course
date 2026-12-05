from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "balanced_RUHABE.csv"
SEED = 42
TEXT_COL = "Reply 2 original"
LABEL_COL = "target_group"
CONTEXT_COL = "Reply 1 original"


def load_corpus(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", index_col=0)


def normalize_target_groups(labels: pd.Series) -> pd.Series:
    return labels.replace({"migrant": "migrants"})


def labeled_documents(raw: pd.DataFrame) -> pd.DataFrame:
    documents = raw[[TEXT_COL, LABEL_COL]].dropna().copy()
    documents[TEXT_COL] = documents[TEXT_COL].str.strip()
    documents = documents.loc[documents[TEXT_COL].ne("")].copy()
    documents[LABEL_COL] = normalize_target_groups(documents[LABEL_COL])
    return documents


def split_documents(
    documents: pd.DataFrame, *, test_size: float = 0.2, random_state: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique = documents.drop_duplicates(subset=TEXT_COL)
    train, test = train_test_split(
        unique, test_size=test_size, stratify=unique[LABEL_COL], random_state=random_state
    )
    return train.copy(), test.copy()
