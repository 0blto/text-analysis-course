from sklearn.metrics import precision_recall_fscore_support


def macro_scores(expected, predicted) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, average="macro", zero_division=0
    )
    return {"Macro Precision": precision, "Macro Recall": recall, "Macro F1": f1}
