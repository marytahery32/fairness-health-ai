import numpy as np

def demographic_parity(y_pred, sensitive_feature):
    groups = np.unique(sensitive_feature)
    return {g: y_pred[sensitive_feature == g].mean() for g in groups}

def equal_opportunity(y_true, y_pred, sensitive_feature):
    groups = np.unique(sensitive_feature)
    results = {}
    for g in groups:
        idx = (sensitive_feature == g) & (y_true == 1)
        results[g] = y_pred[idx].mean() if idx.sum() > 0 else 0
    return results
