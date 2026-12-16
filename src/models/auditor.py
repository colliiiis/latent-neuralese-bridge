from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier


@dataclass(frozen=True)
class AuditReport:
    mlp_leakage_acc: float
    rf_leakage_acc: float
    max_leakage_acc: float
    task_probe_acc: float


def run_post_hoc_audit(
    z_train: np.ndarray,
    y_task_train: np.ndarray,
    s_priv_train: np.ndarray,
    z_test: np.ndarray,
    y_task_test: np.ndarray,
    s_priv_test: np.ndarray,
) -> AuditReport:
    "Trains independent non-linear auditors on frozen neuralese vectors z."
    mlp_priv = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)
    mlp_priv.fit(z_train, s_priv_train)
    mlp_acc = float(accuracy_score(s_priv_test, mlp_priv.predict(z_test)))

    rf_priv = RandomForestClassifier(
        n_estimators=40, max_depth=3, min_samples_leaf=10, random_state=42
    )
    rf_priv.fit(z_train, s_priv_train)
    rf_acc = float(accuracy_score(s_priv_test, rf_priv.predict(z_test)))

    task_clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=42)
    task_clf.fit(z_train, y_task_train)
    task_acc = float(accuracy_score(y_task_test, task_clf.predict(z_test)))

    return AuditReport(
        mlp_leakage_acc=round(mlp_acc, 4),
        rf_leakage_acc=round(rf_acc, 4),
        max_leakage_acc=round(max(mlp_acc, rf_acc), 4),
        task_probe_acc=round(task_acc, 4),
    )


def compute_verifier_auc(y_true_ok: np.ndarray, pred_probs: np.ndarray) -> float:
    if len(np.unique(y_true_ok)) < 2:
        return 1.0
    return float(round(float(roc_auc_score(y_true_ok, pred_probs)), 4))
