"""Similarity Weighted F1 (SW-F1): scores in which near-duplicate test items share one vote."""

from ._metrics import sw_accuracy_score, sw_f1_score, sw_precision_score, sw_recall_score
from ._weights import effective_test_size, similarity_weights

__version__ = "0.1.0"

__all__ = [
    "sw_f1_score",
    "sw_precision_score",
    "sw_recall_score",
    "sw_accuracy_score",
    "similarity_weights",
    "effective_test_size",
]
