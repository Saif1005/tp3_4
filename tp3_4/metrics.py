"""
metrics.py
==========
Implémentations concrètes des métriques d'évaluation
"""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from .abc_Class import Metric



class Accuracy(Metric):
    """
    Métrique d'exactitude (accuracy)
    Proportion de prédictions correctes
    """
    
    def calculate(self, y_true, y_pred):
        return accuracy_score(y_true, y_pred)
    
    def get_name(self):
        return "Accuracy"


class F1(Metric):
    """
    Métrique F1-Score
    Moyenne harmonique de la précision et du rappel
    """
    
    def calculate(self, y_true, y_pred):
        return f1_score(y_true, y_pred)
    
    def get_name(self):
        return "F1-Score"


class Precision(Metric):
    """
    Métrique de précision
    Proportion de prédictions positives qui sont correctes
    """
    
    def calculate(self, y_true, y_pred):
        return precision_score(y_true, y_pred)
    
    def get_name(self):
        return "Precision"


class Recall(Metric):
    """
    Métrique de rappel (sensibilité)
    Proportion de vrais positifs détectés
    """
    
    def calculate(self, y_true, y_pred):
        return recall_score(y_true, y_pred)
    
    def get_name(self):
        return "Recall"