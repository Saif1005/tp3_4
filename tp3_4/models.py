"""
models.py
=========
Implémentations concrètes des modèles d'apprentissage automatique
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from .abc_Class import Model


class LogisticModel(Model):
    """
    Modèle de régression logistique
    Bon pour la classification binaire et multi-classe
    """
    
    def __init__(self):
        # max_iter augmenté pour assurer la convergence
        self.model = LogisticRegression(max_iter=1000)
    
    def fit(self, X, y):
        """Entraîne le modèle"""
        self.model.fit(X, y)
    
    def predict(self, X):
        """Fait des prédictions"""
        return self.model.predict(X)


class NaiveBayesModel(Model):
    """
    Modèle Naive Bayes Multinomial
    Très efficace pour la classification de texte
    """
    
    def __init__(self):
        self.model = MultinomialNB()
    
    def fit(self, X, y):
        """Entraîne le modèle"""
        self.model.fit(X, y)
    
    def predict(self, X):
        """Fait des prédictions"""
        return self.model.predict(X)