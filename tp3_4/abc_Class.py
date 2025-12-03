"""
abstracts.py
============
Définit les interfaces (classes abstraites) pour tous les composants du pipeline
"""

from abc import ABC, abstractmethod


class Preprocessor(ABC):
    """Interface pour le prétraitement de texte"""
    
    @abstractmethod
    def process(self, texts):
        """
        Prétraite une liste de textes
        
        Args:
            texts: Liste de chaînes de caractères
            
        Returns:
            Liste de textes prétraités
        """
        pass


class Vectorizer(ABC):
    """Interface pour la vectorisation de texte"""
    
    @abstractmethod
    def fit_transform(self, texts):
        """
        Apprend le vocabulaire et transforme les textes en vecteurs
        
        Args:
            texts: Liste de chaînes de caractères
            
        Returns:
            Matrice sparse de features
        """
        pass
    
    @abstractmethod
    def transform(self, texts):
        """
        Transforme les textes en vecteurs (sans apprentissage)
        
        Args:
            texts: Liste de chaînes de caractères
            
        Returns:
            Matrice sparse de features
        """
        pass


class Model(ABC):
    """Interface pour les modèles d'apprentissage"""
    
    @abstractmethod
    def fit(self, X, y):
        """
        Entraîne le modèle
        
        Args:
            X: Features (matrice)
            y: Labels (vecteur)
        """
        pass
    
    @abstractmethod
    def predict(self, X):
        """
        Fait des prédictions
        
        Args:
            X: Features (matrice)
            
        Returns:
            Vecteur de prédictions
        """
        pass


class Metric(ABC):
    """Interface pour les métriques d'évaluation"""
    
    @abstractmethod
    def calculate(self, y_true, y_pred):
        """
        Calcule la métrique
        
        Args:
            y_true: Vraies valeurs
            y_pred: Valeurs prédites
            
        Returns:
            Score (float)
        """
        pass
    
    @abstractmethod
    def get_name(self):
        """
        Retourne le nom de la métrique
        
        Returns:
            Nom de la métrique (string)
        """
        pass