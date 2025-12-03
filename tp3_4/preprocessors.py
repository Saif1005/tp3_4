"""
preprocessors.py
================
Implémentations concrètes des prétraitements de texte
"""

import re
from .abc_Class import Preprocessor


class TextCleaner(Preprocessor):
    """
    Nettoie le texte en le mettant en minuscules 
    et en supprimant la ponctuation
    """
    
    def process(self, texts):
        cleaned = []
        for text in texts:
            # Convertir en minuscules
            text = text.lower()
            # Supprimer la ponctuation
            text = re.sub(r'[^\w\s]', '', text)
            cleaned.append(text)
        return cleaned


class Normalizer(Preprocessor):
    """
    Normalise le texte en supprimant les espaces multiples
    et les espaces en début/fin
    """
    
    def process(self, texts):
        normalized = []
        for text in texts:
            # Supprimer espaces multiples et trim
            text = ' '.join(text.split())
            normalized.append(text)
        return normalized


class NoPreprocessor(Preprocessor):
    """
    Pas de prétraitement - retourne les textes tels quels
    """
    
    def process(self, texts):
        return texts