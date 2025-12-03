"""
factory.py
==========
Factory Pattern pour créer des pipelines à partir de configurations
"""

import json
from preprocessors import TextCleaner, Normalizer, NoPreprocessor
from vectorizers import CountVec, TfidfVec
from models import LogisticModel, NaiveBayesModel
from metrics import Accuracy, F1, Precision, Recall
from  pipeline import TextPipeline


class PipelineFactory:
    """
    Factory pour créer des pipelines à partir de configurations.
    Permet de créer des pipelines sans connaître les détails d'implémentation.
    """
    
    # Dictionnaires de mapping nom -> classe
    PREPROCESSORS = {
        "text_cleaner": TextCleaner,
        "normalizer": Normalizer,
        "none": NoPreprocessor
    }
    
    VECTORIZERS = {
        "count": CountVec,
        "tfidf": TfidfVec
    }
    
    MODELS = {
        "logistic": LogisticModel,
        "naive_bayes": NaiveBayesModel
    }
    
    METRICS = {
        "accuracy": Accuracy,
        "f1": F1,
        "precision": Precision,
        "recall": Recall
    }
    
    @staticmethod
    def create_from_config(config):
        """
        Crée un pipeline à partir d'un dictionnaire de configuration
        
        Args:
            config: Dictionnaire avec les clés:
                - "preprocessor": nom du preprocessor (optionnel)
                - "vectorizer": nom du vectorizer
                - "model": nom du modèle
                - "metric": nom de la métrique
        
        Returns:
            Instance de TextPipeline configurée
        
        Example:
            config = {
                "preprocessor": "text_cleaner",
                "vectorizer": "tfidf",
                "model": "logistic",
                "metric": "accuracy"
            }
            pipeline = PipelineFactory.create_from_config(config)
        """
        
        # Créer les instances à partir des noms
        preprocessor_name = config.get("preprocessor", "none")
        preprocessor = PipelineFactory.PREPROCESSORS[preprocessor_name]()
        
        vectorizer = PipelineFactory.VECTORIZERS[config["vectorizer"]]()
        model = PipelineFactory.MODELS[config["model"]]()
        metric = PipelineFactory.METRICS[config["metric"]]()
        
        # Retourner le pipeline configuré
        return TextPipeline(vectorizer, model, metric, preprocessor)
    
    @staticmethod
    def create_from_json(json_file):
        """
        Crée un pipeline à partir d'un fichier JSON
        
        Args:
            json_file: Chemin vers le fichier JSON de configuration
        
        Returns:
            Instance de TextPipeline configurée
        
        Example:
            Contenu du fichier config.json:
            {
                "preprocessor": "text_cleaner",
                "vectorizer": "tfidf",
                "model": "logistic",
                "metric": "f1"
            }
            
            pipeline = PipelineFactory.create_from_json("config.json")
        """
        with open(json_file, 'r') as f:
            config = json.load(f)
        
        return PipelineFactory.create_from_config(config)
    
    @staticmethod
    def get_available_components():
        """
        Retourne la liste de tous les composants disponibles
        
        Returns:
            Dictionnaire avec les composants disponibles
        """
        return {
            "preprocessors": list(PipelineFactory.PREPROCESSORS.keys()),
            "vectorizers": list(PipelineFactory.VECTORIZERS.keys()),
            "models": list(PipelineFactory.MODELS.keys()),
            "metrics": list(PipelineFactory.METRICS.keys())
        }