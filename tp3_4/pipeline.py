"""
pipeline.py
===========
Classes de pipeline pour orchestrer le processus de classification
"""

from .preprocessors import NoPreprocessor


class TextPipeline:
    """
    Pipeline de classification de texte modulaire et extensible.
    Utilise la COMPOSITION pour combiner les composants.
    """
    
    def __init__(self, vectorizer, model, metric, preprocessor=None):
        """
        Initialise le pipeline avec ses composants
        
        Args:
            vectorizer: Instance de Vectorizer
            model: Instance de Model
            metric: Instance de Metric
            preprocessor: Instance de Preprocessor (optionnel)
        """
        self.preprocessor = preprocessor if preprocessor else NoPreprocessor()
        self.vectorizer = vectorizer
        self.model = model
        self.metric = metric
    
    def run(self, data, text_column="review", label_column="label"):
        """
        Exécute le pipeline complet sur les données
        
        Args:
            data: DataFrame pandas
            text_column: Nom de la colonne contenant le texte
            label_column: Nom de la colonne contenant les labels
            
        Returns:
            Score de la métrique (float)
        """
        
        # Étape 1: Prétraitement
        texts = self.preprocessor.process(data[text_column])
        
        # Étape 2: Vectorisation
        X = self.vectorizer.fit_transform(texts)
        y = data[label_column]
        
        # Étape 3: Entraînement
        self.model.fit(X, y)
        
        # Étape 4: Prédiction
        y_pred = self.model.predict(X)
        
        # Étape 5: Évaluation
        score = self.metric.calculate(y, y_pred)
        
        # Affichage du résultat
        print(f"Score final ({self.metric.get_name()}) : {score:.3f}")
        
        return score


class MultiStepPipeline:
    """
    Pipeline avec plusieurs étapes de prétraitement en séquence.
    Permet d'appliquer plusieurs preprocessors successivement.
    """
    
    def __init__(self, preprocessors, vectorizer, model, metric):
        """
        Initialise le pipeline multi-étapes
        
        Args:
            preprocessors: Liste d'instances de Preprocessor
            vectorizer: Instance de Vectorizer
            model: Instance de Model
            metric: Instance de Metric
        """
        # S'assurer que preprocessors est une liste
        if not isinstance(preprocessors, list):
            preprocessors = [preprocessors]
        
        self.preprocessors = preprocessors
        self.vectorizer = vectorizer
        self.model = model
        self.metric = metric
    
    def run(self, data, text_column="review", label_column="label"):
        """
        Exécute le pipeline avec plusieurs étapes de prétraitement
        
        Args:
            data: DataFrame pandas
            text_column: Nom de la colonne contenant le texte
            label_column: Nom de la colonne contenant les labels
            
        Returns:
            Score de la métrique (float)
        """
        
        # Appliquer tous les prétraitements en séquence
        texts = data[text_column].tolist()
        for preprocessor in self.preprocessors:
            texts = preprocessor.process(texts)
        
        # Vectorisation
        X = self.vectorizer.fit_transform(texts)
        y = data[label_column]
        
        # Entraînement
        self.model.fit(X, y)
        
        # Prédiction
        y_pred = self.model.predict(X)
        
        # Évaluation
        score = self.metric.calculate(y, y_pred)
        
        print(f"Score final ({self.metric.get_name()}) : {score:.3f}")
        
        return score