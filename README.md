#  TP4 – NLP Pipeline avec Factory Method & Singleton

##  Présentation du TP
Ce TP implémente un pipeline NLP complet structuré à l’aide de deux Design Patterns essentiels :

- **Factory Method** → permet de créer dynamiquement les extracteurs de features (CountVectorizer, TF-IDF…)
- **Singleton** → garantit qu’un extracteur coûteux n’est créé qu’une seule fois

L’objectif est de construire un pipeline modulaire, réutilisable, extensible et capable d’exécuter automatiquement plusieurs expériences Machine Learning.

---

##  2. Pattern Singleton

Le Singleton garantit qu’on ne crée **qu’une seule instance** d’un extracteur.

```python
class FeatureManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.extractors = {}
        return cls._instance

    def get_extractor(self, extractor_type):
        if extractor_type in self.extractors:
            return self.extractors[extractor_type]

        extractor = FeatureFactory.create_feature_extractor(extractor_type)
        self.extractors[extractor_type] = extractor  
        
```




#  Avantages :

Évite de recalculer plusieurs fois TF-IDF / Count

Optimise CPU + mémoire

Cohérence totale du pipeline

# 3. Pipeline NLP

1 Le pipeline applique automatiquement :

2 Prétraitement du texte


```python
   def run_all_combinations(self):
        """
        Exécute toutes les combinaisons possibles de:
        - Vectorizers (Count, TF-IDF)
        - Models (Logistic, Naive Bayes)
        - Metrics (Accuracy, F1)
    
        """
        
        # Définir toutes les options
        vectorizers = [
            ("Count", CountVec()), 
            ("TF-IDF", TfidfVec())
        ]
        
        models = [
            ("Logistic", LogisticModel()), 
            ("Naive Bayes", NaiveBayesModel())
        ]
        
        metrics = [
            ("Accuracy", Accuracy()), 
            ("F1", F1())
        ]
        
        # Tester toutes les combinaisons
        for vec_name, vectorizer in vectorizers:
            for model_name, model in models:
                for metric_name, metric in metrics:
                    
                    # Nom descriptif de l'expérience
                    experiment_name = f"{vec_name} + {model_name} + {metric_name}"
                    
                    # Créer le pipeline
                    pipeline = TextPipeline(
                        vectorizer=vectorizer,
                        model=model,
                        metric=metric
                    )
                    
                    # Exécuter l'expérience
                    self.run_experiment(experiment_name, pipeline)
        
        # Afficher le résumé à la fin
        self.display_summary()
```

3 Vectorisation (Count, TF-IDF, etc.)

4 Entraînement du modèle

5 Évaluation (Accuracy, F1, etc.)
