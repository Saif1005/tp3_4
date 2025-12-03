"""
experiment_runner.py
====================
Classe pour exécuter plusieurs expériences et comparer les résultats
"""

from .vectorizers import CountVec, TfidfVec

from .models import LogisticModel, NaiveBayesModel
from .metrics import Accuracy, F1
from .pipeline import TextPipeline


class ExperimentRunner:
    """
    Exécute plusieurs expériences de machine learning et compare les résultats.
    Utile pour trouver la meilleure combinaison de composants.
    """
    
    def __init__(self, data):
        """
        Initialise le runner avec les données
        
        Args:
            data: DataFrame pandas contenant les données
        """
        self.data = data
        self.results = []
    
    def run_experiment(self, name, pipeline):
        """
        Exécute une seule expérience avec un pipeline donné
        
        Args:
            name: Nom descriptif de l'expérience
            pipeline: Instance de TextPipeline configurée
        
        Returns:
            Score obtenu (float)
        """
        print(f"\n{'='*60}")
        print(f"Expérience: {name}")
        print('='*60)
        
        score = pipeline.run(self.data)
        
        # Sauvegarder le résultat
        self.results.append({
            "name": name,
            "score": score
        })
        
        return score
    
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
    
    def display_summary(self):
        """
        Affiche un résumé de tous les résultats d'expériences,
        triés par score décroissant
        """
        print(f"\n{'='*60}")
        print("RÉSUMÉ DES EXPÉRIENCES")
        print('='*60)
        
        if not self.results:
            print("Aucune expérience n'a été exécutée.")
            return
        
        # Trier par score décroissant
        sorted_results = sorted(
            self.results, 
            key=lambda x: x["score"], 
            reverse=True
        )
        
        # Afficher tous les résultats
        for i, result in enumerate(sorted_results, 1):
            print(f"{i}. {result['name']}: {result['score']:.3f}")
        
        # Mettre en évidence la meilleure configuration
        best = sorted_results[0]
        print(f"\n{'='*60}")
        print(" MEILLEURE CONFIGURATION")
        print('='*60)
        print(f"Configuration: {best['name']}")
        print(f"Score: {best['score']:.3f}")
    
    def get_best_result(self):
        """
        Retourne le meilleur résultat
        
        Returns:
            Dictionnaire avec 'name' et 'score' du meilleur résultat
        """
        if not self.results:
            return None
        
        return max(self.results, key=lambda x: x["score"])
    
    def clear_results(self):
        """Efface tous les résultats stockés"""
        self.results = []


if __name__ == "__main__":
    import pandas as pd

    # Exemple de dataset minimal
    data = pd.DataFrame({
        "review": [
            "le chat mange une souris",
            "le chien aboie",
            "un chat noir dort",
            "le chien court dans le parc"
        ],
        "label": [1, 0, 1, 0]
    })

    runner = ExperimentRunner(data)
    runner.run_all_combinations()
