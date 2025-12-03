"""
vectorizers.py
==============
Implémentations concrètes des vectoriseurs de texte
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from .abc_Class import Vectorizer  # <-- doit définir les méthodes abstraites fit_transform et transform
import numpy as np
from transformers import BertTokenizer, BertModel
import torch
import warnings
from gensim.models import Word2Vec


class CountVec(Vectorizer):
    """Vectoriseur basé sur le comptage de mots (Bag of Words)"""

    def __init__(self):
        self.vectorizer = CountVectorizer()

    def fit_transform(self, texts):
        print(" Entraînement CountVectorizer")
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        print(" Transformation CountVectorizer")
        return self.vectorizer.transform(texts)



class TfidfVec(Vectorizer):
    """Vectoriseur TF-IDF (Term Frequency - Inverse Document Frequency)"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def fit_transform(self, texts):
        print(" Entraînement TF-IDF")
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        print("Transformation TF-IDF")
        return self.vectorizer.transform(texts)


class Word2VecExtractor(Vectorizer):
    """
    Utilise des embeddings Word2Vec pré-entraînés
    Si le modèle n’existe pas, génère des vecteurs aléatoires
    """

    def __init__(self, model_path="word2vec.model"):
        
        self.model = None
        try:
            self.model = Word2Vec.load(model_path)
            print(" Modèle Word2Vec chargé avec succès.")
        except Exception:
            warnings.warn("Modèle Word2Vec non trouvé, utilisation de vecteurs aléatoires.")
            self.model = None

    def fit_transform(self, texts):
        # Même comportement que transform, mais s’exécute à la première utilisation
        return self.transform(texts)

    def transform(self, texts):
        if self.model:
            vectors = []
            for text in texts:
                words = text.split()
                word_vecs = [self.model.wv[w] for w in words if w in self.model.wv]
                if word_vecs:
                    vectors.append(np.mean(word_vecs, axis=0))
                else:
                    vectors.append(np.zeros(self.model.vector_size))
            return np.array(vectors)
        else:
           
            print(" Génération de vecteurs Word2Vec aléatoires")
            return np.random.rand(len(texts), 100)



class BERTExtractor(Vectorizer):
    """Extraction d'embeddings BERT (CLS token)"""

    def __init__(self, model_name="bert-base-uncased"):
        print("Chargement du modèle BERT...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.eval()

    def fit_transform(self, texts):
        return self.transform(texts)

    def transform(self, texts):
        print(" Encodage BERT...")
        with torch.no_grad():
            inputs = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].detach().numpy()  # CLS token



if __name__ == "__main__":
    corpus = ["le chat mange du poisson", 
              "le chien aboie fort"]

    tfidf = TfidfVec()
    X = tfidf.fit_transform(corpus)
    print("TF-IDF shape:", X.shape)

    w2v = Word2VecExtractor()
    Y = w2v.fit_transform(corpus)
    print("Word2Vec shape:", Y.shape)
