from vectorizers import BERTExtractor, CountVec 
from vectorizers import TfidfVec
from vectorizers import Word2VecExtractor
from vectorizers import BERTExtractor

class Singleton:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(Singleton, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, value=None):
        if not hasattr(self, 'initialized'):  
            self.value = value
            self.initialized = True



class FeatureManager(Singleton):

    EXTRACTORS = {
        "tfidf": TfidfVec,
        "count": CountVec,
        "word2vec": Word2VecExtractor,
        "bert": BERTExtractor
    }
    def __init__(self ,  corpus=None):
        super().__init__()
        if not hasattr(self, '_extractors'):
            self._extractors = {}
            self.initialized = True
            self.corpus = corpus
  
    
    def get_extractor(self, extractor_type):
        """Retourne un extracteur (avec cache Singleton)"""
        if extractor_type not in self._extractors:
            if extractor_type not in self.EXTRACTORS:
                raise ValueError(f"Extracteur inconnu: {extractor_type}")
            
            # Créer l'extracteur
            extractor = self.EXTRACTORS[extractor_type]()
            
            # Pré-entraîner si corpus fourni
            if self.corpus and hasattr(extractor, 'fit_transform'):
                extractor.fit_transform(self.corpus)
            
            self._extractors[extractor_type] = extractor
        
        
        return self._extractors[extractor_type]
    



    def fit_transform(self, extractor_type, texts):
        extractor = self.get_extractor(extractor_type)
        return extractor.fit_transform(texts)
    
    def transform(self, extractor_type, texts):
        extractor = self.get_extractor(extractor_type)
        return extractor.fit_transform(texts)
    def apply_extractor(self, extractor_type, texts):
        extractor = self.get_extractor(extractor_type)
        if self.corpus :
            return extractor.fit_transform(texts)
        else:
            return extractor.transform(texts)
    


  

def main():
    corpus_train = [
    "le chat mange du poisson",
    "le chien aime les os",
    "les oiseaux volent haut"
    ]

# 2. Initialiser le manager avec pré-entraînement
    fm = FeatureManager(corpus=corpus_train)

# 3. Utiliser différents extracteurs
    nouveaux_texts = ["le chat noir", "le chien blanc"]

# Méthode classique
    X_tfidf = fm.transform("tfidf", nouveaux_texts)
    X_count = fm.transform("count", nouveaux_texts)

# Nouveaux extracteurs
    X_w2v = fm.transform("word2vec", nouveaux_texts)
    X_bert = fm.transform("bert", nouveaux_texts)

# 4. Comparer les performances
    print(f"TF-IDF shape: {X_tfidf.shape}")
    print(f"Word2Vec shape: {X_w2v.shape}")
    print(f"BERT shape: {X_bert.shape}") 

if __name__ == "__main__":
    main()
