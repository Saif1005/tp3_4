
import pandas as pd




def load_sample_data():
    """
    Charge un jeu de données d'exemple pour la classification de sentiments
    
    Returns:
        DataFrame pandas avec colonnes 'review' et 'label'
        - review: Texte du commentaire client
        - label: 1 = positif, 0 = négatif
    """
    
    data = pd.DataFrame({
        "review": [
            "Excellent service, très rapide et professionnel",
            "Horrible expérience, je ne recommande pas du tout",
            "Satisfait du produit, livraison dans les temps",
            "Le support client est lent et inefficace",
            "Très bon rapport qualité prix",
            "Mauvaise qualité, produit défectueux"
        ],
        "label": [1, 0, 1, 0, 1, 0]
    })
    
    return data


def load_data_from_csv(filepath):
    """
    Charge des données depuis un fichier CSV
    
    Args:
        filepath: Chemin vers le fichier CSV
        
    Returns:
        DataFrame pandas
    """
    return pd.read_csv(filepath)


def display_data_info(data):
    """
    Affiche des informations sur le dataset
    
    Args:
        data: DataFrame pandas
    """
    print("="*60)
    print("INFORMATIONS SUR LE DATASET")
    print("="*60)
    print(f"Nombre total d'exemples: {len(data)}")
    print(f"\nDistribution des classes:")
    print(data['label'].value_counts())
    print(f"\nPremiers exemples:")
    print(data.head())
    print("="*60)