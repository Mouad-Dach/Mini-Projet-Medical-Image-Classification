"""
Évaluation du modèle et calcul des métriques
=============================================

Ce module implémente l'évaluation complète du modèle sur le jeu de test:
- Accuracy, Precision, Recall, F1-score
- Matrice de confusion
- Génération des rapports et figures

Auteur: Projet de Classification d'Images Médicales
Date: Janvier 2026
"""

import os
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from tqdm import tqdm


def predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Effectue les prédictions sur un DataLoader.
    
    Args:
        model: Le modèle entraîné
        data_loader: DataLoader contenant les données
        device: Dispositif (cuda/cpu)
        
    Returns:
        Tuple (labels réels, labels prédits, probabilités)
    """
    model.eval()
    model = model.to(device)
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Prédiction", leave=False):
            images = images.to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = ['NORMAL', 'PNEUMONIA']
) -> Dict[str, float]:
    """
    Calcule les métriques de classification.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
        class_names: Noms des classes
        
    Returns:
        Dictionnaire contenant toutes les métriques
    """
    # Métriques globales
    accuracy = accuracy_score(y_true, y_pred) * 100
    
    # Métriques par classe (moyenne pondérée)
    precision = precision_score(y_true, y_pred, average='weighted') * 100
    recall = recall_score(y_true, y_pred, average='weighted') * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100
    
    # Métriques par classe (binaire pour chaque classe)
    precision_normal = precision_score(y_true, y_pred, pos_label=0) * 100
    recall_normal = recall_score(y_true, y_pred, pos_label=0) * 100
    f1_normal = f1_score(y_true, y_pred, pos_label=0) * 100
    
    precision_pneumonia = precision_score(y_true, y_pred, pos_label=1) * 100
    recall_pneumonia = recall_score(y_true, y_pred, pos_label=1) * 100
    f1_pneumonia = f1_score(y_true, y_pred, pos_label=1) * 100
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_normal': precision_normal,
        'recall_normal': recall_normal,
        'f1_normal': f1_normal,
        'precision_pneumonia': precision_pneumonia,
        'recall_pneumonia': recall_pneumonia,
        'f1_pneumonia': f1_pneumonia,
        'confusion_matrix': cm,
        'true_negative': cm[0, 0],
        'false_positive': cm[0, 1],
        'false_negative': cm[1, 0],
        'true_positive': cm[1, 1]
    }


def print_evaluation_report(
    metrics: Dict[str, float],
    model_name: str,
    class_names: List[str] = ['NORMAL', 'PNEUMONIA']
):
    """
    Affiche un rapport d'évaluation formaté.
    
    Args:
        metrics: Dictionnaire des métriques
        model_name: Nom du modèle
        class_names: Noms des classes
    """
    print("\n" + "=" * 70)
    print(f"RAPPORT D'ÉVALUATION: {model_name.upper()}")
    print("=" * 70)
    
    print("\n--- MÉTRIQUES GLOBALES ---")
    print(f"{'Accuracy':<20}: {metrics['accuracy']:.2f}%")
    print(f"{'Precision (moyenne)':<20}: {metrics['precision']:.2f}%")
    print(f"{'Recall (moyenne)':<20}: {metrics['recall']:.2f}%")
    print(f"{'F1-Score (moyenne)':<20}: {metrics['f1_score']:.2f}%")
    
    print("\n--- MÉTRIQUES PAR CLASSE ---")
    print(f"\n{class_names[0]} (Classe négative):")
    print(f"  Precision: {metrics['precision_normal']:.2f}%")
    print(f"  Recall: {metrics['recall_normal']:.2f}%")
    print(f"  F1-Score: {metrics['f1_normal']:.2f}%")
    
    print(f"\n{class_names[1]} (Classe positive):")
    print(f"  Precision: {metrics['precision_pneumonia']:.2f}%")
    print(f"  Recall: {metrics['recall_pneumonia']:.2f}%")
    print(f"  F1-Score: {metrics['f1_pneumonia']:.2f}%")
    
    print("\n--- MATRICE DE CONFUSION ---")
    cm = metrics['confusion_matrix']
    print(f"\n{'':>15} {'Prédit NORMAL':>15} {'Prédit PNEUMONIA':>18}")
    print(f"{'Réel NORMAL':<15} {cm[0, 0]:>15} {cm[0, 1]:>18}")
    print(f"{'Réel PNEUMONIA':<15} {cm[1, 0]:>15} {cm[1, 1]:>18}")
    
    print("\n--- INTERPRÉTATION ---")
    print(f"Vrais Négatifs (TN): {metrics['true_negative']} - NORMAL correctement classés")
    print(f"Faux Positifs (FP): {metrics['false_positive']} - NORMAL classés comme PNEUMONIA")
    print(f"Faux Négatifs (FN): {metrics['false_negative']} - PNEUMONIA classés comme NORMAL")
    print(f"Vrais Positifs (TP): {metrics['true_positive']} - PNEUMONIA correctement classés")
    
    # Analyse médicale
    print("\n--- ANALYSE MÉDICALE ---")
    sensitivity = metrics['recall_pneumonia']  # Vrai positif rate
    specificity = metrics['recall_normal']     # Vrai négatif rate
    
    print(f"Sensibilité (Recall PNEUMONIA): {sensitivity:.2f}%")
    print(f"  → Capacité à détecter les cas de pneumonie")
    
    print(f"Spécificité (Recall NORMAL): {specificity:.2f}%")
    print(f"  → Capacité à identifier les cas normaux")
    
    if metrics['false_negative'] > 0:
        print(f"\n⚠ ATTENTION: {metrics['false_negative']} cas de pneumonie non détectés (faux négatifs)")
        print("   En contexte médical, les faux négatifs sont critiques!")
    
    print("\n" + "=" * 70)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: str,
    model_name: str = 'model',
    class_names: List[str] = ['NORMAL', 'PNEUMONIA']
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Évalue complètement un modèle sur le jeu de test.
    
    Args:
        model: Le modèle entraîné
        test_loader: DataLoader de test
        device: Dispositif
        model_name: Nom du modèle
        class_names: Noms des classes
        
    Returns:
        Tuple (métriques, labels réels, labels prédits)
    """
    print(f"\n>>> Évaluation de {model_name} sur le jeu de test...")
    
    # Obtenir les prédictions
    y_true, y_pred, probabilities = predict(model, test_loader, device)
    
    # Calculer les métriques
    metrics = compute_metrics(y_true, y_pred, class_names)
    
    # Afficher le rapport
    print_evaluation_report(metrics, model_name, class_names)
    
    return metrics, y_true, y_pred


def compare_models(
    results: Dict[str, Dict[str, float]],
    metric_names: List[str] = ['accuracy', 'precision', 'recall', 'f1_score']
) -> None:
    """
    Compare les performances de plusieurs modèles.
    
    Args:
        results: Dictionnaire {nom_modèle: métriques}
        metric_names: Métriques à comparer
    """
    print("\n" + "=" * 70)
    print("COMPARAISON DES MODÈLES")
    print("=" * 70)
    
    # En-tête du tableau
    header = f"{'Modèle':<20}"
    for metric in metric_names:
        header += f"{metric.capitalize():<15}"
    print(header)
    print("-" * 70)
    
    # Lignes du tableau
    for model_name, metrics in results.items():
        row = f"{model_name:<20}"
        for metric in metric_names:
            value = metrics.get(metric, 0)
            row += f"{value:.2f}%{'':<10}"
        print(row)
    
    print("=" * 70)
    
    # Déterminer le meilleur modèle
    best_model = None
    best_f1 = 0
    
    for model_name, metrics in results.items():
        if metrics['f1_score'] > best_f1:
            best_f1 = metrics['f1_score']
            best_model = model_name
    
    print(f"\n★ Meilleur modèle: {best_model} (F1-Score: {best_f1:.2f}%)")


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = ['NORMAL', 'PNEUMONIA']
) -> str:
    """
    Génère un rapport de classification sklearn.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
        class_names: Noms des classes
        
    Returns:
        Rapport de classification formaté
    """
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )


if __name__ == "__main__":
    # Test avec des données simulées
    print("Test du module d'évaluation avec données simulées...")
    
    # Simuler des prédictions
    np.random.seed(42)
    n_samples = 50
    
    # Données simulées (80% exactitude environ)
    y_true = np.array([0] * 25 + [1] * 25)
    y_pred = y_true.copy()
    
    # Introduire quelques erreurs
    errors = np.random.choice(n_samples, size=10, replace=False)
    y_pred[errors] = 1 - y_pred[errors]
    
    # Calculer et afficher les métriques
    metrics = compute_metrics(y_true, y_pred)
    print_evaluation_report(metrics, "Modèle Test")
    
    # Générer le rapport sklearn
    print("\n--- RAPPORT SKLEARN ---")
    print(generate_classification_report(y_true, y_pred))
