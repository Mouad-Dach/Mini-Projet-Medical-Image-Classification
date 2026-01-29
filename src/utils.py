"""
Fonctions utilitaires
=====================

Ce module contient les fonctions utilitaires pour:
- Visualisation des courbes d'entraînement
- Génération de la matrice de confusion
- Sauvegarde et chargement des modèles
- Configuration des seeds pour la reproductibilité

Auteur: Projet de Classification d'Images Médicales
Date: Janvier 2026
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure


def set_seed(seed: int = 42):
    """
    Configure les seeds pour la reproductibilité.
    
    Args:
        seed: Valeur de la seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Seeds configurées avec la valeur: {seed}")


def get_device() -> torch.device:
    """
    Retourne le meilleur dispositif disponible.
    
    Returns:
        Device (cuda ou cpu)
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        # print(f"Utilisation de GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        # print("Utilisation de CPU")
    
    return device


def plot_training_history(
    history: Dict[str, List[float]],
    model_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> Figure:
    """
    Trace les courbes d'entraînement (loss et accuracy).
    
    Args:
        history: Dictionnaire avec les historiques
        model_name: Nom du modèle
        save_path: Chemin pour sauvegarder la figure
        figsize: Taille de la figure
        
    Returns:
        Figure matplotlib
    """
    # Configuration du style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Courbe de loss
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', 
             linewidth=2, markersize=6, alpha=0.8)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', 
             linewidth=2, markersize=6, alpha=0.8)
    ax1.set_xlabel('Époque', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title(f'{model_name} - Courbe de Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Marquer le minimum de validation loss
    min_val_loss_idx = np.argmin(history['val_loss'])
    ax1.axvline(x=min_val_loss_idx + 1, color='green', linestyle='--', 
                alpha=0.7, label=f'Meilleure époque: {min_val_loss_idx + 1}')
    ax1.scatter([min_val_loss_idx + 1], [history['val_loss'][min_val_loss_idx]], 
                color='green', s=100, zorder=5, marker='*')
    
    # Courbe d'accuracy
    ax2 = axes[1]
    ax2.plot(epochs, history['train_accuracy'], 'b-o', label='Train Accuracy', 
             linewidth=2, markersize=6, alpha=0.8)
    ax2.plot(epochs, history['val_accuracy'], 'r-s', label='Validation Accuracy', 
             linewidth=2, markersize=6, alpha=0.8)
    ax2.set_xlabel('Époque', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'{model_name} - Courbe d\'Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10, loc='lower right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        # Afficher seulement le nom du fichier, pas le chemin complet
        filename = Path(save_path).name
        print(f"Figure sauvegardée: {filename}")

    return fig


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    model_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 7)
) -> Figure:
    """
    Trace la matrice de confusion avec annotations.
    
    Args:
        confusion_matrix: Matrice de confusion numpy
        class_names: Noms des classes
        model_name: Nom du modèle
        save_path: Chemin pour sauvegarder
        figsize: Taille de la figure
        
    Returns:
        Figure matplotlib
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculer les pourcentages
    cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis] * 100
    
    # Créer le heatmap
    sns.heatmap(
        confusion_matrix,
        annot=False,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={'label': 'Nombre de prédictions'}
    )
    
    # Ajouter les annotations personnalisées
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            value = confusion_matrix[i, j]
            percentage = cm_normalized[i, j]
            text = f'{value}\n({percentage:.1f}%)'
            
            # Couleur du texte en fonction de la valeur
            text_color = 'white' if percentage > 50 else 'black'
            
            ax.text(j + 0.5, i + 0.5, text,
                   ha='center', va='center',
                   fontsize=14, fontweight='bold',
                   color=text_color)
    
    ax.set_xlabel('Classe Prédite', fontsize=12, fontweight='bold')
    ax.set_ylabel('Classe Réelle', fontsize=12, fontweight='bold')
    ax.set_title(f'Matrice de Confusion - {model_name}', fontsize=14, fontweight='bold')
    
    # Améliorer les labels
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=11)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=11, rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        # Afficher seulement le nom du fichier, pas le chemin complet
        filename = Path(save_path).name
        print(f"Figure sauvegardée: {filename}")

    return fig


def plot_comparison_bar(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1_score'],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> Figure:
    """
    Trace un graphique de comparaison des modèles.
    
    Args:
        results: Dictionnaire {nom_modèle: {métrique: valeur}}
        metrics: Liste des métriques à comparer
        save_path: Chemin pour sauvegarder
        figsize: Taille de la figure
        
    Returns:
        Figure matplotlib
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, ax = plt.subplots(figsize=figsize)
    
    model_names = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.35
    
    # Couleurs pour les modèles
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    for i, model_name in enumerate(model_names):
        values = [results[model_name].get(m, 0) for m in metrics]
        offset = width * (i - len(model_names) / 2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=model_name, 
                     color=colors[i % len(colors)], alpha=0.8, edgecolor='black')
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Métrique', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Comparaison des Performances par Modèle', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics], fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim([0, 110])
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        # Afficher seulement le nom du fichier, pas le chemin complet
        filename = Path(save_path).name
        print(f"Figure sauvegardée: {filename}")

    return fig


def plot_sample_predictions(
    images: torch.Tensor,
    true_labels: List[int],
    pred_labels: List[int],
    class_names: List[str],
    save_path: Optional[str] = None,
    num_samples: int = 8
) -> Figure:
    """
    Affiche des exemples de prédictions.
    
    Args:
        images: Tenseur d'images
        true_labels: Labels réels
        pred_labels: Labels prédits
        class_names: Noms des classes
        save_path: Chemin pour sauvegarder
        num_samples: Nombre d'échantillons à afficher
        
    Returns:
        Figure matplotlib
    """
    # Dénormalisation ImageNet
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    fig, axes = plt.subplots(2, num_samples // 2, figsize=(15, 7))
    axes = axes.flatten()
    
    for i in range(min(num_samples, len(images))):
        # Dénormaliser l'image
        img = images[i].cpu() * std + mean
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Afficher
        axes[i].imshow(img, cmap='gray')
        
        true_class = class_names[true_labels[i]]
        pred_class = class_names[pred_labels[i]]
        
        color = 'green' if true_labels[i] == pred_labels[i] else 'red'
        axes[i].set_title(f'Réel: {true_class}\nPrédit: {pred_class}',
                         fontsize=10, color=color, fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle('Exemples de Prédictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        # Afficher seulement le nom du fichier, pas le chemin complet
        filename = Path(save_path).name
        print(f"Figure sauvegardée: {filename}")

    return fig


def save_metrics_to_file(
    metrics: Dict[str, float],
    model_name: str,
    filepath: str
):
    """
    Sauvegarde les métriques dans un fichier texte.
    
    Args:
        metrics: Dictionnaire des métriques
        model_name: Nom du modèle
        filepath: Chemin du fichier
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"Résultats d'évaluation - {model_name}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Métriques globales:\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.2f}%\n")
        f.write(f"  Precision: {metrics['precision']:.2f}%\n")
        f.write(f"  Recall: {metrics['recall']:.2f}%\n")
        f.write(f"  F1-Score: {metrics['f1_score']:.2f}%\n\n")
        
        f.write("Métriques NORMAL:\n")
        f.write(f"  Precision: {metrics['precision_normal']:.2f}%\n")
        f.write(f"  Recall: {metrics['recall_normal']:.2f}%\n")
        f.write(f"  F1-Score: {metrics['f1_normal']:.2f}%\n\n")
        
        f.write("Métriques PNEUMONIA:\n")
        f.write(f"  Precision: {metrics['precision_pneumonia']:.2f}%\n")
        f.write(f"  Recall: {metrics['recall_pneumonia']:.2f}%\n")
        f.write(f"  F1-Score: {metrics['f1_pneumonia']:.2f}%\n\n")
        
        f.write("Matrice de confusion:\n")
        cm = metrics['confusion_matrix']
        f.write(f"  TN={cm[0,0]}, FP={cm[0,1]}\n")
        f.write(f"  FN={cm[1,0]}, TP={cm[1,1]}\n")

    # Afficher seulement le nom du fichier, pas le chemin complet
    filename = Path(filepath).name
    print(f"Métriques sauvegardées: {filename}")


def create_latex_table(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1_score']
) -> str:
    """
    Génère un tableau LaTeX des résultats.
    
    Args:
        results: Dictionnaire {nom_modèle: métriques}
        metrics: Liste des métriques à inclure
        
    Returns:
        Code LaTeX du tableau
    """
    # En-tête du tableau
    header = "Modèle & " + " & ".join([m.replace('_', ' ').title() for m in metrics])
    
    latex = "\\begin{table}[h]\n"
    latex += "\\centering\n"
    latex += "\\caption{Comparaison des performances des modèles}\n"
    latex += "\\label{tab:results}\n"
    latex += "\\begin{tabular}{l" + "c" * len(metrics) + "}\n"
    latex += "\\hline\n"
    latex += header + " \\\\\n"
    latex += "\\hline\n"
    
    for model_name, model_metrics in results.items():
        row = model_name
        for metric in metrics:
            value = model_metrics.get(metric, 0)
            row += f" & {value:.2f}\\%"
        latex += row + " \\\\\n"
    
    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    latex += "\\end{table}\n"
    
    return latex


if __name__ == "__main__":
    # Test des fonctions
    print("Test des fonctions utilitaires...")
    
    # Test set_seed
    set_seed(42)
    
    # Test get_device
    device = get_device()
    
    # Test avec données simulées
    history = {
        'train_loss': [1.0, 0.8, 0.6, 0.5, 0.45, 0.42],
        'val_loss': [1.1, 0.85, 0.65, 0.55, 0.52, 0.53],
        'train_accuracy': [60, 70, 80, 85, 88, 90],
        'val_accuracy': [55, 65, 75, 82, 84, 83]
    }
    
    # Test plot_training_history
    fig = plot_training_history(history, "Test Model", "./test_figures/training_curves.png")
    plt.close(fig)
    
    # Test confusion matrix
    cm = np.array([[22, 3], [5, 20]])
    fig = plot_confusion_matrix(cm, ['NORMAL', 'PNEUMONIA'], "Test Model", 
                                "./test_figures/confusion_matrix.png")
    plt.close(fig)
    
    # Test comparison
    results = {
        'ResNet50': {'accuracy': 88.0, 'precision': 87.5, 'recall': 88.2, 'f1_score': 87.8},
        'EfficientNet-B0': {'accuracy': 90.0, 'precision': 89.5, 'recall': 90.5, 'f1_score': 90.0}
    }
    fig = plot_comparison_bar(results, save_path="./test_figures/comparison.png")
    plt.close(fig)
    
    # Test LaTeX table
    latex_table = create_latex_table(results)
    print("\nTableau LaTeX généré:")
    print(latex_table)
    
    print("\nTests terminés avec succès!")
