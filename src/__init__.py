"""
Module de classification d'images médicales
============================================

Ce package contient les modules pour la classification
de radiographies thoraciques (NORMAL vs PNEUMONIA).

Modules:
    - dataset: Chargement et augmentation des données
    - model: Définitions des architectures (ResNet50, EfficientNet-B0)
    - train: Boucle d'entraînement avec early stopping
    - evaluate: Évaluation et métriques
    - utils: Fonctions utilitaires et visualisation
"""

from .dataset import ChestXRayDataset, create_dataloaders, get_class_weights
from .model import create_model, ResNet50Classifier, EfficientNetB0Classifier
from .train import train, TrainingConfig, TrainingHistory
from .evaluate import evaluate_model, compute_metrics
from .utils import set_seed, get_device, plot_training_history, plot_confusion_matrix

__version__ = '1.0.0'
__author__ = 'Projet Classification Images Médicales'
