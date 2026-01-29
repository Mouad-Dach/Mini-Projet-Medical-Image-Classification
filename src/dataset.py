"""
Dataset et DataLoader pour la classification de radiographies thoraciques
==========================================================================

Ce module définit les classes et fonctions pour charger et augmenter
les données d'images médicales pour la classification NORMAL vs PNEUMONIA.

Auteur: Projet de Classification d'Images Médicales
Date: Janvier 2026
"""

import os
import warnings
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# Supprimer le warning pin_memory
warnings.filterwarnings('ignore', message='.*pin_memory.*')


class ChestXRayDataset(Dataset):
    """
    Dataset PyTorch pour les radiographies thoraciques.
    
    Attributes:
        root_dir: Répertoire racine contenant les images
        transform: Transformations à appliquer aux images
        class_to_idx: Mapping des noms de classes vers les indices
        samples: Liste des tuples (chemin_image, label)
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        target_size: Tuple[int, int] = (224, 224)
    ):
        """
        Initialise le dataset.
        
        Args:
            root_dir: Chemin vers le répertoire contenant les sous-dossiers de classes
            transform: Transformations optionnelles à appliquer
            target_size: Taille cible des images (hauteur, largeur)
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.target_size = target_size
        
        # Définir les classes
        self.classes = ['NORMAL', 'PNEUMONIA']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Charger tous les échantillons
        self.samples = self._load_samples()
        
        if len(self.samples) == 0:
            raise ValueError(f"Aucune image trouvée dans {root_dir}")
    
    def _load_samples(self) -> list:
        """
        Charge la liste des échantillons (chemin, label).
        
        Returns:
            Liste de tuples (chemin_image, label)
        """
        samples = []
        valid_extensions = {'.jpeg', '.jpg', '.png', '.bmp', '.gif'}
        
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            
            if not class_dir.exists():
                print(f"Attention: Répertoire non trouvé - {class_name}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in valid_extensions:
                    samples.append((str(img_path), class_idx))
        
        return samples
    
    def __len__(self) -> int:
        """Retourne le nombre d'échantillons dans le dataset."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Récupère un échantillon par son index.
        
        Args:
            idx: Index de l'échantillon
            
        Returns:
            Tuple (image_tensor, label)
        """
        img_path, label = self.samples[idx]
        
        # Charger et convertir l'image en RGB
        image = Image.open(img_path).convert('RGB')
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Retourne la distribution des classes dans le dataset.
        
        Returns:
            Dictionnaire {nom_classe: nombre_échantillons}
        """
        distribution = {cls: 0 for cls in self.classes}
        
        for _, label in self.samples:
            class_name = self.classes[label]
            distribution[class_name] += 1
        
        return distribution


def get_train_transforms(target_size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    """
    Retourne les transformations pour l'entraînement avec augmentation de données.
    
    L'augmentation de données est cruciale pour les petits datasets car elle:
    - Augmente artificiellement la taille du dataset
    - Améliore la généralisation du modèle
    - Réduit le surapprentissage
    
    Args:
        target_size: Taille cible des images (hauteur, largeur)
        
    Returns:
        Composition de transformations
    """
    return transforms.Compose([
        # Redimensionner l'image
        transforms.Resize(target_size),
        
        # Augmentation de données
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),
        
        # Conversion en tensor et normalisation
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # Moyennes ImageNet
            std=[0.229, 0.224, 0.225]    # Écarts-types ImageNet
        )
    ])


def get_val_transforms(target_size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    """
    Retourne les transformations pour la validation/test (sans augmentation).
    
    Args:
        target_size: Taille cible des images (hauteur, largeur)
        
    Returns:
        Composition de transformations
    """
    return transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def create_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    num_workers: int = 0,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Crée les DataLoaders pour l'entraînement, la validation et le test.
    
    Args:
        data_dir: Répertoire racine contenant train/, val/, test/
        batch_size: Taille des batches (petit pour éviter le surapprentissage)
        num_workers: Nombre de workers pour le chargement parallèle
        target_size: Taille cible des images
        
    Returns:
        Tuple (train_loader, val_loader, test_loader)
    """
    data_path = Path(data_dir)
    
    # Créer les datasets
    train_dataset = ChestXRayDataset(
        root_dir=data_path / 'train',
        transform=get_train_transforms(target_size),
        target_size=target_size
    )
    
    val_dataset = ChestXRayDataset(
        root_dir=data_path / 'val',
        transform=get_val_transforms(target_size),
        target_size=target_size
    )
    
    test_dataset = ChestXRayDataset(
        root_dir=data_path / 'test',
        transform=get_val_transforms(target_size),
        target_size=target_size
    )
    
    # Afficher les distributions
    print("\n" + "=" * 50)
    print("DISTRIBUTION DES DONNÉES")
    print("=" * 50)
    
    for name, dataset in [('Train', train_dataset), ('Val', val_dataset), ('Test', test_dataset)]:
        dist = dataset.get_class_distribution()
        print(f"{name:6s}: {len(dataset):3d} images - {dist}")
    
    print("=" * 50 + "\n")
    
    # Créer les DataLoaders
    # Déterminer si pin_memory doit être activé (seulement si un accélérateur est trouvé)
    use_pin_memory = torch.cuda.is_available() or torch.backends.mps.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    return train_loader, val_loader, test_loader


def get_class_weights(train_loader: DataLoader) -> torch.Tensor:
    """
    Calcule les poids des classes pour gérer le déséquilibre éventuel.
    
    Args:
        train_loader: DataLoader d'entraînement
        
    Returns:
        Tensor des poids pour chaque classe
    """
    class_counts = [0, 0]
    
    for _, labels in train_loader:
        for label in labels:
            class_counts[label.item()] += 1
    
    total = sum(class_counts)
    weights = [total / (2 * count) if count > 0 else 1.0 for count in class_counts]
    
    return torch.FloatTensor(weights)


if __name__ == "__main__":
    # Test du module
    print("Test du module dataset...")
    
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dir='./data',
            batch_size=16
        )
        
        # Vérifier un batch
        images, labels = next(iter(train_loader))
        print(f"\nForme des images: {images.shape}")
        print(f"Labels: {labels}")
        print(f"Plage des valeurs: [{images.min():.2f}, {images.max():.2f}]")
        
        # Calculer les poids des classes
        weights = get_class_weights(train_loader)
        print(f"\nPoids des classes: {weights}")
        
    except Exception as e:
        print(f"Erreur lors du test: {e}")
        print("Assurez-vous que le dataset existe dans ./data/")
