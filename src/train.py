"""
Boucle d'entraînement avec validation et early stopping
========================================================

Ce module implémente la boucle d'entraînement complète avec:
- Validation à chaque époque
- Early stopping pour éviter le surapprentissage
- Sauvegarde du meilleur modèle
- Learning rate scheduling

Auteur: Projet de Classification d'Images Médicales
Date: Janvier 2026
"""

import os
import time
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from tqdm import tqdm


@dataclass
class TrainingConfig:
    """Configuration pour l'entraînement."""
    
    # Hyperparamètres
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    max_epochs: int = 20
    
    # Early stopping
    patience: int = 5
    min_delta: float = 1e-4
    
    # Learning rate scheduling
    use_scheduler: bool = True
    scheduler_patience: int = 3
    scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    
    # Sauvegarde
    checkpoint_dir: str = './checkpoints'
    save_best_only: bool = True
    
    # Dispositif
    device: str = 'auto'
    
    def __post_init__(self):
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Créer le répertoire de checkpoints
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)


@dataclass
class TrainingHistory:
    """Historique de l'entraînement."""
    
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    train_accuracies: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    
    def add_epoch(
        self,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        lr: float
    ):
        """Ajoute les métriques d'une époque."""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accuracies.append(train_acc)
        self.val_accuracies.append(val_acc)
        self.learning_rates.append(lr)
    
    def to_dict(self) -> dict:
        """Convertit l'historique en dictionnaire."""
        return {
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'train_accuracy': self.train_accuracies,
            'val_accuracy': self.val_accuracies,
            'learning_rate': self.learning_rates
        }


class EarlyStopping:
    """
    Implémentation du early stopping pour éviter le surapprentissage.
    
    Sur un petit dataset, le surapprentissage peut arriver très rapidement.
    L'early stopping permet d'arrêter l'entraînement quand la performance
    sur la validation ne s'améliore plus.
    """
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = 'min',
        verbose: bool = True
    ):
        """
        Initialise l'early stopping.
        
        Args:
            patience: Nombre d'époques sans amélioration avant arrêt
            min_delta: Amélioration minimale requise
            mode: 'min' pour la loss, 'max' pour l'accuracy
            verbose: Afficher les messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.should_stop = False
        self.best_epoch = 0
    
    def __call__(self, value: float, epoch: int) -> bool:
        """
        Vérifie si l'entraînement doit s'arrêter.
        
        Args:
            value: Valeur actuelle de la métrique
            epoch: Époque actuelle
            
        Returns:
            True si l'entraînement doit s'arrêter
        """
        if self.mode == 'min':
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = value
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping: {self.counter}/{self.patience} "
                      f"(meilleure valeur: {self.best_value:.4f} à l'époque {self.best_epoch})")
            
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f"\n>>> Early stopping déclenché à l'époque {epoch}")
                return True
        
        return False


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: str,
    epoch: int
) -> Tuple[float, float]:
    """
    Entraîne le modèle pour une époque.
    
    Args:
        model: Le modèle à entraîner
        train_loader: DataLoader d'entraînement
        criterion: Fonction de perte
        optimizer: Optimiseur
        device: Dispositif (cuda/cpu)
        epoch: Numéro de l'époque
        
    Returns:
        Tuple (loss moyenne, accuracy)
    """
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(
        train_loader,
        desc=f"Époque {epoch:02d} [Train]",
        leave=False
    )
    
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping pour stabiliser l'entraînement
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistiques
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Mettre à jour la barre de progression
        progress_bar.set_postfix({
            'loss': loss.item(),
            'acc': 100 * correct / total
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: str,
    epoch: int
) -> Tuple[float, float]:
    """
    Valide le modèle.
    
    Args:
        model: Le modèle à valider
        val_loader: DataLoader de validation
        criterion: Fonction de perte
        device: Dispositif
        epoch: Numéro de l'époque
        
    Returns:
        Tuple (loss moyenne, accuracy)
    """
    model.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        progress_bar = tqdm(
            val_loader,
            desc=f"Époque {epoch:02d} [Val]  ",
            leave=False
        )
        
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({
                'loss': loss.item(),
                'acc': 100 * correct / total
            })
    
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def save_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    val_loss: float,
    val_acc: float,
    filepath: str
):
    """
    Sauvegarde un checkpoint du modèle.
    
    Args:
        model: Le modèle à sauvegarder
        optimizer: L'optimiseur
        epoch: Numéro de l'époque
        val_loss: Loss de validation
        val_acc: Accuracy de validation
        filepath: Chemin du fichier
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None
) -> Tuple[nn.Module, Optional[Optimizer], int]:
    """
    Charge un checkpoint.
    
    Args:
        filepath: Chemin du fichier
        model: Le modèle
        optimizer: L'optimiseur (optionnel)
        
    Returns:
        Tuple (modèle, optimiseur, époque)
    """
    checkpoint = torch.load(filepath, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return model, optimizer, checkpoint['epoch']


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    model_name: str = 'model',
    class_weights: Optional[torch.Tensor] = None
) -> Tuple[nn.Module, TrainingHistory]:
    """
    Boucle d'entraînement complète.
    
    Args:
        model: Le modèle à entraîner
        train_loader: DataLoader d'entraînement
        val_loader: DataLoader de validation
        config: Configuration d'entraînement
        model_name: Nom du modèle pour la sauvegarde
        class_weights: Poids des classes (optionnel)
        
    Returns:
        Tuple (meilleur modèle, historique)
    """
    device = config.device
    model = model.to(device)
    
    # Critère de perte avec poids optionnels
    if class_weights is not None:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimiseur Adam
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = None
    if config.use_scheduler:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
            min_lr=config.min_lr
        )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.patience,
        min_delta=config.min_delta,
        mode='min'
    )
    
    # Historique
    history = TrainingHistory()
    best_val_loss = float('inf')
    best_model_path = Path(config.checkpoint_dir) / f'{model_name}_best.pth'
    
    print("\n" + "=" * 70)
    print(f"ENTRAÎNEMENT: {model_name.upper()}")
    print("=" * 70)
    print(f"Époques max: {config.max_epochs}")
    print("=" * 70 + "\n")
    
    start_time = time.time()
    
    for epoch in range(1, config.max_epochs + 1):
        epoch_start = time.time()
        
        # Entraînement
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validation
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Learning rate actuel
        current_lr = optimizer.param_groups[0]['lr']
        
        # Enregistrer l'historique
        history.add_epoch(train_loss, val_loss, train_acc, val_acc, current_lr)
        
        # Afficher les résultats de l'époque
        epoch_time = time.time() - epoch_start
        print(f"\nÉpoque {epoch:02d}/{config.max_epochs} ({epoch_time:.1f}s)")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  LR: {current_lr:.2e}")
        
        # Sauvegarder le meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_acc, str(best_model_path)
            )
            # Afficher seulement le nom du fichier, pas le chemin complet
            print(f"  ★ Nouveau meilleur modèle sauvegardé: {model_name}_best.pth (val_loss: {val_loss:.4f})")
        
        # Scheduler step
        if scheduler is not None:
            scheduler.step(val_loss)
        
        # Early stopping
        if early_stopping(val_loss, epoch):
            print(f"\n>>> Arrêt anticipé après {epoch} époques")
            break
    
    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"ENTRAÎNEMENT TERMINÉ")
    print(f"Temps total: {total_time / 60:.1f} minutes")
    print(f"Meilleure validation loss: {best_val_loss:.4f}")
    print(f"Modèle sauvegardé: {model_name}_best.pth")
    print("=" * 70)
    
    # Charger le meilleur modèle
    model, _, _ = load_checkpoint(str(best_model_path), model)
    
    return model, history


if __name__ == "__main__":
    # Test du module
    print("Test du module d'entraînement...")
    
    # Configuration de test
    config = TrainingConfig(
        max_epochs=2,
        learning_rate=1e-4
    )
    
    print(f"\nConfiguration:")
    print(f"  Device: {config.device}")
    print(f"  Max epochs: {config.max_epochs}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Patience: {config.patience}")
    print(f"  Checkpoint dir: {config.checkpoint_dir}")
