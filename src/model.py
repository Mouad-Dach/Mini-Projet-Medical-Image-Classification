"""
Définition des modèles de classification
=========================================

Ce module définit les architectures de réseaux de neurones pour la
classification de radiographies thoraciques: ResNet50 et EfficientNet-B0.

Les modèles utilisent le transfer learning avec des poids pré-entraînés
sur ImageNet, et sont adaptés pour la classification binaire.

Auteur: Projet de Classification d'Images Médicales
Date: Janvier 2026
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple, Optional
import timm


class ResNet50Classifier(nn.Module):
    """
    Classificateur basé sur ResNet50 avec transfer learning.
    
    ResNet50 utilise des connexions résiduelles qui permettent
    d'entraîner des réseaux très profonds en évitant le problème
    du gradient qui disparaît.
    
    Attributes:
        backbone: Le réseau ResNet50 pré-entraîné
        classifier: Couche de classification finale
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.5
    ):
        """
        Initialise le classificateur ResNet50.
        
        Args:
            num_classes: Nombre de classes (2 pour NORMAL/PNEUMONIA)
            pretrained: Utiliser les poids pré-entraînés ImageNet
            freeze_backbone: Geler les couches du backbone
            dropout_rate: Taux de dropout pour la régularisation
        """
        super(ResNet50Classifier, self).__init__()
        
        # Charger ResNet50 pré-entraîné
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        
        # Nombre de features avant la couche finale
        num_features = self.backbone.fc.in_features
        
        # Remplacer la couche de classification finale
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes)
        )
        
        # Geler le backbone si demandé
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Gèle toutes les couches sauf la couche de classification."""
        for name, param in self.backbone.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self, layers_to_unfreeze: int = -1):
        """
        Dégèle progressivement les couches du backbone pour le fine-tuning.
        
        Args:
            layers_to_unfreeze: Nombre de couches à dégeler (-1 = toutes)
        """
        # D'abord, tout geler
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Toujours dégeler la couche fc
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        
        if layers_to_unfreeze == -1:
            # Dégeler tout
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Dégeler les dernières couches (layer4, layer3, etc.)
            layers = ['layer4', 'layer3', 'layer2', 'layer1']
            for i, layer_name in enumerate(layers[:layers_to_unfreeze]):
                layer = getattr(self.backbone, layer_name)
                for param in layer.parameters():
                    param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Propagation avant.
        
        Args:
            x: Tensor d'entrée de forme (batch_size, 3, 224, 224)
            
        Returns:
            Logits de forme (batch_size, num_classes)
        """
        return self.backbone(x)
    
    def get_trainable_params(self) -> int:
        """Retourne le nombre de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Retourne le nombre total de paramètres."""
        return sum(p.numel() for p in self.parameters())


class EfficientNetB0Classifier(nn.Module):
    """
    Classificateur basé sur EfficientNet-B0 avec transfer learning.
    
    EfficientNet utilise une mise à l'échelle composée qui optimise
    simultanément la profondeur, la largeur et la résolution du réseau.
    
    EfficientNet-B0 est particulièrement efficace pour les petits datasets
    car il offre un bon équilibre entre performance et nombre de paramètres.
    
    Attributes:
        model: Le réseau EfficientNet-B0 complet
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.5
    ):
        """
        Initialise le classificateur EfficientNet-B0.
        
        Args:
            num_classes: Nombre de classes
            pretrained: Utiliser les poids pré-entraînés
            freeze_backbone: Geler les couches du backbone
            dropout_rate: Taux de dropout pour la régularisation
        """
        super(EfficientNetB0Classifier, self).__init__()
        
        # Utiliser timm pour charger EfficientNet-B0
        self.model = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout_rate
        )
        
        # Geler le backbone si demandé
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Gèle toutes les couches sauf le classificateur."""
        for name, param in self.model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self, layers_to_unfreeze: int = -1):
        """
        Dégèle progressivement les couches du backbone.
        
        Args:
            layers_to_unfreeze: Nombre de blocs à dégeler (-1 = tous)
        """
        # D'abord, tout geler
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Toujours dégeler le classificateur
        for param in self.model.classifier.parameters():
            param.requires_grad = True
        
        if layers_to_unfreeze == -1:
            # Dégeler tout
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            # Dégeler les derniers blocs
            # EfficientNet-B0 a 7 blocs (blocks.0 à blocks.6)
            blocks_to_unfreeze = min(layers_to_unfreeze, 7)
            for i in range(7 - blocks_to_unfreeze, 7):
                for param in self.model.blocks[i].parameters():
                    param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Propagation avant.
        
        Args:
            x: Tensor d'entrée de forme (batch_size, 3, 224, 224)
            
        Returns:
            Logits de forme (batch_size, num_classes)
        """
        return self.model(x)
    
    def get_trainable_params(self) -> int:
        """Retourne le nombre de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Retourne le nombre total de paramètres."""
        return sum(p.numel() for p in self.parameters())


def create_model(
    model_name: str = 'resnet50',
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.5
) -> nn.Module:
    """
    Factory function pour créer un modèle.
    
    Args:
        model_name: Nom du modèle ('resnet50' ou 'efficientnet_b0')
        num_classes: Nombre de classes
        pretrained: Utiliser les poids pré-entraînés
        freeze_backbone: Geler le backbone
        dropout_rate: Taux de dropout
        
    Returns:
        Instance du modèle
        
    Raises:
        ValueError: Si le nom du modèle n'est pas reconnu
    """
    model_name = model_name.lower()
    
    if model_name == 'resnet50':
        model = ResNet50Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
    elif model_name in ['efficientnet_b0', 'efficientnetb0', 'efficientnet']:
        model = EfficientNetB0Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
    else:
        raise ValueError(f"Modèle non reconnu: {model_name}. "
                        f"Utilisez 'resnet50' ou 'efficientnet_b0'.")
    
    return model


def get_model_info(model: nn.Module) -> dict:
    """
    Retourne des informations sur le modèle.
    
    Args:
        model: Instance du modèle
        
    Returns:
        Dictionnaire avec les informations du modèle
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': frozen_params,
        'trainable_percentage': (trainable_params / total_params) * 100
    }


if __name__ == "__main__":
    # Test des modèles
    print("Test des modèles de classification...\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositif: {device}\n")
    
    # Créer un batch de test
    test_input = torch.randn(4, 3, 224, 224).to(device)
    
    for model_name in ['resnet50', 'efficientnet_b0']:
        print("=" * 50)
        print(f"Modèle: {model_name.upper()}")
        print("=" * 50)
        
        model = create_model(
            model_name=model_name,
            num_classes=2,
            pretrained=True,
            freeze_backbone=True
        ).to(device)
        
        # Obtenir les informations
        info = get_model_info(model)
        print(f"Paramètres totaux: {info['total_params']:,}")
        print(f"Paramètres entraînables: {info['trainable_params']:,}")
        print(f"Paramètres gelés: {info['frozen_params']:,}")
        print(f"Pourcentage entraînable: {info['trainable_percentage']:.2f}%")
        
        # Test forward pass
        with torch.no_grad():
            output = model(test_input)
        
        print(f"\nForme d'entrée: {test_input.shape}")
        print(f"Forme de sortie: {output.shape}")
        print(f"Exemple de sortie: {output[0]}")
        print()
