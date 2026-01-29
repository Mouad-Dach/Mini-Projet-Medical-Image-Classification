"""
Script pour nettoyer et réexécuter le notebook principal
=========================================================

Ce script :
1. Nettoie les outputs du notebook
2. Redémarre le kernel
3. Exécute toutes les cellules avec le nouveau code

Usage: python clean_and_run.py
"""

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor, ClearOutputPreprocessor
from pathlib import Path
import sys

def clean_notebook(notebook_path):
    """Nettoie les outputs d'un notebook."""
    print(f"📝 Nettoyage du notebook: {notebook_path.name}")

    # Lire le notebook
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    # Nettoyer les outputs
    clear_output = ClearOutputPreprocessor()
    clear_output.preprocess(nb, {})

    # Sauvegarder
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

    print(f"✅ Outputs nettoyés")

def execute_notebook(notebook_path):
    """Exécute toutes les cellules du notebook."""
    print(f"\n🚀 Exécution du notebook: {notebook_path.name}")

    # Lire le notebook
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    # Configurer l'exécuteur
    ep = ExecutePreprocessor(
        timeout=600,  # 10 minutes max par cellule
        kernel_name='python3'
    )

    try:
        # Exécuter
        ep.preprocess(nb, {'metadata': {'path': str(notebook_path.parent)}})

        # Sauvegarder
        with open(notebook_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)

        print(f"✅ Notebook exécuté avec succès")
        return True

    except Exception as e:
        print(f"❌ Erreur lors de l'exécution: {e}")
        return False

def main():
    """Fonction principale."""
    notebook_path = Path(__file__).parent / 'main.ipynb'

    if not notebook_path.exists():
        print(f"❌ Notebook non trouvé: {notebook_path}")
        sys.exit(1)

    print("=" * 70)
    print("NETTOYAGE ET RÉEXÉCUTION DU NOTEBOOK")
    print("=" * 70)

    # Nettoyer
    clean_notebook(notebook_path)

    # Exécuter
    success = execute_notebook(notebook_path)

    print("\n" + "=" * 70)
    if success:
        print("✅ TERMINÉ AVEC SUCCÈS")
        print("\nLe notebook a été nettoyé et réexécuté avec le nouveau code.")
        print("Tous les chemins Windows ont été supprimés des outputs.")
    else:
        print("⚠️ TERMINÉ AVEC ERREURS")
        print("\nVeuillez exécuter le notebook manuellement dans Jupyter.")
    print("=" * 70)

if __name__ == "__main__":
    main()
