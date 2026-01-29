# Medical Image Classification: Pneumonia Detection

Deep Learning mini-project for classifying Chest X-Ray images (Normal vs Pneumonia).

## Project Structure

```
project/
├── data/                 # Dataset directory (Test/Train/Val)
├── src/                  # Source code modules
│   ├── dataset.py        # Data loading and augmentation
│   ├── model.py          # Model architectures (ResNet50, EfficientNet)
│   ├── train.py          # Training loop and early stopping
│   ├── evaluate.py       # Evaluation metrics
│   └── utils.py          # Plotting and helpers
├── report/               # Generated reports and figures
│   └── figures/          # Saved training curves and matrices
├── main.ipynb            # Main execution notebook
└── requirements.txt      # Project dependencies
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the pipeline**:
   Open `main.ipynb` in Jupyter Notebook or VS Code and execute all cells.

## Models

The project implements and compares two architectures using Transfer Learning:
- **ResNet50**
- **EfficientNet-B0**

## Results

All figures (confusion matrices, training curves) and metrics are automatically saved in `report/figures/`.
