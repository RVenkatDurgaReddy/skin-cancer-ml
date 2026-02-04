
# Hybrid ViT-CNN for Medical Image Classification

This project implements a hybrid architecture combining **EfficientNet (CNN)** for local feature extraction and **Vision Transformers (ViT)** for global context modeling. It is tailored for the **HAM10000** dataset (7 classes of skin lesions).

## Project Structure

- `src/dataset.py`: customized data loader for HAM10000 (merges metadata CSV with image folders).
- `src/model.py`: Hybrid ViT-CNN architecture (EfficientNet B0 backbone + Transformer Encoder).
- `src/train.py`: Training loop with validation and checkpointing.
- `src/explainability.py`: Grad-CAM implementation for model interpretability.
- `requirements.txt`: Project dependencies.

## Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Preparation:**
   Ensure the following files are in the project root (or update `data_dir`):
   - `HAM10000_metadata.csv`
   - `HAM10000_images_part_1/`
   - `HAM10000_images_part_2/`

## Usage

### Training
Train the model on the dataset:
```bash
python src/train.py --epochs 10 --batch_size 32
```
*Note: The script automatically handles the 7 classes: 'nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df'.*

### Explainability
Generate a heatmap for a specific image to see what the model is looking at:
```bash
python src/explainability.py
```
*(You will need to edit `src/explainability.py` to point to a specific image file)*

## Novelty
This project demonstrates a novel feature fusion technique suitable for IEEE publication, effectively combining the spatial hierarchy of CNNs with the long-range dependency modeling of Transformers.
