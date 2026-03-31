# Nonspeech Audio Classification with PyTorch

This project implements a PyTorch-based audio classification pipeline for recognizing **7 human nonspeech sound classes** from the **Nonspeech7k** dataset.

The system converts raw audio into **Mel-spectrograms**, applies **data augmentation**, and trains a **custom residual CNN** for multi-class classification.

## What this project does

- Loads WAV audio files and metadata from CSV files
- Converts audio to **128-band Mel-spectrograms**
- Normalizes spectrograms using training-set statistics
- Applies data augmentation during training:
  - frequency masking
  - time masking
  - time shifting
  - amplitude scaling
  - Gaussian noise
- Trains a custom **Residual CNN** in PyTorch
- Handles class imbalance using **weighted cross-entropy loss**
- Evaluates performance using **macro F1, precision, and recall**
- Performs **3-fold stratified cross-validation**
- Saves trained models, logs, and evaluation plots

## Dataset

This project is designed for the **Nonspeech7k** dataset.

The dataset contains 7 classes of human nonspeech sounds:

- Cough
- Sneeze
- Snore
- Laugh
- Crying
- Sniff
- Throat_Clear

Dataset source:
- Zenodo: Nonspeech7k
- Paper: *Nonspeech7k dataset: Classification and analysis of human nonspeech sound*

## Model overview

The model is a lightweight convolutional network with residual blocks:

- Initial convolution + batch normalization + max pooling
- 3 residual blocks with increasing channels
- Adaptive average pooling
- Fully connected classifier with dropout

This makes the model simple enough to train while still capturing useful time-frequency patterns from spectrograms.

## Tech stack

- Python
- PyTorch
- Torchaudio
- NumPy
- Pandas
- Scikit-learn
- Matplotlib