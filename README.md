# CNN image classification: people and melanoma

Machine-learning course project (2025) comparing convolutional networks trained from scratch with transfer learning on **MobileNetV2**, in Keras/TensorFlow, on two binary image-classification tasks:

1. **Human vs non-human**: images of human faces vs other objects ([Kaggle dataset](https://www.kaggle.com/datasets/aliasgartaksali/human-and-non-human)).
2. **Melanoma**: malignant vs benign skin lesions ([Kaggle dataset](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images)).

## Results

Accuracy on the datasets' test sets, which the models never saw during training:

| Model | Task | Input | Test accuracy | Per class |
|---|---|---|---:|---|
| Simple CNN, from scratch | human vs non-human | 150 × 150 | 99.1% (2699 / 2723) | human 99.6%, non-human 98.6% |
| Deeper CNN with BatchNorm, from scratch | human vs non-human | 150 × 150 | 98.7% (2687 / 2723) | human 97.6%, non-human 99.8% |
| MobileNetV2, transfer learning | human vs non-human | 224 × 224 | **99.9%** (2721 / 2723) | human 99.9%, non-human 100% |
| MobileNetV2, transfer learning | melanoma | 224 × 224 | **91.5%** (915 / 1000) | malignant 87.0%, benign 96.0% |

<img src="docs/melanoma_confusion_matrix.png" width="420" alt="Melanoma confusion matrix: 435 of 500 malignant and 480 of 500 benign lesions classified correctly">

What the comparison showed:

- On the clean human/non-human images even the small CNN reaches 99%. The deeper network does not help: it overfits slightly and misses more people (97.6%).
- A simple CNN was not enough for melanoma, where training and validation curves diverged. Freezing an ImageNet-pretrained MobileNetV2 and training only a small head, with a lower learning rate, early stopping and checkpointing, brought test accuracy to 91.5%.
- For melanoma the costliest error is a missed malignant lesion: 65 of 500 (13%) were classified as benign. Recall for the malignant class is the metric to improve next, e.g. by fine-tuning the top MobileNetV2 blocks or adjusting the decision threshold.

> This is a course project, not a diagnostic tool.

## Models

| Script | Model |
|---|---|
| `CNN_prosty.py` | Simple CNN: 3 × (Conv2D → MaxPooling), Dense 128, Dropout 0.5, sigmoid output |
| `CNN_zlozony.py` | Deeper CNN: 3 blocks of 2 × (Conv2D → BatchNorm) → MaxPooling → Dropout, then Dense 256 and Dropout 0.5 |
| `train_mobilenet.py` | MobileNetV2 (ImageNet weights, frozen) → GlobalAveragePooling → Dense 128 → Dropout 0.5 → sigmoid |
| `mobilenet_cancer.py` | The same MobileNetV2 head for melanoma, with Adam at lr 1e-4, early stopping (patience 5) and best-checkpoint saving |
| `testowanie_modelu.py` | Runs a saved model over the test folders, prints hits per class and plots correct vs wrong predictions |
| `utils.py` | Downloads and unzips a Kaggle dataset through the Kaggle API, creates `models/` |
| `main.py` | Console menu that ties it all together |

All models use binary cross-entropy, the Adam optimiser, 10 epochs, batch size 32 (16 for melanoma) and an 80/20 train/validation split, with augmentation by rotation (±20°), zoom (0.2) and horizontal flip.

## Running it

Requires TensorFlow 2.16 or newer (Keras 3).

```bash
pip install -r requirements.txt
```

1. Create a Kaggle API token (Kaggle → **Settings → API → Create New Token**) and save the downloaded `kaggle.json` in the project folder. It holds your personal key and is git-ignored, so it never ends up in the repository.
2. Start the menu:
   ```bash
   python main.py
   ```
   - `1`, `2` download and unpack the human/non-human and melanoma datasets
   - `3`–`6` train the simple CNN, the deeper CNN, MobileNetV2 and the melanoma model (saved to `models/`)
   - `7`–`10` test the same four models on the test sets

Trained models are not included, so train them before testing. Dataset paths in the training scripts use Windows separators. Code comments, docstrings and console messages are in Polish.

## Author

Patryk Kowalczyk, MSc in Artificial Intelligence and Machine Learning, WSB Merito University Wrocław.
[LinkedIn](https://www.linkedin.com/in/patryk-kowalczyk-it/) · [Behance](https://www.behance.net/patrykdesign) · [GitHub](https://github.com/patrykkow)
