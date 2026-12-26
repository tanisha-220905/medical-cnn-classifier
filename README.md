# Pneumonia Classification with a Custom CNN

A TensorFlow/Keras computer vision project that classifies chest X-rays as
**NORMAL** or **PNEUMONIA**. The project includes a custom CNN trained from
scratch, reproducible training and evaluation scripts, interpretability tools,
and a Streamlit inference prototype.

> **Educational use only.** This model is not clinically validated and must
> not be used for diagnosis or treatment.

## Experiment at a glance

| Held-out accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| 65.06% | 64.19% | 99.74% | 78.11% | 0.8322 |

The selected checkpoint was epoch 4 of 9 completed epochs, chosen by
validation loss. Results use a 0.5 threshold with PNEUMONIA as the positive
class. The test set contained 624 images.

![Confusion matrix with 17 true negatives, 217 false positives, 1 false negative and 389 true positives](reports/confusion_matrix.svg)

The model detected 389 of 390 pneumonia images and flagged 217 of 234 normal
images. The high recall therefore comes with a high false-positive rate.
See the [experiment data](reports/experiment.json) for the full classification
report and rounded epoch logs.

## Architecture

```mermaid
flowchart TD
    A["150 × 150 grayscale input"] --> B["Random rotation and zoom (training only)"]
    B --> C["Conv 16 → BatchNorm → ReLU → MaxPool"]
    C --> D["Conv 32 → BatchNorm → ReLU → MaxPool"]
    D --> E["Conv 64 → BatchNorm → ReLU → MaxPool"]
    E --> F["Global average pooling"]
    F --> G["Dense 64, ReLU → Dropout 0.4"]
    G --> H["Dense 1, sigmoid"]
```

The network has 27,857 parameters. Training uses Adam, binary cross-entropy,
early stopping, best-model checkpointing and learning-rate reduction.

![Training and validation accuracy and loss across nine epochs](reports/training_curves.svg)

The curves use the rounded values printed by Keras during the recorded run.

## Quick start

Use Python 3.11 or 3.12 in a virtual environment. From the repository root

```bash
python -m venv .venv
# Activate the environment using your platform's activation command.
python -m pip install -r requirements.txt
```

Place the extracted dataset under `data/chest_xray/` with the split layout
described in [data/README.md](data/README.md). Alternatively, pass
`--data PATH` before the command.

```bash
python main.py explore --out outputs/exploration
python main.py train --out models/run_01 --epochs 20 --batch-size 32
python main.py evaluate --model models/run_01/best.keras --out outputs/evaluation_01
python main.py interpret --model models/run_01/best.keras --out outputs/interpretation_01
python -m unittest discover -s tests -v
```

Use a new output directory for each run. Training selects the checkpoint using
validation loss. Evaluation writes a classification report, confusion matrix
and ROC curve. Interpretation generates Grad-CAM overlays, feature maps and
first-layer filters.

## Interactive prototype

The [Streamlit prototype](PROTOTYPE.md) accepts a PNG or JPEG and displays the
model class and sigmoid score. Generate a checkpoint with the training command
or the Colab notebook, then place it at `models/best.keras`.

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

The checkpoint and dataset are excluded from Git. See
[prototype verification](PROTOTYPE_VERIFICATION.md) for the tested scope.

## Google Colab

[Open the training notebook in Colab](https://colab.research.google.com/github/tanisha-220905/medical-cnn-classifier/blob/main/Pneumonia_CNN_Colab.ipynb). Run the cells in order to
download the public dataset, train the CNN, evaluate the selected checkpoint
and generate visualizations. The final cell packages the results and checkpoint
for download. A GPU runtime is optional. The notebook is a reproducible
workflow; a new run may produce different results.

## Dataset

The [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
is associated with Kermany et al.,
[Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010),
Cell, 2018. Verify the dataset terms before redistribution. Images are not
included in this repository.

| Split | NORMAL | PNEUMONIA |
| --- | ---: | ---: |
| Train | 1,341 | 3,875 |
| Validation | 8 | 8 |
| Test | 234 | 390 |

The loader preserves the provided splits and checks for byte-identical
cross-split files. This check cannot establish patient independence or detect
all near-duplicates.

## Project layout

```text
app.py                  Streamlit inference interface
main.py                 Training and evaluation CLI
src/                    Data, model, training, evaluation and Grad-CAM
notebooks/              Guided local notebooks
Pneumonia_CNN_Colab.ipynb  Colab workflow
reports/                Recorded experiment metrics and charts
tests/                  Unit tests
```

## Limitations

The validation set has only 16 images, and the training classes are imbalanced.
The data may reflect pediatric populations, acquisition artifacts and labeling
bias. Grad-CAM is a coarse visualization of score-associated regions and does
not establish clinical reasoning. Larger patient-separated validation cohorts,
external evaluation and calibration are important next steps.

The prototype and results are intended for learning and portfolio demonstration.
