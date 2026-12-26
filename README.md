# Pneumonia Detection from Chest X-ray Images using a Custom CNN

An educational TensorFlow/Keras project for classifying chest X-rays as **NORMAL** or **PNEUMONIA**. It demonstrates a complete workflow from inspection to a small CNN trained from scratch. It is **not clinically validated** and must not be used for diagnosis or treatment.

## Dataset

The expected layout is described in [data/README.md](data/README.md). The workspace contains the original-style train, validation and test folders. The default loader uses the sibling `chest_xray` folder when available, otherwise `data/chest_xray`. An explicit `--data` path overrides both.

The commonly distributed [Chest X-Ray Images (Pneumonia) dataset on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) is attributed to the work of Kermany et al., [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010), Cell, 2018. Verify the provenance and terms of your copy before redistribution. Images are not included in this repository.

The inspected local copy contains 1,341 NORMAL and 3,875 PNEUMONIA training images, 8 of each class for validation, and 234 NORMAL and 390 PNEUMONIA test images. Counts reflect supported image files, not a full decode audit.

## Workflow

1. Inspect folders, counts, sample images and exact cross-split duplicates.
2. Decode grayscale images, resize to 150 × 150, normalize to [0, 1], and encode NORMAL as 0 and PNEUMONIA as 1.
3. Train with augmentation on training batches only. Select the checkpoint by validation loss.
4. Evaluate the fixed checkpoint on the held-out test set.
5. Inspect feature maps, first-layer filters and positive-class Grad-CAM overlays.

```mermaid
flowchart TD
    A["150 × 150 × 1 input"] --> B["Random rotation and zoom during training"]
    B --> C["Conv 16 → BatchNorm → ReLU → MaxPool"]
    C --> D["Conv 32 → BatchNorm → ReLU → MaxPool"]
    D --> E["Conv 64 → BatchNorm → ReLU → MaxPool"]
    E --> F["Global average pooling"]
    F --> G["Dense 64, ReLU"]
    G --> H["Dropout 0.4"]
    H --> I["Dense 1, sigmoid"]
```

The model uses Adam and binary cross-entropy. Early stopping, a best-validation-loss checkpoint and learning-rate reduction are enabled. Augmentation layers are inactive during validation and inference.

## Installation

Use Python 3.11 or 3.12 in a virtual environment. CPU execution is supported. From the repository root on Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python` in the commands below. TensorFlow installation depends on platform and Python version.

## Run locally

The examples use `python` from an activated environment. Alternatively, replace it with the virtual environment's Python executable.

```powershell
python main.py explore --out outputs/exploration
python main.py train --out models/run_01 --epochs 20 --batch-size 32
python main.py evaluate --model models/run_01/best.keras --out outputs/evaluation_01
python main.py interpret --model models/run_01/best.keras --out outputs/interpretation_01 --index 0
python -m unittest discover -s tests -v
```

Choose a new output directory for each run. Training saves the best checkpoint, history JSON and accuracy/loss plots in the run directory. Evaluation writes metrics JSON, a confusion matrix and an ROC plot. The classification report is included in the JSON. Interpretation uses the selected test image and saves a heatmap, overlay, feature maps and filters.

To specify a dataset location

```powershell
python main.py --data "path/to/chest_xray" explore --out outputs/exploration_02
```

## Google Colab

Upload the repository or clone your own GitHub repository, then change into its root with `%cd`. Install dependencies with `%pip install -r requirements.txt`. Mount Google Drive or upload the extracted dataset. Use the same commands in a notebook with a leading `!` and pass the mounted path with `--data`. A GPU runtime is optional. The three notebooks provide guided exploration, preprocessing and training.

## Results

The [Colab experiment](https://colab.research.google.com/drive/1_mztGo1BfFIt9HGv-uFK74Q6rJZzwKNq) trained for 9 epochs with early stopping. Epoch 4 had the lowest validation loss and supplied the selected checkpoint. The following held-out results use the fixed 0.5 threshold and PNEUMONIA as the positive class.

| Test accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| 0.6506 | 0.6419 | 0.9974 | 0.7811 | 0.8322 |

The test confusion matrix was TN 17, FP 217, FN 1, TP 389. The high recall came with many false positives. The Colab notebook generated the checkpoint, plots, classification report and metrics in its run directory and includes a ZIP download cell. Colab runtime files are temporary.

### Visualizations

- Confusion matrix and ROC curve — generated in the evaluation output directory.
- Training accuracy and loss — generated in the model run directory.
- Grad-CAM, feature maps and filters — generated in the interpretation output directory.

## Local verification

The dataset inspection and exploration commands completed successfully. All 5,856 supported images decoded and resized to 150 × 150, and the SHA-256 audit found zero byte-identical files across splits. The data-loading unit tests passed. The two local TensorFlow tests failed at import because Windows Application Control blocked native DLLs. Training, evaluation and visualization completed in Colab.

## Interpretation and limitations

PNEUMONIA is the positive class. Recall measures the fraction of pneumonia images detected. False negatives are pneumonia images classified as normal, so recall deserves attention alongside precision and the confusion matrix. The default decision threshold is 0.5. Any threshold tuning should use validation data only.

The training set is imbalanced and the validation set contains only 16 images, making model selection noisy. The data may reflect pediatric patients, acquisition practices, labeling errors and institution-specific artifacts. Exact file hashing detects byte-identical cross-split files but cannot establish patient independence or detect all near-duplicates. Preserve the published splits and investigate patient identifiers before making stronger generalization claims.

Feature maps show intermediate activations and filters show learned kernels. Grad-CAM highlights regions associated with the positive-class score for the chosen layer. It is coarse and can highlight artifacts. It does not establish correct medical reasoning or causality.

## Future improvements

Use larger patient-separated validation cohorts, external-site evaluation, calibration analysis and systematic error review. Consider class weighting using training data and validation-only comparisons. Clinical use would require independent clinical validation and appropriate oversight.
