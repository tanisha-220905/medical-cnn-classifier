"""Build a standalone Colab notebook from the current project modules."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "Pneumonia_CNN_Colab.ipynb"


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def main():
    if DEST.exists():
        raise FileExistsError(f"Notebook already exists: {DEST}")
    modules = {str(p.relative_to(ROOT)).replace("\\", "/"): p.read_text(encoding="utf-8")
               for p in sorted((ROOT / "src").glob("*.py"))}
    modules["main.py"] = (ROOT / "main.py").read_text(encoding="utf-8")
    bootstrap = (
        "from pathlib import Path\n"
        "import os, sys\n"
        "project = Path('/content/medical_cnn')\n"
        "project.mkdir(parents=True, exist_ok=True)\n"
        f"source_files = {modules!r}\n"
        "for name, content in source_files.items():\n"
        "    path = project / name\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(content, encoding='utf-8')\n"
        "os.chdir(project)\n"
        "sys.path.insert(0, str(project))\n"
    )
    cells = [
        cell("markdown", "# Pneumonia detection with a custom CNN\nEducational only. This notebook downloads the public Chest X-Ray Images (Pneumonia) dataset into the temporary Colab runtime, trains a CNN from scratch, and evaluates the selected checkpoint. It does not upload local patient images. A GPU runtime is optional.\n"),
        cell("code", "%pip -q install kagglehub opencv-python-headless seaborn\n"),
        cell("code", bootstrap),
        cell("markdown", "## Load the public dataset\nThe original train, validation and test folders are preserved. Source: [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).\n"),
        cell("code", "import kagglehub\nfrom src.data_loader import scan_dataset, distribution, assert_no_cross_split_duplicates\nlocation = Path(kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'))\ncandidates = [p.parent for p in location.rglob('train') if p.is_dir() and all((p.parent / s / 'NORMAL').is_dir() and (p.parent / s / 'PNEUMONIA').is_dir() for s in ('train','val','test')) and '__MACOSX' not in p.parts]\nif not candidates:\n    raise FileNotFoundError(f'No split folders under {location}')\ndata = min(candidates, key=lambda p: (len(p.parts), str(p)))\nrecords = scan_dataset(data)\nprint(data)\nprint(distribution(records))\nassert_no_cross_split_duplicates(records)\n"),
        cell("markdown", "## Explore training images\nThe validation set is small. Keep the test set reserved for final evaluation.\n"),
        cell("code", "import matplotlib.pyplot as plt\nfrom src.preprocessing import read_image\nfrom src.config import CLASSES\nfig, axes = plt.subplots(1, 2, figsize=(7, 4))\nfor label, ax in enumerate(axes):\n    row = next(r for r in records if r['split'] == 'train' and r['label'] == label)\n    ax.imshow(read_image(row['path'])[..., 0], cmap='gray')\n    ax.set_title(CLASSES[label]); ax.axis('off')\nplt.show()\n"),
        cell("markdown", "## Build and train\nThree convolution blocks learn features. Global average pooling and a sigmoid output produce a pneumonia score. Augmentation applies only during training.\n"),
        cell("code", "import tensorflow as tf\nfrom src.model import build_model, set_seeds\nfrom src.train import train\nprint('TensorFlow:', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))\nset_seeds()\nbuild_model().summary()\n"),
        cell("code", "from datetime import datetime\nrun = project / 'models' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')\nbest = train(data, run, epochs=10, batch_size=32)\nprint('Best checkpoint:', best)\n"),
        cell("code", "from IPython.display import display, Image\nfor name in ('accuracy.png', 'loss.png'):\n    display(Image(filename=str(run / name)))\n"),
        cell("markdown", "## Final test evaluation\nEvaluate the checkpoint chosen by validation loss. Recall measures how many pneumonia cases were detected. False negatives are pneumonia cases predicted as normal.\n"),
        cell("code", "from src.evaluate import evaluate\nmetrics = evaluate(data, best, run / 'evaluation')\nprint({k: metrics[k] for k in ('accuracy','precision','recall','f1','auc')})\ndisplay(Image(filename=str(run / 'evaluation' / 'confusion_matrix.png')))\ndisplay(Image(filename=str(run / 'evaluation' / 'roc.png')))\n"),
        cell("markdown", "## Interpretability\nGrad-CAM highlights regions associated with the pneumonia score. It cannot establish that the model reasons correctly.\n"),
        cell("code", "from src.gradcam import visualize\nvisualize(data, best, run / 'interpretation', index=0)\nfor name in ('gradcam.png','feature_maps.png','filters.png'):\n    display(Image(filename=str(run / 'interpretation' / name)))\n"),
        cell("markdown", "## Save results\nColab storage is temporary. Download the checkpoint, metrics and plots as a ZIP using the cell below. The ZIP excludes the dataset. This project is educational and is not clinically validated.\n"),
        cell("code", "import shutil\nfrom google.colab import files\narchive = shutil.make_archive(str(project / 'cnn_results'), 'zip', root_dir=run)\nfiles.download(archive)\n"),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "colab": {"name": DEST.name}}, "nbformat": 4, "nbformat_minor": 4}
    DEST.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(DEST)


if __name__ == "__main__":
    main()
