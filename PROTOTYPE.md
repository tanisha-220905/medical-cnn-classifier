# Streamlit prototype

This educational interface runs the custom CNN on an uploaded image. It is not
clinically validated and must never be used for diagnosis or treatment.

## Get the checkpoint

Open the [Colab reproduction notebook](https://colab.research.google.com/github/tanisha-220905/medical-cnn-classifier/blob/main/Pneumonia_CNN_Colab.ipynb).
Run the notebook to train a checkpoint, then download the results ZIP from its final cell while the runtime still exists,
or use a previously downloaded ZIP. Extract `best.keras` into `models/best.keras`.
The checkpoint and dataset are deliberately excluded from Git.

If the Colab runtime has expired and you did not retain the ZIP, rerun the
notebook to create a new checkpoint. Results may differ.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment. From the project root on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux use `.venv/bin/python` in place of the Windows executable.
Open the local address printed by Streamlit. Upload a PNG or JPEG, then select
**Run CNN prediction**. The interface displays the class and sigmoid score.
Images are processed in the running app and are not saved by this code.

The local Windows machine previously blocked TensorFlow native DLL loading.
If that restriction still applies, the interface cannot load the model on
that machine. Use an approved TensorFlow runtime for predictions.

## How it works

`src/inference.py` decodes the image with OpenCV, resizes it to 150 × 150,
normalizes to [0,1] and adds batch and channel dimensions. The model is loaded
with Keras in inference mode. The class uses the same 0.5 threshold as the
evaluation. The score is not a calibrated clinical probability.

The Colab test run had 217 false positives and one false negative among
624 images. The small validation split and potential dataset bias limit
generalization. See the main README for the full results.
