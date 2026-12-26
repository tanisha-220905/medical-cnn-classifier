# Prototype verification

## Local checks

- Four inference helper unit tests passed.
- Python compilation passed for app.py, src and tests.
- Streamlit AppTest started the interface with zero exceptions and displayed
  the missing-checkpoint message.
- The local Windows TensorFlow import was blocked by Application Control.
  A full local prediction could not be verified on this machine.

## Colab checkpoint check

The [completed Colab notebook](https://colab.research.google.com/drive/1_mztGo1BfFIt9HGv-uFK74Q6rJZzwKNq)
ran the prototype inference helper against the trained checkpoint and one
training image. It loaded successfully and returned a sigmoid score of 0.590442
for input shape (1, 150, 150, 1). This is a smoke test of the prediction path,
not an additional test-set performance measurement.

## Run the interface

Follow PROTOTYPE.md to place the checkpoint at models/best.keras and start
Streamlit in an environment where TensorFlow works. The checkpoint is excluded
from the repository and must be downloaded separately from Colab.
