# Prototype verification

## Verified behavior

- Four inference helper unit tests passed.
- Python compilation passed for app.py, src and tests.
- Streamlit AppTest started the interface with zero exceptions and displayed
  the missing-checkpoint message.
- The prototype inference helper loaded the trained checkpoint in Colab and
  returned a sigmoid score of 0.590442 for one training image with input shape
  (1, 150, 150, 1). This was a smoke test of the prediction path.

## Scope

The local interface startup was verified. Full local inference requires a
working TensorFlow installation and a checkpoint. The checkpoint is excluded
from Git and can be generated using the [Colab notebook](https://colab.research.google.com/github/tanisha-220905/medical-cnn-classifier/blob/main/Pneumonia_CNN_Colab.ipynb).

See [PROTOTYPE.md](PROTOTYPE.md) for setup. The application is educational and
has no clinical validation.
