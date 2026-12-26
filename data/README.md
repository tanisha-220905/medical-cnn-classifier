# Dataset placement

Place the extracted Chest X-Ray Images (Pneumonia) dataset here as `data/chest_xray/`.

```text
data/chest_xray/
  train/NORMAL/     train/PNEUMONIA/
  val/NORMAL/       val/PNEUMONIA/
  test/NORMAL/      test/PNEUMONIA/
```

The local workspace already contains a sibling `chest_xray/` directory one level above the repository. The default configuration uses that directory when present. To select a different location, pass `--data PATH` before the command. In Colab, upload or mount the extracted dataset and pass its path.

Source and attribution are in the main README. Dataset files are excluded from Git.
