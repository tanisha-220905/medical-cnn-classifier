"""Run from the repository root: python main.py --help."""
import argparse
from pathlib import Path

from src.config import default_data_dir
from src.data_loader import scan_dataset, distribution, cross_split_duplicates


def explore(data_dir, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from src.config import CLASSES
    from src.preprocessing import read_image
    records = scan_dataset(data_dir)
    counts = distribution(records)
    print(counts)
    duplicates = cross_split_duplicates(records)
    print(f"Cross-split byte-identical pairs: {len(duplicates)}")
    for pair in duplicates[:5]:
        print(pair)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    counts.to_csv(output_dir / "distribution.csv")
    fig, ax = plt.subplots()
    sns.heatmap(counts, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Image counts by split")
    fig.tight_layout()
    fig.savefig(output_dir / "distribution.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7, 4))
    for label, ax in enumerate(axes):
        record = next(r for r in records if r["split"] == "train" and r["label"] == label)
        ax.imshow(read_image(record["path"])[..., 0], cmap="gray")
        ax.set_title(CLASSES[label])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "samples.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_data_dir(),
                        help="Directory containing train, val and test")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("explore")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p = sub.add_parser("evaluate")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p = sub.add_parser("interpret")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.command == "explore":
        explore(args.data, args.out)
    elif args.command == "train":
        from src.train import train
        print(train(args.data, args.out, args.epochs, args.batch_size))
    elif args.command == "evaluate":
        from src.evaluate import evaluate
        print(evaluate(args.data, args.model, args.out, args.batch_size))
    else:
        from src.gradcam import visualize
        visualize(args.data, args.model, args.out, args.index)


if __name__ == "__main__":
    main()
