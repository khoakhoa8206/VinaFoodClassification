"""Command line: ``vinafood predict | demo | train``."""

import argparse
from pathlib import Path

from .model import DEFAULT_MODEL


def predict(args: argparse.Namespace) -> None:
    from PIL import Image

    from .predict import DishClassifier

    classifier = DishClassifier(args.model)
    for path in args.images:
        with Image.open(path) as img:
            result = classifier(img, top=args.top)
        print(f"{path}{'' if result.confident else '  (not sure)'}")
        for name_vi, name_en, p in result.dishes:
            print(f"  {p:6.1%}  {name_vi} ({name_en})")


def demo(args: argparse.Namespace) -> None:
    from .app import launch

    launch(args.model, args.data, share=args.share)


def train(args: argparse.Namespace) -> None:
    from .data import EMBEDDINGS, HANDCRAFTED, download_data, load_data
    from .experiments import run_study

    features = EMBEDDINGS + (HANDCRAFTED if args.extra else ())
    root = args.features or download_data(args.data, features, images=args.baselines)
    run_study(
        load_data(root, features),
        args.output,
        args.output / "vinafood.npz",
        baselines=args.baselines,
        extra=args.extra,
        zero_shot=args.zero_shot,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="vinafood", description="Vietnamese dish recognition")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("predict", help="classify photos")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--top", type=int, default=5, help="number of dishes to list")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.set_defaults(run=predict)

    p = commands.add_parser("demo", help="open the web demo")
    p.add_argument("--share", action="store_true", help="create a temporary public link")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--data", type=Path, default=Path("data"), help="download folder of the training embeddings")
    p.set_defaults(run=demo)

    p = commands.add_parser("train", help="run the experiments and train the final model")
    p.add_argument("--data", type=Path, default=Path("data"), help="download folder")
    p.add_argument("--features", type=Path, help="use an existing folder of feature files, skip the download")
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--baselines", action="store_true", help="add the CNN and ImageNet networks (GPU, 7 GB images)")
    p.add_argument("--extra", action="store_true", help="add the handcrafted feature and fusion experiments")
    p.add_argument("--zero-shot", action="store_true", help="add the zero-shot evaluation (6 GB of weights)")
    p.set_defaults(run=train)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
