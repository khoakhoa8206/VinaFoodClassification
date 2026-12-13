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

    launch(args.model, share=args.share)


def train(args: argparse.Namespace) -> None:
    from .data import download_data, load_data
    from .experiments import run_study

    root = args.features or download_data(args.data, images=args.baselines)
    run_study(
        load_data(root),
        args.output,
        args.output / "vinafood.npz",
        baselines=args.baselines,
        zero_shot=args.zero_shot,
        tune=args.tune,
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
    p.set_defaults(run=demo)

    p = commands.add_parser("train", help="run the experiments and train the final model")
    p.add_argument("--data", type=Path, default=Path("data"), help="download folder")
    p.add_argument("--features", type=Path, help="use an existing folder of feature files, skip the download")
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--tune", action="store_true", help="grid-search the final MLP")
    p.add_argument("--zero-shot", action="store_true", help="add the zero-shot evaluation")
    p.add_argument("--baselines", action="store_true", help="add CNN and ImageNet baselines (GPU, 7 GB images)")
    p.set_defaults(run=train)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
