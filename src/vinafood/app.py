"""Gradio web demo."""

from pathlib import Path

import gradio as gr
from PIL import Image

from .predict import DishClassifier


def launch(model_path: Path, share: bool = False) -> None:
    classifier = DishClassifier(model_path)

    def recognize(img: Image.Image | None):
        if img is None:
            return "", None
        result = classifier(img)
        name_vi, name_en, confidence = result.dishes[0]
        title = f"## {name_vi}\n{name_en}, {confidence:.0%} confidence"
        if not result.confident:
            title = f"## Not sure\nClosest match: {name_vi} ({name_en})"
        return title, {f"{vi} ({en})": p for vi, en, p in result.dishes}

    with gr.Blocks(title="VinaFood") as demo:
        gr.Markdown("# Vietnamese dish recognition\nUpload a photo to identify one of 103 dishes.")
        with gr.Row():
            photo = gr.Image(type="pil", label="Photo", height=420)
            with gr.Column():
                title = gr.Markdown()
                top5 = gr.Label(num_top_classes=5, label="Top 5", show_heading=False)
        photo.change(recognize, photo, [title, top5])
    demo.launch(share=share, theme=gr.themes.Soft(primary_hue="blue"))
