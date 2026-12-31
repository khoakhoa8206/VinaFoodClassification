"""Gradio web demo."""

from pathlib import Path

import gradio as gr
from PIL import Image

from .data import TrainingGallery, download_data, load_data
from .predict import DishClassifier


def launch(model_path: Path, data_dir: Path, share: bool = False) -> None:
    classifier = DishClassifier(model_path)
    gallery = TrainingGallery(load_data(download_data(data_dir, ("siglip",)), ("siglip",)))

    def recognize(img: Image.Image | None):
        if img is None:
            return "", None, None
        result = classifier(img)
        name_vi, name_en, confidence = result.dishes[0]
        title = f"## {name_vi}\n{name_en}, {confidence:.0%} confidence"
        if not result.confident:
            title = f"## Not sure\nClosest match: {name_vi} ({name_en})"
        return title, {f"{vi} ({en})": p for vi, en, p in result.dishes}, result.embedding

    def similar(embedding):
        return None if embedding is None else gallery.nearest(embedding)

    with gr.Blocks(title="VinaFood") as demo:
        gr.Markdown("# Vietnamese dish recognition\nUpload a photo to identify one of 103 dishes.")
        embedding = gr.State()
        with gr.Row():
            photo = gr.Image(type="pil", label="Photo", height=420)
            with gr.Column():
                title = gr.Markdown()
                top5 = gr.Label(num_top_classes=5, label="Top 5", show_heading=False)
        photos = gr.Gallery(label="Most similar training photos", columns=5, height=230, object_fit="cover")
        # The photos load in a second step, so a slow connection never delays the answer.
        photo.change(recognize, photo, [title, top5, embedding]).success(similar, embedding, photos)
    demo.launch(share=share, theme=gr.themes.Soft(primary_hue="blue"))
