"""Hugging Face Space entry point (Gradio). Upload or photograph an ECG -> report."""
import os
os.environ.setdefault("OPENECG_NO_VLM", "1")   # free CPU tier has no GPU for the vision model
import gradio as gr
from openecg import pipeline

try:
    import spaces
    gpu = spaces.GPU(duration=120)       # ask ZeroGPU for a GPU slot only while analysing
except ImportError:
    def gpu(fn): return fn

DISCLAIMER = "Decision support only, not a diagnosis. Images are processed in memory and not stored."


@gpu
def run(image_path):
    if not image_path:
        return "Please upload or take a photo of an ECG.", {}, []
    with open(image_path, "rb") as f:
        res = pipeline.analyze(f.read())
    cls = [[n, round(p, 3)] for n, p in res["classifier"]]
    return res["report"], res["measurements"], cls


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="filepath", sources=["upload", "webcam"], label="ECG photo"),
    outputs=[gr.Textbox(label="Interpretation", lines=10),
             gr.JSON(label="Measurements"),
             gr.Dataframe(headers=["Finding", "Probability"], label="Classifier")],
    title="OpenECG",
    description="Upload a phone photo of an ECG. " + DISCLAIMER,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
