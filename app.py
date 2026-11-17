"""Hugging Face Space entry point (Gradio). Upload or photograph an ECG -> report."""
import os
os.environ.setdefault("OPENECG_NO_VLM", "1")   # free CPU tier has no GPU for the vision model
import gradio as gr
from openecg import pipeline, facts as facts_mod, lang

CFG = facts_mod.load_config()

def gpu(fn):                              # default: no GPU slot, so no ZeroGPU quota is used
    return fn

try:
    import spaces                          # present on Hugging Face Spaces only
    # ZeroGPU refuses to start an app with no @spaces.GPU function. This probe is never
    # called, so it uses no quota; the real analysis below runs on CPU.
    @spaces.GPU(duration=10)
    def _gpu_probe():
        return "ok"
    if os.environ.get("OPENECG_USE_ZEROGPU"):   # turn on later, only for the vision model
        gpu = spaces.GPU(duration=30)
except ImportError:
    pass

DISCLAIMER = "Decision support only, not a diagnosis. Images are processed in memory and not stored."


@gpu
def run(image_path, language="en"):
    if not image_path:
        return "Please upload or take a photo of an ECG.", {}, ""
    with open(image_path, "rb") as f:
        res = pipeline.analyze(f.read(), language)
    return res["report"], res["facts"], f"Written by: {res['source']}"


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="filepath", sources=["upload", "webcam"], label="ECG photo"),
            gr.Dropdown(choices=lang.supported(CFG), value="en", label="Language / भाषा")],
    outputs=[gr.Textbox(label="Explanation", lines=26), gr.JSON(label="Facts sent to the language model"),
             gr.Textbox(label="Source")],
    title="OpenECG",
    description="Upload a phone photo of an ECG. " + DISCLAIMER,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(ssr_mode=False)            # skip the experimental Node.js server
