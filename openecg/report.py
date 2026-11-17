"""Stage 5: vision-language model writes the report from image + measurements + classifier output."""
import os
from PIL import Image

MODEL_ID = os.environ.get("OPENECG_VLM", "Qwen/Qwen2-VL-7B-Instruct")  # swap for ECG-R1 / PULSE once wired
_proc = _model = None

PROMPT = """You are an expert cardiologist reviewing a 12-lead ECG image.
Verified automatic measurements (trust these over your visual estimate): {meas}
Automatic classifier suggestions (probabilities): {cls}
Write a structured report with exactly these headings: Rhythm, Rate, Intervals, Axis/Morphology, Findings, Impression, Urgency (routine / soon / emergency).
Only state what you can support; say 'cannot assess' when unsure. Finish with: 'Decision support only, not a diagnosis.'"""


def _load():
    global _proc, _model
    if _model is None:
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        _proc = AutoProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto")


def write_report(img, meas_text: str, cls) -> str:
    if os.environ.get("OPENECG_NO_VLM"):  # default in Docker: no GPU on free tier
        return "(VLM disabled) Measurements: " + meas_text
    _load()
    cls_txt = ", ".join(f"{n} {p:.2f}" for n, p in cls) or "none available"
    msgs = [{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": PROMPT.format(meas=meas_text, cls=cls_txt)}]}]
    text = _proc.apply_chat_template(msgs, add_generation_prompt=True)
    inp = _proc(text=[text], images=[Image.fromarray(img)], return_tensors="pt").to(_model.device)
    out = _model.generate(**inp, max_new_tokens=600, do_sample=False)
    return _proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
