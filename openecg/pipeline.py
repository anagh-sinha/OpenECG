from . import preprocess, digitize, measure, classify, report


def analyze(image_bytes: bytes) -> dict:
    img = preprocess.flatten(preprocess.load_image(image_bytes))
    d = digitize.digitize(img)
    m = measure.measure(d)
    cls = classify.classify(d)
    text = report.write_report(img, m.as_text(), cls)
    return {"measurements": m.__dict__, "digitizer_quality": d.quality,
            "digitizer_notes": d.notes, "classifier": cls, "report": text}
