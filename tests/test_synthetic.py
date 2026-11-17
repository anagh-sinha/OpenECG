import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["OPENECG_NO_VLM"] = "1"
from openecg import preprocess, digitize, measure
img = preprocess.load_image(sys.argv[1])
d = digitize.digitize(img)
print("digitizer:", d.signal.shape, d.quality, d.notes)
m = measure.measure(d)
print(m.as_text(), m.notes)
assert m.hr_bpm and abs(m.hr_bpm - 72) < 5, f"HR off: {m.hr_bpm}"
print("PASS: HR recovered within 5 bpm of truth (72)")
