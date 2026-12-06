---
title: OpenECG
emoji: 🫀
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# OpenECG: spotting hidden heart-muscle disease from a phone photo of an ECG

**Can a photograph of ECG paper, read by free models, provide a plain-language estimate of cardiomyopathy risk?**

Anagh Sinha 

> Research prototype, not a medical device. It never replaces a doctor.

## 1. Why it matters

**~70%** of sudden cardiac deaths happen in people that today's screening rule (weak pumping on heart ultrasound) does not flag [1].

- **Cardiomyopathy** means a weak or thickened heart muscle. It is often silent until heart failure or sudden death, and it is confirmed by heart ultrasound (echo), which many people never get.
- An **ECG** (the heart's electrical trace, 10 s, seen from 12 angles called leads) is cheap and everywhere, but it often exists only as paper or a phone photo.

## 2. What I add

- **A free pipeline:** photo → upright → foundation-model reading → cardiomyopathy risk → explanation in the patient's language.
- **A small adapter** that teaches a frozen ECG foundation model to spot weak or thick heart muscle, trained on 72,475 ECGs with a matching echo.
- **A DINOv2 photo parser** that finds the orientation, the page type, each lead and the trace.

## 3. How it works

![OpenECG architecture](docs/architecture.png)

1. **Photo parser.** A frozen DINOv2 image model with small heads works out which way is up, the page type (3x4, 6x2 or strip), where each lead sits and where the trace runs.
2. **Path A: trace.** The pen line is turned back into a 12-lead signal, scaled by the grid. That signal goes into **ECGFounder** (frozen, pre-trained on 10.8 M ECGs). On top of it, a **residual adapter** trains only 4% of the weights.
3. **Path B: read directly.** A DINOv2 student reads the photo directly. It is taught by ECGFounder, which acts as the teacher.
4. **Risk facts.** Both paths produce probabilities for 12 echo findings (weak pumping, thick wall, valves) with confidence.
5. **Small language model.** Qwen2.5-7B (free, local) writes the explanation in plain words and the patient's language, then passes a safety check. It sees only the risk facts, never the photo or a name.

**Inside the residual adapter:** a learned weighted mix of the 7 layers of the frozen model goes through a small MLP. The residual connection keeps the input x and adds a small fix, giving 12 risks.

**Data**
- **EchoNext (Columbia):** 82,543 ECGs, each matched to a heart ultrasound, split by patient (72,475 train / 4,626 tune / 5,442 test).
- **PTB-XL:** 4,400 synthetic messy photos with exact answers.
- **Real phone photos:** 18, used for testing only.

## 4. Results

**AUROC** is how often a sick patient scores higher than a healthy one (0.5 = coin flip, 1.0 = perfect). Every result was tested once, on patients the model never saw.

**A. Does a 12-lead ECG reveal heart-muscle disease?**

![AUROC from the ECG signal](docs/fig_auroc_signal.png)

**B. It still works with fewer leads and paper layouts** (mean AUROC across 12 findings).

![Lead sets and page layouts](docs/fig_leads.png)

**C. Photo parser on 400 unseen synthetic photos.**

![DINOv2 vs ResNet-18 parser](docs/fig_parser.png)

**D. From a messy photo: what the parser sees, and the weak-pumping risk.**

| Photo in | Upright, leads found |
|---|---|
| ![photo in](docs/parser_in.png) | ![parser output](docs/parser_out.png) |

![Weak-pumping AUROC from photos](docs/fig_photo.png)

Panel D uses synthetic photos of 2,000 held-out patients. On 18 real phone photos (no echo available), the long axis was found in 18/18 and the photo was fully upright in 11/18. Real-photo risk needs validation before use.

## 5. What the patient sees

> **What the ECG Shows**
> The ECG shows some changes that might indicate problems with your heart. It suggests that your heart muscle might be thicker than normal and that your heart valves may not be working perfectly.
>
> **What it Might Mean**
> - There is a high chance (85%) that your heart is not pumping blood as well as it should.
> - There is also a high chance (65%) that your heart walls are thicker than they should be.

The explanation comes from a free local language model (Qwen2.5-7B). Automatic checks (right risk %, right language, nothing invented) passed for 8/9 texts: 3 cases × English, Hindi and Spanish. Emergency advice always comes first.

## 6. What I found

- **A plain ECG reveals weak pumping well:** AUROC 0.89 (95% CI 0.87–0.90), far above the machine's printed numbers (0.78).
- **Small adapter, same result:** training only 4% of the weights (the adapter) matched fine-tuning 44% of them.
- **Fewer leads still work:** lead and layout dropout keep one-lead strips useful (0.76 vs 0.72).
- **DINOv2 finds leads far better:** it beats a plain CNN at finding leads (0.90 vs 0.56).
- **Tracing loses the signal; reading the photo recovers it:** tracing the line from a photo loses the subtle wave shapes, and the risk falls to chance (0.50). Reading the photo directly, taught by the ECG model, recovers 0.79.

## 7. What I recommend

- **Read the photo directly:** estimate cardiomyopathy risk straight from the photo (Path B), taught by the ECG foundation model. Don't trace first.
- **Collect real data:** gather consented real photos with echo results to close the synthetic-to-real gap.
- **Abstain when unsure:** when a photo cannot be read, ask for a retake. Never replace a doctor.

## Repository layout

| Path | What it holds |
|---|---|
| `openecg/` | Pipeline modules: `founder.py` (frozen ECGFounder features), `adapter.py` (residual adapter), `cardio.py` (risk), `parser.py` (DINOv2 parser), `digitize_v2.py` (photo tracing), `slm.py` (language model) |
| `train/` | Synthetic photo renderer and parser training |
| `eval/` | EchoNext features, adapter and fine-tuning comparison, photo end-to-end, Path B, language-model checks |
| `reports/` | Saved results behind every number above (aggregate only) |
| `docs/` | Figures used in this README |

EchoNext data and weights derived from it are not included (PhysioNet restricted licence), and neither are the real photos. To re-run the experiments you need EchoNext access, the ECGFounder weights and a GPU.

## References and licences

[1] Holmström et al., *Communications Medicine*, 2024.

Models and data: ECGFounder (MIT), DINOv2 (Apache-2.0), Qwen2.5 (Apache-2.0), EchoNext (PhysioNet), PTB-XL (CC BY 4.0).
