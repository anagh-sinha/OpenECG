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

# OpenECG
Upload a phone photo of an ECG and get measurements and a written interpretation.
**Decision support only, not a diagnosis.** Uploaded images are processed in memory and not stored.

Pipeline: photo clean-up -> digitize -> measure (HR, PR, QRS, QT) -> classifier -> report writer.
