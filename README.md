---
title: OpenECG
emoji: 🫀
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# OpenECG
Upload a phone photo of an ECG and get measurements and a written interpretation.
**Decision support only, not a diagnosis.** Uploaded images are processed in memory and not stored.

Pipeline: photo clean-up -> digitize -> measure (HR, PR, QRS, QT) -> classifier -> report writer.
