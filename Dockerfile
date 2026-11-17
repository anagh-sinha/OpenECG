FROM python:3.12-slim

# Spaces runs the container as user 1000
RUN useradd -m -u 1000 user
ENV PATH="/home/user/.local/bin:$PATH" \
    OPENECG_NO_VLM=1 \
    HF_HOME=/home/user/.cache/hf
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
USER user
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user openecg ./openecg
COPY --chown=user static ./static

EXPOSE 7860
CMD ["uvicorn", "openecg.app:app", "--host", "0.0.0.0", "--port", "7860"]
