# Words Before Default - Hugging Face Docker Space (free CPU basic tier).
# One container runs the FastAPI service (internal, port 8000) and the Streamlit reviewer console (7860).
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONPATH=/home/user/app/src:/home/user/app \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    WBD_REVIEW_LOG=/tmp/wbd_review_log.jsonl
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt
# public sentence-embedding model used by two Reg F classifiers: fetch at build time, not on first request
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY --chown=user . .
EXPOSE 7860
CMD ["bash", "start.sh"]
