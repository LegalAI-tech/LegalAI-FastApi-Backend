FROM python:3.11

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV NLTK_DATA=/tmp/nltk_data
ENV ARGOS_HOME=/tmp/argos_translate
ENV HOME=/tmp

ENV HF_HOME=/tmp/hf_cache
ENV HUGGINGFACE_HUB_CACHE=/tmp/hf_cache
ENV TRANSFORMERS_CACHE=/tmp/hf_cache

COPY requirements.txt .

RUN apt-get update && apt-get install -y patchelf && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir fastapi && \
    pip install --no-cache-dir uvicorn[standard] && \
    pip install --no-cache-dir -r requirements.txt && \
    python -m nltk.downloader -d /tmp/nltk_data punkt stopwords && \
    find / -name "libctranslate2-*.so*" -exec patchelf --clear-execstack {} \; || true && \
    mkdir -p /tmp/hf_cache && chmod -R 777 /tmp/hf_cache

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
