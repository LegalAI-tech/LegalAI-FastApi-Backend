FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV NLTK_DATA /app/nltk_data
ENV ARGOS_HOME /app/argos_translate
ENV HOME=/tmp

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip -r requirements.txt

RUN python -m nltk.downloader -d /app/nltk_data punkt stopwords

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]