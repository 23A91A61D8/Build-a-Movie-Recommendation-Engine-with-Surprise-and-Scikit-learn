FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p output

CMD ["sh","-c","python src/data_preprocessing.py && python src/models.py && python src/evaluate.py && python src/cold_start.py && uvicorn src.api:app --host 0.0.0.0 --port 8000"]