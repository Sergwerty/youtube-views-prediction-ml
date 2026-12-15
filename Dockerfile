# YouTube Views Predictor: one image with the React site and the FastAPI backend.
#   docker build -t views-predictor .
#   docker run -p 8000:8000 views-predictor

# ---- 1. build the frontend
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci
COPY webapp/frontend/ ./
RUN npm run build

# ---- 2. Python runtime
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app
COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt
# only the data files the site reads
COPY data/youtube_train.csv data/youtube_validation.csv data/youtube_test.csv data/youtube_features.csv \
     data/youtube_raw.csv data/regression_results.csv data/classification_results.csv data/final_test_results.csv \
     data/robustness_results.csv data/youtube_test_predictions.csv data/
COPY webapp/__init__.py webapp/__main__.py webapp/
COPY webapp/backend webapp/backend
COPY webapp/models webapp/models
COPY webapp/scripts webapp/scripts
COPY --from=frontend /frontend/dist webapp/frontend/dist
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn webapp.backend.main:app --host 0.0.0.0 --port ${PORT}"]
