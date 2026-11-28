FROM python:3.12-slim

WORKDIR /app

# Installation des dépendances système minimales et Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code et de la configuration
COPY config.yaml .
COPY src/ ./src/

EXPOSE 8000

# Démarrage de l'API FastAPI
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8007"]