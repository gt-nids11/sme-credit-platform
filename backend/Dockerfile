FROM python:3.10-slim

WORKDIR /app

# Copy requirements mapping
COPY requirements.txt .

# Install dependencies (system dependencies for TF, Postgres, compiling)
RUN apt-get update && apt-get install -y build-essential libpq-dev \
    && pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
