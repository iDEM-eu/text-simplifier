FROM python:3.11-slim

WORKDIR /code

# Environment
ENV FLASK_APP=service/app.py \
    FLASK_RUN_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/code/src

# Install minimal OS deps (no sudo inside containers)
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*


# COPY src/starling/requirements.txt /tmp/requirements.txt

# keep it in service/ 
COPY service/requirements.txt /tmp/requirements.txt

# Install Python deps
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt

# Now copy the whole repo
COPY . .

EXPOSE 5001

CMD ["gunicorn", "-b", "0.0.0.0:5001", "--timeout", "300", "service.app:app"]
