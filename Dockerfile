FROM python:3.12-slim

WORKDIR /app

# Устанавливаем только зависимости, нужные веб-серверу (без GUI-библиотек Qt)
RUN pip install --no-cache-dir \
    fastapi==0.115.5 \
    "uvicorn[standard]==0.32.1" \
    jinja2==3.1.4 \
    python-multipart==0.0.17 \
    python-dotenv==1.0.1 \
    SQLAlchemy==2.0.36 \
    psycopg2-binary==2.9.10 \
    scikit-learn==1.5.2 \
    numpy==2.1.3

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "src.web_app:app", "--host", "0.0.0.0", "--port", "8000"]