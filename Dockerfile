FROM python:3.11-slim
RUN useradd -m -u 1000 fluser
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://pytorch.org && pip install --no-cache-dir -r requirements.txt
COPY data/ data/
COPY src/ src/
RUN mkdir -p models && chown -R fluser:fluser /app
USER fluser
EXPOSE 8443
CMD ["python", "src/server.py"]
