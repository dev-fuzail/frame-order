FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY solve.py ./
CMD ["python", "solve.py", "/frames"]
