# docker build -t ddl-capstone .
# docker run --rm --shm-size=2g -v "$PWD/data:/app/data" -v "$PWD/out:/app/results" ddl-capstone
# (run get_data.sh first; without data/ the code uses synthetic images, and accuracy is meaningless)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY src ./src
COPY bench ./bench
COPY tests ./tests
CMD ["bash", "-c", "bash bench/run_all.sh && python bench/plots.py"]
