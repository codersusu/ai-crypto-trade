FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NY8_HOME=/data/ny8 PORT=8080
COPY requirements.txt web-requirements.txt ./
RUN pip install --no-cache-dir -r web-requirements.txt && python -c "from zoneinfo import ZoneInfo; ZoneInfo('America/New_York')"
COPY *.py PROTOCOL.md freeze.json frozen.sha256 warmup.json.gz viewer.html refresh.html ./
COPY dashboard/index.html dashboard/app.js dashboard/stats.js dashboard/style.css ./dashboard/
RUN sha256sum -c frozen.sha256 && python -c "import launch"
CMD ["python", "-u", "launch.py"]
