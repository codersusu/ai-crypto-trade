FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY paper/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt
COPY --chown=10001:10001 paper/*.py paper/seed.json.gz /app/paper/
COPY --chown=10001:10001 paper/static/*.js paper/static/*.html paper/static/*.css paper/static/*.svg /app/paper/static/
USER 10001:10001
CMD ["python", "-m", "paper"]
