ARG PYTHON_IMAGE=python:3.11.2-slim-bullseye
FROM ${PYTHON_IMAGE}
WORKDIR /app
COPY residueprism/ /app/residueprism/
RUN python -m compileall -q residueprism
CMD ["python", "-B", "-m", "residueprism", "all"]
