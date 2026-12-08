ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/expert-relay
COPY expertrelay expertrelay
COPY examples examples
RUN python -c "import sys; assert sys.version_info[:3] == (3, 11, 2), sys.version" \
    && python -m compileall -q expertrelay examples
USER 65534:65534
RUN python -B -m examples.verify weights receipts > /dev/null
CMD ["python", "-B", "-m", "examples.verify"]
