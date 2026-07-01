FROM --platform=linux/arm64 python:3.11-slim-bookworm

RUN pip install uv --no-cache-dir

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --no-cache -r requirements.txt

RUN pip install --no-cache-dir "aws-opentelemetry-distro>=0.11.0"

COPY src/ ./src/
COPY pyproject.toml .

ENV OTEL_SERVICE_NAME=weekend_planner_agent
ENV OTEL_TRACES_EXPORTER=otlp
ENV OTEL_METRICS_EXPORTER=otlp
ENV OTEL_PYTHON_DISTRO=aws_distro
ENV OTEL_PYTHON_CONFIGURATOR=aws_configurator
ENV OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
ENV OTEL_TRACES_SAMPLER=always_on
ENV OTEL_RESOURCE_ATTRIBUTES=service.namespace=AgentCore,service.version=1.0
ENV AGENT_OBSERVABILITY_ENABLED=true

EXPOSE 8080

CMD ["opentelemetry-instrument", "python", "src/weekend_planner/agent.py"]
