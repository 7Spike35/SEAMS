# syntax=docker/dockerfile:1.7
ARG TASK_IMAGE
ARG RUNTIME_SEED_IMAGE=seams-runtime:local
FROM ${RUNTIME_SEED_IMAGE} AS runtime
FROM ${TASK_IMAGE}
USER root
COPY --from=runtime /usr/local/bin/uv /usr/local/bin/uv
COPY --from=runtime /root/.local/share/uv/python /root/.local/share/uv/python
COPY --from=runtime /opt/nexau-venv /opt/nexau-venv
RUN /opt/nexau-venv/bin/python -c "import nexau" \
    && test -x /opt/nexau-venv/bin/nexau-harbor
ENV PATH="/opt/nexau-venv/bin:${PATH}"
