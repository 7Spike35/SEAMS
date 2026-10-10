FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git curl build-essential ca-certificates tmux \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.9.5
ARG NEXAU_PYTHON=3.13.5
ENV UV_PYTHON_INSTALL_DIR=/root/.local/share/uv/python
RUN uv python install ${NEXAU_PYTHON} \
    && uv venv /opt/nexau-venv --python ${NEXAU_PYTHON}
RUN uv pip install --python /opt/nexau-venv/bin/python \
    "ag-ui-protocol==0.1.19" "sqlalchemy[asyncio]>=2.0" \
    "nexau @ git+https://github.com/nex-agi/NexAU.git@35ee1861546db3cb280a6e17e38a74060d7c96c3" \
    "nexau-harbor @ git+https://github.com/Curry09/NexAU-harbor.git@981704263b98560071b1f7219d20dfdc64b98dba"
ENV PATH="/opt/nexau-venv/bin:$PATH"
RUN test -x /opt/nexau-venv/bin/nexau-harbor
