# Build from the repository root with -f env_service/environments/bfcl/Dockerfile.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git gcc python3-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /muse
COPY env_service/ ./env_service/
ARG BFCL_REV=main
RUN git clone https://github.com/ShishirPatil/gorilla.git /opt/gorilla && \
    git -C /opt/gorilla checkout "$BFCL_REV" && \
    pip install /opt/gorilla/berkeley-function-call-leaderboard && \
    pip install -r env_service/environments/bfcl/requirements.txt
RUN mkdir -p env_service/environments/bfcl/bfcl_eval && \
    cp -R /opt/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/. env_service/environments/bfcl/bfcl_eval/
WORKDIR /muse/env_service/environments/bfcl
RUN python bfcl_dataprocess.py && git -C /opt/gorilla rev-parse HEAD > bfcl_data/upstream_revision.txt
WORKDIR /muse
ENV PYTHONPATH=/muse
EXPOSE 8134
CMD ["bash", "env_service/launch_script/bfcl.sh"]
