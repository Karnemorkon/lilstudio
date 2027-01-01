# syntax=docker/dockerfile:1
# LilStudio: Rust-only TTS server (без Python, Node, клонування голосу).
# ONNX Runtime 1.16.0 відповідає `ort = v1.16.3` у Cargo.toml.

FROM rust:1-bookworm AS builder

ARG ORT_VERSION=1.16.0
WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl cmake g++ make \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/ort.tgz \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    && tar -xzf /tmp/ort.tgz -C /opt \
    && mv "/opt/onnxruntime-linux-x64-${ORT_VERSION}" /opt/ort \
    && rm /tmp/ort.tgz

ENV ORT_STRATEGY=system \
    ORT_LIB_LOCATION=/opt/ort/lib \
    LD_LIBRARY_PATH=/opt/ort/lib

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY README.md THIRD_PARTY_LICENSES.md ./
RUN cargo build --release -p lilstudio-server --bin lilstudio-server

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data/models /data/config

COPY --from=builder /opt/ort/lib/ /opt/ort/lib/
COPY --from=builder /build/target/release/lilstudio-server /usr/local/bin/lilstudio-server

ENV LD_LIBRARY_PATH=/opt/ort/lib \
    LILSTUDIO_HTTP_ADDR=0.0.0.0:8010 \
    LILSTUDIO_MODELS_DIR=/data/models \
    LILSTUDIO_THREADS=4 \
    RUST_LOG=lilstudio_server=info

EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["bash", "-c", "addr=\"${LILSTUDIO_HTTP_ADDR:-0.0.0.0:8010}\"; port=\"${addr##*:}\"; exec 3<>/dev/tcp/127.0.0.1/$port && printf 'GET /healthz HTTP/1.0\\r\\n\\r\\n' >&3 && head -n1 <&3 | grep -q '200'"]

ENTRYPOINT ["/usr/local/bin/lilstudio-server"]
