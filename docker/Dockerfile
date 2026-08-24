ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.04-py3
FROM ${BASE_IMAGE}

ARG UV_VERSION=0.6.2
WORKDIR /workspace/libreyolo-bench

COPY . .

RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}" \
    && uv pip install --system "libreyolo==1.5.0" "psutil>=5.9,<8" "pyyaml>=6,<7" \
    && uv pip install --system --no-deps .

ENTRYPOINT ["lybench"]
CMD ["doctor", "--device", "cuda"]
