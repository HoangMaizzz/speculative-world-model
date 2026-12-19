# Image for the GB10 (DGX Spark, aarch64, sm_121) run. Base: an NGC PyTorch image that supports GB10.
# Two virtual environments on top of the image's torch (no torch reinstall):
#   /opt/swm    the method and all baselines (transformers 4.53.3, same pins as the Kaggle runs)
#   /opt/eagle  official EAGLE-3 code (SafeAILab/EAGLE @ cb7e0841, transformers 4.53.1)
ARG BASE=nvcr.io/nvidia/pytorch:26.01-py3
FROM ${BASE}
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
COPY requirements-gb10.txt /tmp/requirements-gb10.txt
RUN python -m venv --system-site-packages /opt/swm \
 && /opt/swm/bin/pip install -r /tmp/requirements-gb10.txt nanobind==2.9.2 cmake==3.31.6 ninja==1.11.1.4 threadpoolctl \
 && /opt/swm/bin/python -c "import torch, transformers; print('swm venv', torch.__version__, transformers.__version__)"
RUN python -m venv --system-site-packages /opt/eagle \
 && /opt/eagle/bin/pip install transformers==4.53.1 accelerate==1.10.1 safetensors huggingface_hub sentencepiece protobuf tokenizers \
 && /opt/eagle/bin/python -c "import torch, transformers; print('eagle venv', torch.__version__, transformers.__version__)"
RUN git init -q /opt/eagle-src \
 && git -C /opt/eagle-src fetch --depth 1 https://github.com/SafeAILab/EAGLE.git cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b \
 && git -C /opt/eagle-src checkout --detach -q FETCH_HEAD \
 && echo cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b > /opt/eagle-src/COMMIT
ENV PATH=/opt/swm/bin:$PATH
WORKDIR /work
