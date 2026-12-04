# 학습 trainer 이미지 = 학습 환경 + devoops_ckpt 라이브러리. train.py는 사용자가 제출 때 올리고, ckpt-init이 /data/code/train.py로 넣는다.
# 빌드 context는 trainer/
#   docker build -t ghcr.io/devoops-team/trainer trainer/
# torch 2.5.1 · CUDA 12.4 (g4dn T4). transformers는 고정 버전.
# 4.48.3 (GPU-191): ModernBERT가 4.48부터 들어 있다. 4.48은 tokenizers 0.21대를 요구해 둘을 같이 올린다 (그 전 4.46.3 · 0.20.3)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN pip install "transformers==4.48.3" "safetensors==0.4.5" "sentencepiece==0.2.0" "tokenizers==0.21.0" \
    "prometheus_client==0.21.1"
# QLoRA (GPU-160): 4bit NF4 로딩(bitsandbytes, quant_storage로 FSDP 샤딩) · LoRA 어댑터(peft) · device_map 로딩(accelerate).
# 셋 다 torch 2.5.1 · transformers 4.46.3과 같은 시기 버전으로 고정(4.48.3으로 올린 뒤에도 그대로: peft 0.13.2는 transformers 상한이 없다).
# 기존 train.py(Full · fit())는 이 패키지를 안 쓴다
RUN pip install "bitsandbytes==0.45.0" "peft==0.13.2" "accelerate==1.1.1"
# GPU-337: YOLO26 detection preset. torchvision matches torch 2.5.1.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install "ultralytics==8.4.226" "torchvision==0.20.1" "numpy==1.26.4" "opencv-python==4.11.0.86"
# devoops_ckpt가 rank마다 :8000/metrics로 학습 지표를 연다 (GPU-96, Monitoring docs/training-metrics.md)
EXPOSE 8000

WORKDIR /opt/train
# 사용자 train.py(/data/code/train.py)가 `import devoops_ckpt`로 쓰는 시스템 라이브러리 (GPU-209).
# 재개 · 저장 규약 · 진행률 · 지표 · 펜싱 STOP · 마지막 승인 대기 · 실패 기록. torch는 쓸 때만 불러온다
COPY devoops_ckpt.py /opt/train/devoops_ckpt.py
ENV PYTHONPATH=/opt/train

# ckpt-agent 이미지(Data checkpoint/)와 같은 UID: /ckpt를 함께 쓴다. JobSet Pod securityContext도 1000
RUN useradd --uid 1000 --create-home trainer
USER 1000
ENV HOME=/home/trainer
