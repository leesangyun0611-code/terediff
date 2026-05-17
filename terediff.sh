#!/usr/bin/env bash
set -euo pipefail

# Usage examples:
#   bash terediff.sh
#   INPUT_DIR=/path/to/images OUTPUT_DIR=./results STEPS=30 OCR_THRESHOLD=0.35 bash terediff.sh
#   GPU=1 PROMPT_STYLE=TAG CFG_SCALE=1.2 SEED=123 bash terediff.sh
#   ATTN_MODE=sdp CUDA_LAUNCH_BLOCKING=0 bash terediff.sh  # faster, if stable on your CUDA stack

# =========================
# User-editable settings
# 보라색으로 보이는 기본값은 여기서 직접 바꿔도 됩니다.
# 예: STEPS="${STEPS:-30}" 처럼 50 -> 30 변경 가능
# 또는 파일 수정 없이 `STEPS=30 bash terediff.sh`처럼 실행해도 됩니다.
# =========================

# Conda 가상환경 이름. 보통 그대로 두면 됩니다.
ENV_NAME="${ENV_NAME:-terediff}"

# 사용할 GPU 번호. GPU 0번/1번 중 선택.
GPU="${GPU:-1}"

# 안정 실행용 기본값. 빠르게 테스트하고 싶으면 ATTN_MODE=sdp, CUDA_LAUNCH_BLOCKING=0도 가능하지만
# 이 환경에서는 CUDA 에러가 났던 적이 있어서 기본값은 안정 모드로 둡니다.
ATTN_MODE="${ATTN_MODE:-vanilla}"
CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

# 입력/GT/출력 경로.
# input 폴더에는 저화질/입력 이미지를 넣고, GT 폴더에는 같은 파일명의 GT 이미지를 넣으면 됩니다.
INPUT_DIR="${INPUT_DIR:-./input_12}"
GT_DIR="${GT_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./output_12}"

# 핵심 하이퍼파라미터.
# PROMPT_STYLE: CAPTION 또는 TAG
# STEPS: diffusion sampling step 수. 클수록 느리지만 보통 더 정교함.
# CFG_SCALE: guidance 강도. 보통 0.8~1.5 사이부터 실험 추천.
# OCR_THRESHOLD: OCR/text detection threshold. 낮을수록 더 많이 잡고, 높을수록 확실한 글자만 잡음.
# SEED: 결과 재현용 랜덤 seed.
PROMPT_STYLE="${PROMPT_STYLE:-CAPTION}"
STEPS="${STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
OCR_THRESHOLD="${OCR_THRESHOLD:-0.5}"
SEED="${SEED:-25}"

# 고해상도 이미지용 tile inference.
# USE_TILING=auto: TILE_SIZE보다 큰 이미지만 tile로 처리합니다. 추천 기본값입니다.
# USE_TILING=1: 모든 이미지를 tile 모드로 처리합니다.
# USE_TILING=0: tile 모드를 끄고 이미지를 512x512로 resize해 처리한 뒤 원본 크기로 저장합니다.
USE_TILING="${USE_TILING:-auto}"
TILE_SIZE="${TILE_SIZE:-512}"
TILE_OVERLAP="${TILE_OVERLAP:-64}"

case "${USE_TILING}" in
  auto) TILING_MODE="auto" ;;
  1|on) TILING_MODE="on" ;;
  0|off) TILING_MODE="off" ;;
  *)
    echo "[error] USE_TILING must be auto, 1, 0, on, or off"
    exit 1
    ;;
esac

# GT_DIR가 있을 때 metric까지 계산하고 싶으면 1.
EVAL_METRICS="${EVAL_METRICS:-0}"

# weight가 이미 있으면 0으로 바꿔도 됩니다. 1이어도 이미 있으면 다시 받지 않습니다.
DOWNLOAD_WEIGHTS="${DOWNLOAD_WEIGHTS:-1}"

# =========================
# Advanced settings
# 아래는 보통 안 건드려도 됩니다.
# weight 파일 위치를 바꾸거나 다른 checkpoint를 쓸 때만 수정하세요.
# =========================

NUM_PROCESSES="${NUM_PROCESSES:-1}"
USE_ACCELERATE="${USE_ACCELERATE:-0}"

CONFIG="${CONFIG:-configs/val/val_terediff.yaml}"
CONFIG_TESTR="${CONFIG_TESTR:-testr/configs/TESTR/TESTR_R_50_Polygon.yaml}"

WEIGHTS_DIR="${WEIGHTS_DIR:-./weights}"
SD_PATH="${SD_PATH:-${WEIGHTS_DIR}/sd2.1-base-zsnr-laionaes5.ckpt}"
SWINIR_PATH="${SWINIR_PATH:-${WEIGHTS_DIR}/realesrgan_s4_swinir_100k.pth}"
DIFFBIR_CKPT="${DIFFBIR_CKPT:-${WEIGHTS_DIR}/DiffBIR_v2.1.pt}"
STAGE3_CKPT="${STAGE3_CKPT:-${WEIGHTS_DIR}/terediff_stage3.pt}"
TESTR_CKPT="${TESTR_CKPT:-}"

CUDA_HOME="${CUDA_HOME:-/home/mmai8k01/miniconda3/envs/${ENV_NAME}}"
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export ATTN_MODE
export CUDA_LAUNCH_BLOCKING

# Keep runtime extension/compiler lookups inside the TeReDiff conda env.
# This prevents shells activated in base conda from looking for missing compilers like
# /home/mmai8k01/miniconda3/bin/x86_64-conda-linux-gnu-g++.
if [[ -x "${CUDA_HOME}/bin/x86_64-conda-linux-gnu-gcc" && -x "${CUDA_HOME}/bin/x86_64-conda-linux-gnu-g++" ]]; then
  export CC="${CUDA_HOME}/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="${CUDA_HOME}/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="${CXX}"
else
  unset CC
  unset CXX
  unset CUDAHOSTCXX
fi

download_file() {
  local url="$1"
  local dst="$2"
  if [[ -s "${dst}" ]]; then
    echo "[weights] found ${dst}"
    return
  fi
  echo "[weights] downloading ${dst}"
  mkdir -p "$(dirname "${dst}")"
  wget -c "${url}" -O "${dst}"
}

if [[ "${DOWNLOAD_WEIGHTS}" == "1" ]]; then
  mkdir -p "${WEIGHTS_DIR}"
  download_file "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/realesrgan_s4_swinir_100k.pth" "${SWINIR_PATH}"
  download_file "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/DiffBIR_v2.1.pt" "${DIFFBIR_CKPT}"
  download_file "https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/sd2.1-base-zsnr-laionaes5.ckpt" "${SD_PATH}"

  if [[ ! -s "${STAGE3_CKPT}" ]]; then
    echo "[weights] TeReDiff stage3 checkpoint is not present."
    echo "[weights] Place them at:"
    echo "          ${STAGE3_CKPT}"
    echo "[weights] Continuing only if the file already exists."
  fi
fi

missing=0
for f in "${SD_PATH}" "${SWINIR_PATH}" "${DIFFBIR_CKPT}" "${STAGE3_CKPT}"; do
  if [[ ! -s "${f}" ]]; then
    echo "[error] missing required weight: ${f}"
    missing=1
  fi
done
if [[ "${missing}" == "1" ]]; then
  echo "[error] Download/copy missing weights, then rerun bash terediff.sh"
  exit 1
fi

if [[ "${CONDA_DEFAULT_ENV:-}" == "${ENV_NAME}" ]]; then
  if [[ "${USE_ACCELERATE}" == "1" ]]; then
    cmd=(accelerate launch --num_processes "${NUM_PROCESSES}" val.py)
  else
    cmd=(python val.py)
  fi
elif [[ "${USE_ACCELERATE}" == "1" ]]; then
  cmd=(conda run -n "${ENV_NAME}" accelerate launch --num_processes "${NUM_PROCESSES}" val.py)
else
  cmd=(conda run -n "${ENV_NAME}" python val.py)
fi

cmd+=(
  --config "${CONFIG}"
  --config_testr "${CONFIG_TESTR}"
  --input_dir "${INPUT_DIR}"
  --output_dir "${OUTPUT_DIR}"
  --sd_path "${SD_PATH}"
  --swinir_path "${SWINIR_PATH}"
  --diffbir_ckpt "${DIFFBIR_CKPT}"
  --stage3_ckpt "${STAGE3_CKPT}"
  --prompt_style "${PROMPT_STYLE}"
  --steps "${STEPS}"
  --cfg_scale "${CFG_SCALE}"
  --ocr_threshold "${OCR_THRESHOLD}"
  --seed "${SEED}"
  --tiling_mode "${TILING_MODE}"
  --tile_size "${TILE_SIZE}"
  --tile_overlap "${TILE_OVERLAP}"
)

if [[ -n "${GT_DIR}" ]] && find "${GT_DIR}" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) | grep -q .; then
  cmd+=(--gt_dir "${GT_DIR}")
elif [[ "${EVAL_METRICS}" == "1" ]]; then
  echo "[error] EVAL_METRICS=1 requires GT images in ${GT_DIR}"
  exit 1
fi
if [[ -n "${TESTR_CKPT}" ]]; then
  cmd+=(--testr_ckpt "${TESTR_CKPT}")
fi
if [[ "${EVAL_METRICS}" == "1" ]]; then
  cmd+=(--eval_metrics)
fi
if [[ "${TILING_MODE}" == "on" ]]; then
  cmd+=(--use_tiling)
fi

echo "[run] INPUT_DIR=${INPUT_DIR}"
echo "[run] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[run] GPU=${GPU} NUM_PROCESSES=${NUM_PROCESSES} ATTN_MODE=${ATTN_MODE} CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING} USE_TILING=${USE_TILING} TILE_SIZE=${TILE_SIZE} TILE_OVERLAP=${TILE_OVERLAP} STEPS=${STEPS} CFG_SCALE=${CFG_SCALE} OCR_THRESHOLD=${OCR_THRESHOLD} PROMPT_STYLE=${PROMPT_STYLE} SEED=${SEED}"
"${cmd[@]}"
