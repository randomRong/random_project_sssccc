#!/usr/bin/env bash
# Run once after `setup_environment.sh --create` and `stage_geneval_assets.sh`:
#   bash scripts/sc_setup_extras.sh
# Adds what those scripts leave out (each item found while bringing up a 4xL40S box):
#   1. tensorboard: the trainer's ScalarMetricLogger imports torch.utils.tensorboard, which is not
#      in the setup pins, so every run would die at start-up;
#   2. the OCR reward stack of upstream DiffusionNFT: paddleocr 2.9.1, python-Levenshtein and the
#      CPU build of paddlepaddle 2.6.2 (OcrScorer runs PaddleOCR with use_gpu=False; the GPU wheel
#      would bring its own CUDA libraries next to torch's);
#   3. the headless OpenCV files: opencv-python and opencv-contrib-python both install a cv2 that
#      needs libGL.so.1, which minimal containers lack (`import mmcv` then fails);
#   4. the OCR models (PaddleOCR 2.9.1 English defaults) and the PickScore model + CLIP-H processor
#      at the pinned revisions, checksum-verified, then offline CPU checks of both scorers.
# Every installed package version is held as a pip constraint; the only one allowed to move is
# albucore (0.2.20 -> 0.0.13, pinned by paddleocr; albumentations 1.4.10 accepts it, and no
# training or evaluation code imports either). Safe to re-run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${GUIDANCENFT_ASSETS:?set GUIDANCENFT_ASSETS}"
set -a; source "$HERE/baselines/diffusion_nft/scripts/assets_env.sh"; set +a
RUN=("$DIFFUSION_NFT_CONDA_EXE" run --no-capture-output -n "$DIFFUSION_NFT_CONDA_ENV")
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

echo "== 1-3. packages"
"${RUN[@]}" python -m pip freeze --all | grep -v -E '^-e |@ file:|^#|^albucore==' > "$TMP/constraints.txt"
echo "opencv-contrib-python==4.11.0.86" >> "$TMP/constraints.txt"
"${RUN[@]}" python -m pip install -c "$TMP/constraints.txt" \
  "tensorboard<2.21" paddlepaddle==2.6.2 paddleocr==2.9.1 python-Levenshtein
"${RUN[@]}" python -m pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
"${RUN[@]}" python -m pip check

echo "== 4a. OCR models -> $DIFFUSION_NFT_OCR_MODEL_ROOT"
cat > "$TMP/ocr.sha256" <<'EOF'
d1efda1b80e174b4fcb168a035ac96c1af4938892bd86a55f300a6027105d08c  ./cls/inference.pdiparams
ee0c2eaa4c09814802bf520c01dfdbc1345dc2879dc9e67424d32c7b0ee88e59  ./cls/inference.pdiparams.info
3c4337ec61722a20b1dca2e5bfaffc313c0592bc89ad6e0d45168224186f6683  ./cls/inference.pdmodel
83676ec730627ab4502f401410a4b6a3ce1c0bb98fa249b71db055b6bddae051  ./det/inference.pdiparams
2fe414d9eadf914bf44e3f9ba212988a6f26f364e4f87c6d0af57438ffffc0c4  ./det/inference.pdiparams.info
c4bfb1b05d9d1d5a760801eaf6d20180ef7e47bcc675fb17d1f3a89da5fef427  ./det/inference.pdmodel
75f64a1ffb70c56b7a25655963ca16f5bf3286202e3f52ac972bee05cdee2f56  ./rec-en/inference.pdiparams
710d9f3d7c503067ae708f4bc3adc6973c0d6391adb7a1470c36eb70da6b5b83  ./rec-en/inference.pdiparams.info
85b952f05f709af259cfe4254012aa7208bef0998f71f57a15495446f25ccd43  ./rec-en/inference.pdmodel
EOF
if ! (cd "$DIFFUSION_NFT_OCR_MODEL_ROOT" 2>/dev/null && sha256sum --quiet -c "$TMP/ocr.sha256" 2>/dev/null); then
  # Let PaddleOCR fetch its defaults once (online, no model dirs), then copy them into place.
  env -u DIFFUSION_NFT_OFFLINE -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u DIFFUSION_NFT_OCR_DET_MODEL_DIR \
    -u DIFFUSION_NFT_OCR_REC_MODEL_DIR -u DIFFUSION_NFT_OCR_CLS_MODEL_DIR CUDA_VISIBLE_DEVICES= \
    PYTHONPATH="$DIFFUSION_NFT_UPSTREAM_ROOT" "${RUN[@]}" python -c \
    "from flow_grpo.ocr import OcrScorer; OcrScorer(use_gpu=False)"
  W="$HOME/.paddleocr/whl"
  for pair in "det/en/en_PP-OCRv3_det_infer:$DIFFUSION_NFT_OCR_DET_MODEL_DIR" \
              "rec/en/en_PP-OCRv4_rec_infer:$DIFFUSION_NFT_OCR_REC_MODEL_DIR" \
              "cls/ch_ppocr_mobile_v2.0_cls_infer:$DIFFUSION_NFT_OCR_CLS_MODEL_DIR"; do
    mkdir -p "${pair#*:}"; cp "$W/${pair%%:*}"/inference.* "${pair#*:}"/
  done
  (cd "$DIFFUSION_NFT_OCR_MODEL_ROOT" && sha256sum -c "$TMP/ocr.sha256")
  cp "$TMP/ocr.sha256" "$DIFFUSION_NFT_OCR_MODEL_MANIFEST"
fi
echo "OCR models checksum-valid"

echo "== 4b. PickScore model and processor"
"${RUN[@]}" python - <<'EOF'
import hashlib, os
from huggingface_hub import hf_hub_download
jobs = [
    ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", os.environ["DIFFUSION_NFT_PICKSCORE_PROCESSOR_REVISION"],
     os.environ["DIFFUSION_NFT_PICKSCORE_PROCESSOR_DIR"],
     ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
      "vocab.json", "merges.txt", "special_tokens_map.json"]),
    ("yuvalkirstain/PickScore_v1", os.environ["DIFFUSION_NFT_PICKSCORE_MODEL_REVISION"],
     os.environ["DIFFUSION_NFT_PICKSCORE_MODEL_DIR"], ["config.json", "model.safetensors"]),
]
for repo, revision, directory, files in jobs:
    for name in files:
        if not os.path.isfile(os.path.join(directory, name)):
            hf_hub_download(repo, name, revision=revision, local_dir=directory)
weights = os.path.join(os.environ["DIFFUSION_NFT_PICKSCORE_MODEL_DIR"], "model.safetensors")
digest = hashlib.sha256()
with open(weights, "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 24), b""):
        digest.update(chunk)
expected = "ef31ef6fc5ff4d9bb90dd232df4e145887ba62c5a03aa2841415f8c25f18d52e"  # Hub LFS oid
assert digest.hexdigest() == expected, f"PickScore weights checksum mismatch: {digest.hexdigest()}"
print("PickScore weights checksum-valid")
EOF
diffusion_nft_require_pickscore_assets

echo "== 4c. offline CPU checks of the OCR and PickScore scorers"
DIFFUSION_NFT_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="$DIFFUSION_NFT_UPSTREAM_ROOT" "${RUN[@]}" python - <<'EOF'
from PIL import Image, ImageDraw, ImageFont
from flow_grpo.ocr import OcrScorer
from flow_grpo.pickscore_scorer import PickScoreScorer
from torch.utils.tensorboard import SummaryWriter  # noqa: F401  (item 1)
import mmcv  # noqa: F401  (item 3)
sign = Image.new("RGB", (512, 512), "white")
ImageDraw.Draw(sign).text((40, 220), "HELLO WORLD", fill="black", font=ImageFont.load_default(size=64))
ocr = [float(x) for x in OcrScorer(use_gpu=False)([sign, sign], ['A sign that says "HELLO WORLD"', 'A sign that says "GOODBYE MOON"'])]
assert ocr[0] > 0.9 and ocr[1] < 0.5, ocr
red = Image.new("RGB", (512, 512), "white"); ImageDraw.Draw(red).ellipse((96, 96, 416, 416), fill=(220, 20, 20))
blue = Image.new("RGB", (512, 512), "white"); ImageDraw.Draw(blue).rectangle((96, 96, 416, 416), fill=(20, 40, 220))
scorer = PickScoreScorer(device="cpu")
a = scorer(["a red circle on a white background"] * 2, [red, blue])
b = scorer(["a blue square on a white background"] * 2, [red, blue])
assert a[0] > a[1] and b[1] > b[0], (a, b)
print(f"OCR rewards (right / wrong text) {ocr}; PickScore prefers the matching image for both prompts")
EOF
echo "sc_setup_extras: done"
