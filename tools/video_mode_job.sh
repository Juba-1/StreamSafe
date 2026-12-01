#!/bin/bash
# Video mode (GPU pod, through tools/pod_guard.sh): the GTA 6 trailer protected as a recorded video - on the GPU
# (every frame, look-ahead) beside the live way, and on the processor only (a card too weak for live): speed and pictures.
#   RUN_NAME=video_r1 bash tools/pod_guard.sh tools/video_mode_job.sh
set -u
RUN_NAME=${RUN_NAME:?}; SECS=${SECS:-60}
ENG=$(cd "$(dirname "$0")/.." && pwd)
R=/workspace/res; mkdir -p $R; cd /workspace
exec > >(tee -a $R/log.txt) 2>&1
scrub() {  # every file: the address and the key out
  python3 - "$R" <<'P'
import os, pathlib, sys
u = os.environ.get("STREAM_URL", "").strip() or "\x00none"; k = u.rstrip("/").rsplit("/", 1)[-1] or "\x00none"
for p in pathlib.Path(sys.argv[1]).rglob("*"):
    if p.is_file() and p.suffix in (".txt", ".log", ".json", ".md"):
        t = p.read_text(encoding="utf-8", errors="replace")
        if u in t or k in t:
            p.write_text(t.replace(u, "***").replace(k, "***"), encoding="utf-8")
P
}
up() { scrub; python - <<P
import os
from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_folder(folder_path='$R', path_in_repo='runs/$RUN_NAME', repo_id='juba-1/streamsafe-work', repo_type='dataset', commit_message='$RUN_NAME')
print('UPLOADED', flush=True)
P
}
pip install -q huggingface_hub hf_transfer 2>&1 | tail -1
trap up EXIT
echo "== START $(date -u) $RUN_NAME"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'P' || { echo DL_FAIL; exit 1; }
import os
from huggingface_hub import hf_hub_download, snapshot_download
T=os.environ['HF_TOKEN']
for i in range(5):
    try:
        hf_hub_download('juba-1/streamsafe-work','streamsafe_videos_v1.tar',repo_type='dataset',token=T,local_dir='/workspace/vt')
        snapshot_download('juba-1/streamsafe-models',local_dir='/workspace/m',allow_patterns=['v1/*'],ignore_patterns=['v1/translate/*'])
        break
    except Exception as e: print('retry', e)
print('DL_OK')
P
mkdir -p v && tar xf vt/streamsafe_videos_v1.tar -C v && rm -rf vt
TR=$(find /workspace/v -name 'gta6t1_*.mp4' | head -1); echo "TRAILER=$TR"
mkdir -p /workspace/heads && for f in fast_h6.txt male_h6.txt thr_h6.txt; do curl -sSfL -o /workspace/heads/$f https://raw.githubusercontent.com/Juba-1/StreamSafe-download/main/heads/v3/$f; done; ls -la /workspace/heads
cd $ENG
for t in 1 2; do timeout 900 pip install -q --default-timeout 60 "onnxruntime-gpu>=1.22,<1.23" "tensorrt-cu12-libs>=10.9,<10.10" "tensorrt-cu12-bindings>=10.9,<10.10" opencv-python-headless imageio-ffmpeg 2>&1 | tail -2; python -c "import cv2, onnxruntime" && break; echo "PIP_RETRY $t"; done
pip install -q --no-build-isolation -e . 2>&1 | tail -2; python -c "import streamsafe, cv2, onnxruntime" || { echo PIP_FAIL; exit 1; }
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null; }
export BACKEND=onnx ONNX_DIR=/workspace/m/v1 TRT_CACHE=/workspace/trt HEAD_DIR=/workspace/heads
TRT=1 python -m streamsafe.prepare --models $ONNX_DIR 2>&1 | grep -v "timing cache" | tail -2
export TRT=1 TRT_BUILD=0 LOGO=$ENG/marketing/logo_rgba.png SCENE_IMAGE=$ENG/marketing/logo.png SLATE_IMAGE=$ENG/marketing/logo.png SCENE_TEXT= SLATE_TEXT=
if [[ " ${PARTS:-gpu cpu} " == *" gpu "* ]]; then
echo "== video mode on the GPU (every frame, look-ahead 3 s) vs live, balanced"
t0=$(date +%s)
THR_SCALE=1.95 timeout 2400 python -m streamsafe.cli --input "file:$TR" --output "record:/workspace/vid_gpu.mp4" --mode video --fps auto \
  --stats $R/stats_video_gpu.json --diag $R/diag_video_gpu.json --no-report > $R/eng_video_gpu.txt 2>&1 || echo "ENG_FAIL video_gpu"
echo "VIDEO_GPU_SECONDS $(( $(date +%s) - t0 ))"
grep -E "video_started|video_progress" $R/eng_video_gpu.txt | tail -2
THR_SCALE=1.95 timeout 1200 python -m streamsafe.cli --input "$TR" --output /workspace/live.mp4 --mode realtime --size 1920x1080 --fps 30 \
  --delay 2 --stats $R/stats_live.json --diag $R/diag_live.json --no-report > $R/eng_live.txt 2>&1 || echo "ENG_FAIL live"
for n in video_gpu live; do [ -f $R/diag_$n.json ] && python tools/annotate_diag.py "$TR" $R/diag_$n.json $R/scores_$n.jpg; done
ffmpeg -hide_banner -loglevel error -i /workspace/vid_gpu.mp4 -vf "fps=0.5,scale=320:180,tile=6x8" -frames:v 1 -q:v 4 -y $R/sheet_video_gpu.jpg
ffmpeg -hide_banner -loglevel error -i /workspace/live.mp4 -vf "fps=0.5,scale=320:180,tile=6x8" -frames:v 1 -q:v 4 -y $R/sheet_live.jpg
ffprobe -v error -show_entries stream=codec_type,width,height,r_frame_rate:format=duration -of compact /workspace/vid_gpu.mp4 | tee $R/probe_video_gpu.txt
fi
echo "== video mode on the processor only (a card too weak for live): first 20 s, a decision every 3 frames"
t0=$(date +%s)
STREAMSAFE_EP=cpu ALLOW_CPU=1 TRT=0 THR_SCALE=1.95 timeout 2400 python -m streamsafe.cli --input "file:$TR" --output "record:/workspace/vid_cpu.mp4" --mode video \
  --fps auto --video-step 3 --secs 20 --stats $R/stats_video_cpu.json --no-report > $R/eng_video_cpu.txt 2>&1 || echo "ENG_FAIL video_cpu"
echo "VIDEO_CPU_SECONDS_FOR_20S $(( $(date +%s) - t0 ))"
grep -E "video_progress" $R/eng_video_cpu.txt | tail -1
nproc; lscpu | grep -E "Model name" || true
echo "== DONE $(date -u)"
