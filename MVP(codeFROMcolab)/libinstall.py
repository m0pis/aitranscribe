!apt-get update -qq
!apt-get install -y -qq fluidsynth fluid-soundfont-gm aria2 ffmpeg > /dev/null
!pip install -q torch torchaudio soundfile scipy pretty_midi pyyaml tqdm onnx onnxruntime onnxscript

import os, torch

print(f"torch: {torch.__version__} | cuda: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu: {torch.cuda.get_device_name(0)} | vram: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} gb")

USE_GDRIVE = False
if USE_GDRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK_DIR = "/content/drive/MyDrive/NotsAI_v2"
else:
    WORK_DIR = "/content/notsai_v2"

os.makedirs(WORK_DIR, exist_ok=True)
print(f"dir: {WORK_DIR}")