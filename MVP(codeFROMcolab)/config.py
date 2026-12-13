import os, random
import numpy as np
import torch

CONFIG = {
    "work_dir": WORK_DIR,
    "data_dir": f"{WORK_DIR}/datasets",
    "ckpt_dir": f"{WORK_DIR}/checkpoints",
    "export_dir": f"{WORK_DIR}/onnx_export",
    "soundfont": "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "sample_rate": 16000,
    "dl_babyslakh": True,
    "dl_maestro_midi": True,
    "dl_guitarset": True,
    "dl_choral_vocals": True,
    "synth_maestro_limit": 80,
    "dl_lakh_midi": False,
    "dl_slakh_full": False,
    "dl_maestro_audio": False,
    "dl_musdb18hq": False,
    "seed": 42,
}

for d in [CONFIG["data_dir"], CONFIG["ckpt_dir"], CONFIG["export_dir"]]:
    os.makedirs(d, exist_ok=True)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CONFIG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
print(f"dev: {DEVICE} | amp: {AMP_DTYPE}")