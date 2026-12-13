import os, json, yaml, tarfile, zipfile, subprocess, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import soundfile as sf
import pretty_midi
from scipy.signal import resample_poly
from tqdm.auto import tqdm

URLS = {
    "babyslakh": "https://zenodo.org/records/4603870/files/babyslakh_16k.tar.gz?download=1",
    "slakh_full": "https://zenodo.org/records/4599666/files/slakh2100_flac_redux.tar.gz?download=1",
    "maestro_midi": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
    "maestro_audio": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip",
    "guitarset_ann": "https://zenodo.org/records/3371780/files/annotation.zip?download=1",
    "guitarset_mic": "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1",
    "choral_vocals": "https://zenodo.org/records/1286570/files/ChoralSingingDataset.zip?download=1",
    "lakh_midi": "http://hog.ee.columbia.edu/craffel/lmd/lmd_matched.tar.gz",
    "musdb18hq": "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1",
}

def fast_download(url, dst_path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 1024 * 100:
        print(f"[skip] {dst_path.name}")
        return dst_path
    print(f"[dl] {dst_path.name}")
    cmd = ["aria2c", "-x", "8", "-s", "8", "-c", "--file-allocation=none", "--console-log-level=warn", "-d", str(dst_path.parent), "-o", dst_path.name, url]
    if subprocess.run(cmd).returncode != 0:
        subprocess.run(["wget", "-q", "--show-progress", "-c", "-O", str(dst_path), url], check=True)
    return dst_path

def extract_archive(archive_path, target_dir):
    marker = target_dir / ".extracted_ok"
    if marker.exists():
        print(f"[skip] {target_dir.name}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[unzip] {archive_path.name}")
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(target_dir)
    marker.touch()

def gm_program_to_group(program, is_drum=False):
    if is_drum:
        return 12
    return min(max(int(program) // 8, 0), 11)

GROUP_TO_GM = [0, 12, 16, 25, 33, 40, 48, 56, 65, 73, 80, 88, 0]
GROUP_NAMES = ["piano", "chromatic", "organ", "guitar", "bass", "strings", "ensemble", "brass", "reed", "pipe", "synthlead", "synthpad", "drums"]

def load_audio_16k(path, target_sr=16000):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != target_sr:
        g = np.gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav

def read_audio_slice(path, start_sec, duration_sec, sr=16000):
    info = sf.info(path)
    file_sr = info.samplerate
    start_frame = max(0, int(start_sec * file_sr))
    num_frames = int(duration_sec * file_sr)
    wav, _ = sf.read(path, start=start_frame, frames=num_frames, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        g = np.gcd(file_sr, sr)
        wav = resample_poly(wav, sr // g, file_sr // g).astype(np.float32)
    target_len = int(duration_sec * sr)
    if len(wav) < target_len:
        wav = np.pad(wav, (0, target_len - len(wav)))
    else:
        wav = wav[:target_len]
    return wav

def extract_notes_from_midi(midi_path, force_group=None):
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception:
        return []
    notes = []
    for inst in pm.instruments:
        grp = force_group if force_group is not None else gm_program_to_group(inst.program, inst.is_drum)
        for n in inst.notes:
            if 0 <= n.pitch <= 127 and n.end > n.start:
                notes.append([round(float(n.start), 4), round(float(n.end), 4), int(n.pitch), int(n.velocity), int(grp)])
    notes.sort(key=lambda x: (x[0], x[4], x[2]))
    return notes

def render_midi_to_wav(midi_path, wav_out, sf2_path, sr=16000, pitch_shift=0, tempo_scale=1.0, max_sec=45.0):
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
        new_pm = pretty_midi.PrettyMIDI()
        notes_out = []
        for inst in pm.instruments:
            new_inst = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum)
            grp = gm_program_to_group(inst.program, inst.is_drum)
            for n in inst.notes:
                s = n.start / tempo_scale
                e = n.end / tempo_scale
                if s >= max_sec:
                    continue
                e = min(e, max_sec)
                p = n.pitch if inst.is_drum else int(np.clip(n.pitch + pitch_shift, 21, 108))
                v = int(np.clip(n.velocity + random.randint(-12, 12), 20, 127))
                new_inst.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
                notes_out.append([round(float(s), 4), round(float(e), 4), p, v, grp])
            if new_inst.notes:
                new_pm.instruments.append(new_inst)

        if len(notes_out) < 10:
            return None

        tmp_mid = wav_out.with_suffix(".tmp.mid")
        raw_wav = wav_out.with_suffix(".raw.wav")
        new_pm.write(str(tmp_mid))
        subprocess.run(["fluidsynth", "-ni", "-g", "0.8", "-r", str(sr), "-F", str(raw_wav), sf2_path, str(tmp_mid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        wav = load_audio_16k(str(raw_wav), sr)
        peak = np.max(np.abs(wav)) + 1e-7
        if peak < 1e-4:
            return None
        wav = (wav / peak) * 0.9
        sf.write(str(wav_out), wav, sr, subtype="PCM_16")
        tmp_mid.unlink(missing_ok=True)
        raw_wav.unlink(missing_ok=True)
        notes_out.sort(key=lambda x: (x[0], x[4], x[2]))
        return {"audio": str(wav_out), "duration": len(wav) / sr, "notes": notes_out, "source": "synth"}
    except Exception:
        return None

class DatasetHarvester:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["data_dir"])
        self.archives = self.root / "_archives"
        self.manifest_path = self.root / "manifest_v2.json"

    def run(self):
        if self.manifest_path.exists():
            print(f"[ok] манифест: {self.manifest_path}")
            with open(self.manifest_path, "r") as f:
                data = json.load(f)
            print(f"tracks: {len(data['tracks'])} | stems: {len(data['stems'])} | vocals: {len(data['vocals'])}")
            return data

        tracks, stems, vocals = [], [], []

        if self.cfg["dl_babyslakh"] or self.cfg["dl_slakh_full"]:
            key = "slakh_full" if self.cfg["dl_slakh_full"] else "babyslakh"
            arc = fast_download(URLS[key], self.archives / f"{key}.tar.gz")
            out_dir = self.root / key
            extract_archive(arc, out_dir)
            self._index_slakh(out_dir, tracks, stems)

        if self.cfg["dl_guitarset"]:
            ann_arc = fast_download(URLS["guitarset_ann"], self.archives / "guitarset_ann.zip")
            mic_arc = fast_download(URLS["guitarset_mic"], self.archives / "guitarset_mic.zip")
            g_dir = self.root / "guitarset"
            extract_archive(ann_arc, g_dir / "annotation")
            extract_archive(mic_arc, g_dir / "audio_mic")
            self._index_guitarset(g_dir, tracks, stems)

        if self.cfg["dl_maestro_midi"]:
            m_arc = fast_download(URLS["maestro_midi"], self.archives / "maestro_midi.zip")
            m_dir = self.root / "maestro_midi"
            extract_archive(m_arc, m_dir)
            self._render_midi_folder(list(m_dir.rglob("*.midi")) + list(m_dir.rglob("*.mid")), self.root / "maestro_synth_wav", self.cfg["synth_maestro_limit"], tracks, stems, "maestro_synth")

        if self.cfg["dl_lakh_midi"]:
            l_arc = fast_download(URLS["lakh_midi"], self.archives / "lmd_matched.tar.gz")
            l_dir = self.root / "lakh_midi"
            extract_archive(l_arc, l_dir)
            self._render_midi_folder(list(l_dir.rglob("*.mid")), self.root / "lakh_synth_wav", 500, tracks, stems, "lakh_synth")

        if self.cfg["dl_choral_vocals"]:
            v_arc = fast_download(URLS["choral_vocals"], self.archives / "choral.zip")
            v_dir = self.root / "choral_vocals"
            extract_archive(v_arc, v_dir)
            v_16k_dir = self.root / "choral_vocals_16k"
            v_16k_dir.mkdir(exist_ok=True)
            wav_files = list(v_dir.rglob("*.wav"))
            print(f"[vocals] {len(wav_files)} файлов")
            for wp in tqdm(wav_files, desc="vocals"):
                out_w = v_16k_dir / f"{wp.parent.name}_{wp.name}"
                if not out_w.exists():
                    w = load_audio_16k(str(wp), self.cfg["sample_rate"])
                    sf.write(str(out_w), w, self.cfg["sample_rate"], subtype="PCM_16")
                info = sf.info(str(out_w))
                if info.duration >= 5.5:
                    vocals.append({"audio": str(out_w), "duration": info.duration})

        if self.cfg["dl_musdb18hq"]:
            mu_arc = fast_download(URLS["musdb18hq"], self.archives / "musdb18hq.zip")
            extract_archive(mu_arc, self.root / "musdb18hq")

        random.shuffle(tracks)
        val_n = max(2, int(len(tracks) * 0.1))
        manifest = {"train_tracks": tracks[val_n:], "val_tracks": tracks[:val_n], "tracks": tracks, "stems": stems, "vocals": vocals}
        with open(self.manifest_path, "w") as f:
            json.dump(manifest, f)
        print(f"[done] train: {len(manifest['train_tracks'])} | val: {len(manifest['val_tracks'])} | stems: {len(stems)} | vocals: {len(vocals)}")
        return manifest

    def _index_slakh(self, slakh_dir, tracks, stems):
        meta_files = sorted(slakh_dir.rglob("metadata.yaml"))
        print(f"[slakh] {len(meta_files)} треков")
        for mp in tqdm(meta_files, desc="slakh"):
            tdir = mp.parent
            with open(mp, "r") as f:
                meta = yaml.safe_load(f)
            mix_wav = tdir / "mix.wav"
            if not mix_wav.exists():
                mix_wav = tdir / "mix.flac"
            if not mix_wav.exists():
                continue
            track_stems, all_notes = [], []
            for sid, sinfo in meta.get("stems", {}).items():
                if not sinfo.get("audio_rendered", True):
                    continue
                swav = tdir / "stems" / f"{sid}.wav"
                if not swav.exists():
                    swav = tdir / "stems" / f"{sid}.flac"
                smid = tdir / "MIDI" / f"{sid}.mid"
                if not smid.exists():
                    smid = tdir / "midi" / f"{sid}.mid"
                if swav.exists() and smid.exists():
                    prog = int(sinfo.get("program_num", 0))
                    is_drum = bool(sinfo.get("is_drum", False))
                    grp = gm_program_to_group(prog, is_drum)
                    notes = extract_notes_from_midi(str(smid), force_group=grp)
                    if not notes:
                        continue
                    dur = sf.info(str(swav)).duration
                    stem_entry = {"audio": str(swav), "duration": dur, "notes": notes, "group": grp, "is_drum": is_drum, "source": "slakh"}
                    track_stems.append(stem_entry)
                    stems.append(stem_entry)
                    all_notes.extend(notes)
            if all_notes:
                all_notes.sort(key=lambda x: (x[0], x[4], x[2]))
                dur = sf.info(str(mix_wav)).duration
                tracks.append({"audio": str(mix_wav), "duration": dur, "notes": all_notes, "stems": track_stems, "source": "slakh"})

    def _index_guitarset(self, g_dir, tracks, stems):
        jams_files = sorted(g_dir.rglob("*.jams"))
        wav_map = {wp.stem.replace("_mic", "").replace("_mix", ""): wp for wp in g_dir.rglob("*.wav")}
        g_16k_dir = g_dir / "wav_16k"
        g_16k_dir.mkdir(exist_ok=True)
        print(f"[guitarset] {len(jams_files)} файлов")
        for jp in tqdm(jams_files, desc="guitarset"):
            wp = wav_map.get(jp.stem)
            if wp is None:
                continue
            with open(jp, "r") as f:
                jdata = json.load(f)
            notes = []
            for ann in jdata.get("annotations", []):
                if ann.get("namespace") == "note_midi":
                    for ev in ann.get("data", []):
                        s, d, p = float(ev["time"]), float(ev["duration"]), int(round(float(ev["value"])))
                        if d > 0.02 and 28 <= p <= 96:
                            notes.append([round(s, 4), round(s + d, 4), p, 96, 3])
            if len(notes) < 5:
                continue
            notes.sort(key=lambda x: (x[0], x[2]))
            out_w = g_16k_dir / f"{jp.stem}.wav"
            if not out_w.exists():
                w = load_audio_16k(str(wp), self.cfg["sample_rate"])
                sf.write(str(out_w), w, self.cfg["sample_rate"], subtype="PCM_16")
            dur = sf.info(str(out_w)).duration
            entry = {"audio": str(out_w), "duration": dur, "notes": notes, "group": 3, "is_drum": False, "source": "guitarset"}
            tracks.append(entry)
            stems.append(entry)

    def _render_midi_folder(self, midi_files, out_dir, limit, tracks, stems, tag):
        out_dir.mkdir(parents=True, exist_ok=True)
        random.shuffle(midi_files)
        selected = midi_files[:limit]
        print(f"[synth] {len(selected)} файлов | {tag}")

        def _job(idx_mid):
            idx, mp = idx_mid
            wav_out = out_dir / f"{tag}_{idx:05d}.wav"
            return render_midi_to_wav(mp, wav_out, self.cfg["soundfont"], self.cfg["sample_rate"], random.randint(-4, 4), random.uniform(0.92, 1.08))

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_job, (i, mp)) for i, mp in enumerate(selected)]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=tag):
                res = fut.result()
                if res is not None:
                    res["source"] = tag
                    res["group"] = 0
                    res["is_drum"] = False
                    tracks.append(res)
                    stems.append(res)

harvester = DatasetHarvester(CONFIG)
MANIFEST = harvester.run()