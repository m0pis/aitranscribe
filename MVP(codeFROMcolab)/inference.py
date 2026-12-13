import onnxruntime as ort
from IPython.display import Audio, display

ckpt = torch.load(TF_CFG["ckpt_path"], map_location=DEVICE)
TF_MODEL.load_state_dict(ckpt["model"])
TF_MODEL.eval()
print(f"[load] f1: {ckpt['any_f1']:.1f}% | multi: {ckpt['multi_f1']:.1f}%")

def notes_g6_to_midi(notes, out_path):
    pm = pretty_midi.PrettyMIDI()
    by_g = {}
    for s, e, p, v, g in notes:
        by_g.setdefault(g, []).append((s, e, p, v))
    for g, nlist in by_g.items():
        inst = pretty_midi.Instrument(program=G6_GM_PROG[g], is_drum=(g == 5), name=G6_NAMES[g])
        for s, e, p, v in nlist:
            inst.notes.append(pretty_midi.Note(velocity=int(np.clip(v, 1, 127)), pitch=int(np.clip(p, 21, 108)), start=float(s), end=float(max(e, s + 0.04))))
        pm.instruments.append(inst)
    pm.write(out_path)

@torch.no_grad()
def transcribe_tfconformer(audio_path, midi_out, onset_th=0.45):
    t0 = time.perf_counter()
    wav = load_audio_16k(audio_path, TF_CFG["sr"])
    chunk_len = int(TF_CFG["sr"] * TF_CFG["chunk_sec"])
    n_chunks = int(np.ceil(len(wav) / chunk_len))

    chunks = []
    for c in range(n_chunks):
        ch = wav[c * chunk_len : (c + 1) * chunk_len]
        if len(ch) < chunk_len:
            ch = np.pad(ch, (0, chunk_len - len(ch)))
        pk = np.max(np.abs(ch))
        if pk > 1e-4:
            ch = (ch / pk) * 0.9
        chunks.append(ch)

    batch_t = torch.from_numpy(np.stack(chunks)).to(DEVICE)
    feat = TF_FRONTEND(batch_t)
    with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
        a_on, a_fr, i_on, i_fr, i_vel = TF_MODEL(feat)

    a_on_p = torch.sigmoid(a_on).float().cpu().numpy()
    i_on_p = torch.sigmoid(i_on).float().cpu().numpy()
    i_fr_p = torch.sigmoid(i_fr).float().cpu().numpy()
    i_vel_p = i_vel.float().cpu().numpy()

    all_notes = []
    for c in range(n_chunks):
        gated = np.sqrt(np.clip(i_on_p[c] * a_on_p[c], 0.0, 1.0))
        all_notes.extend(decode_roll_to_notes(gated, i_fr_p[c], i_vel_p[c], offset_sec=c * TF_CFG["chunk_sec"], onset_th=onset_th))

    notes_g6_to_midi(all_notes, midi_out)
    dt = time.perf_counter() - t0
    print(f"[infer] {len(all_notes)} нот за {dt:.2f}s")
    return all_notes

sample_tr = MANIFEST["val_tracks"][0]
test_wav = f"{CONFIG['work_dir']}/tf_test_15s.wav"
test_mid = f"{CONFIG['work_dir']}/tf_pred.mid"
test_synth = f"{CONFIG['work_dir']}/tf_pred.wav"

sf.write(test_wav, read_audio_slice(sample_tr["audio"], 5.0, 15.0, TF_CFG["sr"]), TF_CFG["sr"])
transcribe_tfconformer(test_wav, test_mid)

subprocess.run(["fluidsynth", "-ni", "-g", "0.9", "-r", "16000", "-F", test_synth, CONFIG["soundfont"], test_mid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("orig:")
display(Audio(test_wav, rate=16000))
print("pred:")
display(Audio(test_synth, rate=16000))

model_cpu = NotsAITFConformer(TF_CFG).cpu().eval()
model_cpu.load_state_dict(TF_MODEL.state_dict())
model_cpu.set_sdpa(False)

dummy_feat = torch.randn(1, 2, 288, 250)
with torch.no_grad():
    torch.onnx.export(
        model_cpu,
        (dummy_feat,),
        TF_CFG["onnx_path"],
        input_names=["semitone_feat"],
        output_names=["any_onset", "any_frame", "inst_onset", "inst_frame", "inst_vel"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
size_mb = os.path.getsize(TF_CFG["onnx_path"]) / (1024 * 1024)
print(f"[onnx] {TF_CFG['onnx_path']} | {size_mb:.1f} mb")

opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(TF_CFG["onnx_path"], opts, providers=["CPUExecutionProvider"])

x_np = dummy_feat.numpy()
sess.run(None, {"semitone_feat": x_np})
t0 = time.perf_counter()
N_RUNS = 5
for _ in range(N_RUNS):
    sess.run(None, {"semitone_feat": x_np})
ms_5s = (time.perf_counter() - t0) / N_RUNS * 1000
sec_3min = (ms_5s / 1000.0) * (180.0 / 5.0)
print(f"[cpu] 5s за {ms_5s:.0f}ms | 3m за {sec_3min:.1f}s")