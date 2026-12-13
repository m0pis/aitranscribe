def decode_roll_to_notes(onset_prob, frame_prob, vel_pred=None, offset_sec=0.0, onset_th=0.45, frame_th=0.35, fps=50.0):
    G, P, T = onset_prob.shape
    notes = []
    padded = np.pad(onset_prob, ((0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0.0)
    is_peak = (onset_prob >= onset_th) & (onset_prob >= padded[:, :, :-2]) & (onset_prob > padded[:, :, 2:])
    gs, ps, ts = np.where(is_peak)
    for g, p, t in zip(gs, ps, ts):
        pitch = int(p) + 21
        vel = int(np.clip(vel_pred[g, p, t] * 127.0, 25, 127)) if vel_pred is not None else 90
        if g == 5:
            end_t = min(T, t + 4)
        else:
            end_t = t + 1
            while end_t < T and frame_prob[g, p, end_t] >= frame_th and not is_peak[g, p, end_t]:
                end_t += 1
            end_t = max(end_t, t + 2)
        notes.append([offset_sec + t / fps, offset_sec + end_t / fps, pitch, vel, int(g)])
    notes.sort(key=lambda x: (x[0], x[4], x[2]))
    return notes

def eval_onset_f1(ref_notes, est_notes, tol_sec=0.05, match_inst=False):
    if not ref_notes and not est_notes:
        return 1.0
    if not ref_notes or not est_notes:
        return 0.0
    cost = np.full((len(ref_notes), len(est_notes)), 1e6, dtype=np.float64)
    for i, (rs, _, rp, _, rg) in enumerate(ref_notes):
        for j, (es, _, ep, _, eg) in enumerate(est_notes):
            if rp == ep and (not match_inst or rg == eg):
                dt = abs(rs - es)
                if dt <= tol_sec:
                    cost[i, j] = dt
    r_i, c_i = linear_sum_assignment(cost)
    tp = sum(1 for r, c in zip(r_i, c_i) if cost[r, c] <= tol_sec)
    prec = tp / len(est_notes)
    rec = tp / len(ref_notes)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

train_roll_ds = BalancedRollDataset(MANIFEST["train_tracks"], MANIFEST["stems"], MANIFEST["vocals"], TF_CFG, is_train=True, virtual_len=TF_CFG["steps_per_epoch"] * TF_CFG["batch_size"])
val_roll_ds = BalancedRollDataset(MANIFEST["val_tracks"], MANIFEST["stems"], MANIFEST["vocals"], TF_CFG, is_train=False)

train_roll_loader = DataLoader(train_roll_ds, batch_size=TF_CFG["batch_size"], shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True, collate_fn=collate_roll, drop_last=True)
val_roll_loader = DataLoader(val_roll_ds, batch_size=TF_CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True, collate_fn=collate_roll)

opt = torch.optim.AdamW(TF_MODEL.parameters(), lr=TF_CFG["lr"], weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=TF_CFG["lr"], epochs=TF_CFG["epochs"], steps_per_epoch=len(train_roll_loader), pct_start=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16 and DEVICE.type == "cuda"))

pw_any_on = torch.tensor([12.0], device=DEVICE)
pw_any_fr = torch.tensor([4.0], device=DEVICE)
pw_inst_on = torch.tensor([20.0], device=DEVICE)
pw_inst_fr = torch.tensor([6.0], device=DEVICE)

best_f1 = -1.0
print(f"[train] sources: {train_roll_ds.sources} | epochs: {TF_CFG['epochs']}")

for epoch in range(1, TF_CFG["epochs"] + 1):
    t0 = time.time()
    if epoch <= 8:
        train_roll_ds.p_cross_mix, train_roll_ds.p_vocal_noise = 0.0, 0.0
        stage_tag = "s1"
    else:
        ramp = min(1.0, (epoch - 8) / 8.0)
        train_roll_ds.p_cross_mix = 0.45 * ramp
        train_roll_ds.p_vocal_noise = 0.35 * ramp
        stage_tag = f"s2 {int(ramp*100)}%"

    TF_MODEL.train()
    tr_loss = 0.0
    pbar = tqdm(train_roll_loader, desc=f"ep {epoch:02d}/{TF_CFG['epochs']} [{stage_tag}]", leave=False)
    for wav, a_on_t, a_fr_t, i_on_t, i_fr_t, i_vel_t, v_mask, _ in pbar:
        wav = wav.to(DEVICE, non_blocking=True)
        a_on_t, a_fr_t = a_on_t.to(DEVICE, non_blocking=True), a_fr_t.to(DEVICE, non_blocking=True)
        i_on_t, i_fr_t = i_on_t.to(DEVICE, non_blocking=True), i_fr_t.to(DEVICE, non_blocking=True)
        i_vel_t, v_mask = i_vel_t.to(DEVICE, non_blocking=True), v_mask.to(DEVICE, non_blocking=True)

        feat = TF_FRONTEND(wav)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            a_on, a_fr, i_on, i_fr, i_vel = TF_MODEL(feat)
            loss_a_on = F.binary_cross_entropy_with_logits(a_on, a_on_t, pos_weight=pw_any_on)
            loss_a_fr = F.binary_cross_entropy_with_logits(a_fr, a_fr_t, pos_weight=pw_any_fr)
            loss_i_on = F.binary_cross_entropy_with_logits(i_on, i_on_t, pos_weight=pw_inst_on)
            loss_i_fr = F.binary_cross_entropy_with_logits(i_fr, i_fr_t, pos_weight=pw_inst_fr)
            loss_vel = (((i_vel - i_vel_t) ** 2) * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            loss = 1.5 * loss_a_on + 0.5 * loss_a_fr + 2.0 * loss_i_on + 0.8 * loss_i_fr + 1.0 * loss_vel

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(TF_MODEL.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        tr_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{sched.get_last_lr()[0]:.1e}")

    TF_MODEL.eval()
    any_f1s, multi_f1s = [], []
    with torch.no_grad():
        for wav, _, _, _, _, _, _, ref_notes_batch in val_roll_loader:
            feat = TF_FRONTEND(wav.to(DEVICE, non_blocking=True))
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                a_on, a_fr, i_on, i_fr, i_vel = TF_MODEL(feat)

            a_on_p = torch.sigmoid(a_on).float().cpu().numpy()
            a_fr_p = torch.sigmoid(a_fr).float().cpu().numpy()
            i_on_p = torch.sigmoid(i_on).float().cpu().numpy()
            i_fr_p = torch.sigmoid(i_fr).float().cpu().numpy()
            i_vel_p = i_vel.float().cpu().numpy()

            for b in range(wav.size(0)):
                est_any = decode_roll_to_notes(a_on_p[b], a_fr_p[b], onset_th=0.50, frame_th=0.40)
                any_f1s.append(eval_onset_f1(ref_notes_batch[b], est_any, tol_sec=0.05, match_inst=False))
                gated_i_on = np.sqrt(np.clip(i_on_p[b] * a_on_p[b], 0.0, 1.0))
                est_multi = decode_roll_to_notes(gated_i_on, i_fr_p[b], i_vel_p[b], onset_th=0.45, frame_th=0.35)
                multi_f1s.append(eval_onset_f1(ref_notes_batch[b], est_multi, tol_sec=0.05, match_inst=True))

    mean_any = float(np.mean(any_f1s)) * 100
    mean_multi = float(np.mean(multi_f1s)) * 100
    dt = time.time() - t0
    print(f"ep {epoch:02d} [{stage_tag}] {dt:.1f}s | loss: {tr_loss/len(train_roll_loader):.3f} | f1: {mean_any:.1f}% | multi: {mean_multi:.1f}%")

    score = 0.5 * mean_any + 0.5 * mean_multi
    if score > best_f1:
        best_f1 = score
        torch.save({"model": TF_MODEL.state_dict(), "cfg": TF_CFG, "any_f1": mean_any, "multi_f1": mean_multi}, TF_CFG["ckpt_path"])
        print(f"[save] {TF_CFG['ckpt_path']}")