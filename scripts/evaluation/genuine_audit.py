"""Audit E7a on your own recordings: how sure is it on genuine speech, and which recording conditions lower that?

    python scripts/evaluation/genuine_audit.py --manifest my_audit.csv --out experiments/genuine_audit
    python scripts/evaluation/genuine_audit.py --manifest my_audit.csv --degrade --out experiments/genuine_audit
    python scripts/evaluation/genuine_audit.py --manifest my_audit.csv --calibrate --out experiments/genuine_audit
    python scripts/evaluation/genuine_audit.py --template DIR > my_audit.csv     # starting manifest for a folder

Manifest (CSV, one row per recording):
    path,label,speaker,device,environment,style,split
    rec/phone_kitchen_01.mp3,real,me,phone,kitchen,read,test
    rec/tts_01.wav,fake,tts_a,tts,studio,read,val
  label: real | fake. speaker: who speaks (for fakes: the voice or system). device / environment / style: free text,
  used to group the results. split: val | test (only --calibrate uses it; speakers must not appear in both).
  The format (mp3 / wav / flac / m4a ...), sample rate, channels and duration are read from the file itself.

What it does (nothing here changes the app, the model or its checkpoint)
  1. Scores every file exactly as the app does (adfd.inference.load_audio, Analyzer windows, mean window logit,
     the run's own calibration) and keeps the raw logit, the calibrated P(fake) and every 4-s window's score.
  2. Measures each file: noise floor, speech level, estimated SNR, bandwidth, the share of each window that is
     speech (noise-floor detector, as adfd.temporal.speech_frames), and the share of the verdict that came from
     windows with little speech.
  3. Metrics overall and per group (device, environment, style, format, SNR band, duration band): REAL recall,
     REAL precision, false-synthetic rate on genuine, ROC-AUC, EER, Brier score, ECE, mean P(real), and the share
     of genuine files in each held-out trust band. AUC / EER / precision need fake files too; they are left empty
     for a group without both classes rather than invented.
  4. --degrade: controlled copies of each *genuine* file (MP3 and AAC at several bit rates, 8-kHz telephone band,
     white noise at 20 / 10 dB SNR, -20 dB level, a 3-s background-noise tail) and the change in logit each one
     causes. This separates "compression", "bandwidth", "noise", "level" and "silence/noise in the windows".
  5. Diagnostic only, never used by the app: the verdict recomputed from speech windows alone, to measure how much
     noise-only windows move it.
  6. --calibrate: refits the calibration (Platt: P(fake) = sigmoid(a*z + b), unweighted log-loss) on split=val and
     reports split=test before / after. It refuses to fit unless val holds at least --min-per-class real AND fake
     files and no speaker is in both splits: fitting on genuine files only would just push every score to REAL.
     It writes the candidate to the output folder; installing it in the run is a separate, manual decision.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adfd.calibration import ece, sigmoid  # noqa: E402
from adfd.inference import SR, load_audio  # noqa: E402
from adfd.metrics import auc as roc_auc, eer_from_labels  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".amr", ".3gp"}
TRUST_BANDS = [(0.1, "very low"), (0.2, "low"), (0.3, "medium"), (0.4, "high"), (1.0, "very high")]
DEGRADATIONS = ["mp3_128k", "mp3_64k", "mp3_32k", "aac_96k", "aac_32k", "tel_8k", "white_20db", "white_10db",
                "level_-20db", "noise_tail_3s"]


# ------------------------------------------------------------------ signal measurements
def frame_db(x: np.ndarray, f: int = 320) -> np.ndarray:
    m = max(1, len(x) // f)
    xx = np.zeros(m * f) if len(x) < f else x[: m * f].astype(np.float64)
    return 10 * np.log10(np.mean(xx.reshape(m, f) ** 2, axis=1) + 1e-12)


def active_frames(db: np.ndarray, margin: float = 12.0) -> np.ndarray:
    """20-ms frames above the recording's noise floor (same rule as adfd.temporal.speech_frames)."""
    peak, floor = db.max(), np.sort(db)[int(0.1 * (len(db) - 1))]
    thr = max(peak - 40, -70.0, min(floor + margin, peak - 10))
    return db > thr


def measure(x: np.ndarray) -> dict:
    db = frame_db(x)
    act = active_frames(db)
    floor = float(np.percentile(db, 10))
    speech = float(np.percentile(db[act], 50)) if act.any() else float("nan")
    spec = np.abs(np.fft.rfft(x[: min(len(x), 30 * SR)] * 1.0)) ** 2
    cum = np.cumsum(spec) / max(spec.sum(), 1e-12)
    bw = float(np.searchsorted(cum, 0.99) * (SR / 2) / max(len(cum) - 1, 1))
    return {"noise_floor_dbfs": floor, "speech_level_dbfs": speech, "snr_db": speech - floor,
            "bandwidth_99_hz": bw, "speech_share": float(act.mean()), "peak_dbfs": float(20 * np.log10(np.abs(x).max() + 1e-12))}


def window_speech_share(x: np.ndarray, spans) -> list[float]:
    act = active_frames(frame_db(x))
    out = []
    for a, b in spans:
        i0, i1 = a // 320, max(a // 320 + 1, b // 320)
        seg = act[i0:i1]
        out.append(float(seg.mean()) if seg.size else 0.0)
    return out


def file_info(path: Path) -> dict:
    info = {"format": path.suffix.lower().lstrip("."), "sample_rate": None, "channels": None}
    try:
        import soundfile as sf
        i = sf.info(str(path))
        info.update(sample_rate=i.samplerate, channels=i.channels, subtype=i.subtype)
    except Exception:  # noqa: BLE001 - not readable by libsndfile (m4a, ...): try PyAV
        try:
            import av
            with av.open(str(path)) as c:
                s = next(s for s in c.streams if s.type == "audio")
                info.update(sample_rate=s.rate, channels=s.channels, codec=s.codec_context.name,
                            bit_rate=s.bit_rate or c.bit_rate)
        except Exception:  # noqa: BLE001
            pass
    return info


# ------------------------------------------------------------------ scoring (the app's path)
def score(an, x: np.ndarray) -> dict:
    wins = an.windows(x)
    z = np.asarray(an.score_segments(x, wins), float)
    zf = float(z.mean())
    share = window_speech_share(x, wins)
    sp = np.array(share) >= 0.5
    z_speech = float(z[sp].mean()) if sp.any() else zf
    weight_low = float(np.mean(~sp))
    return {"logit": zf, "p_fake": float(an.prob(zf)), "p_fake_raw": float(sigmoid(zf)),
            "n_windows": len(wins), "window_logits": z.tolist(), "window_p_fake": [float(an.prob(v)) for v in z],
            "window_speech_share": share, "windows_low_speech_share": weight_low,
            "diag_p_fake_speech_windows_only": float(an.prob(z_speech)),
            "windows_over_50": int(sum(float(an.prob(v)) >= 0.5 for v in z))}


# ------------------------------------------------------------------ controlled degradations
def _codec(x: np.ndarray, codec: str, bitrate: int) -> np.ndarray:
    import av
    buf = io.BytesIO()
    fmt = {"mp3": "mp3", "aac": "adts"}[codec]
    with av.open(buf, "w", format=fmt) as out:
        st = out.add_stream({"mp3": "mp3", "aac": "aac"}[codec], rate=SR if codec == "aac" else 44100)
        st.bit_rate = bitrate
        st.layout = "mono"
        y = x
        if st.rate != SR:
            import soxr
            y = soxr.resample(x, SR, st.rate).astype(np.float32)
        fsz = st.codec_context.frame_size or 1152
        for i in range(0, len(y), fsz):
            fr = av.AudioFrame.from_ndarray(y[None, i:i + fsz].astype(np.float32), format="flt", layout="mono")
            fr.sample_rate = st.rate
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)
    return load_audio(buf.getvalue())


def degrade(x: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    import soxr
    sig = float(np.sqrt(np.mean(x[active_frames(frame_db(x)).repeat(320)[: len(x)]] ** 2))) if len(x) >= 320 else 0.1
    if kind.startswith(("mp3", "aac")):
        c, br = kind.split("_")
        return _codec(x, c, int(br[:-1]) * 1000)
    if kind == "tel_8k":
        return soxr.resample(soxr.resample(x, SR, 8000), 8000, SR).astype(np.float32)[: len(x)]
    if kind.startswith("white_"):
        snr = float(kind.split("_")[1][:-2])
        return np.clip(x + rng.standard_normal(len(x)) * sig * 10 ** (-snr / 20), -1, 1).astype(np.float32)
    if kind == "level_-20db":
        return (x * 0.1).astype(np.float32)
    if kind == "noise_tail_3s":
        tail = rng.standard_normal(3 * SR) * sig * 10 ** (-30 / 20)
        return np.concatenate([x, tail]).astype(np.float32)
    raise ValueError(kind)


# ------------------------------------------------------------------ metrics
def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    """y: 1 = fake. Every metric that needs both classes is None when a class is missing."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = (p >= 0.5).astype(int)
    real, fake = y == 0, y == 1
    out = {"n": int(len(y)), "n_real": int(real.sum()), "n_fake": int(fake.sum())}
    out["real_recall_pct"] = 100 * float((pred[real] == 0).mean()) if real.any() else None
    out["false_synthetic_on_genuine_pct"] = 100 * float((pred[real] == 1).mean()) if real.any() else None
    called_real = pred == 0
    out["real_precision_pct"] = (100 * float(real[called_real].mean()) if called_real.any() and fake.any() else None)
    out["fake_recall_pct"] = 100 * float((pred[fake] == 1).mean()) if fake.any() else None
    out["mean_p_real_on_genuine"] = float(1 - p[real].mean()) if real.any() else None
    out["median_p_real_on_genuine"] = float(1 - np.median(p[real])) if real.any() else None
    both = real.any() and fake.any()
    out["roc_auc"] = float(roc_auc(1 - p, y)) if both else None       # adfd.metrics.auc: higher = genuine
    out["eer_pct"] = 100 * float(eer_from_labels(-p, y)[0]) if both else None
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece_pct"] = float(ece(p, y)) if len(y) >= 10 else None
    if real.any():                                      # the app's held-out trust bands, by |P(fake) - 0.5|
        d = np.abs(p[real] - 0.5)
        lo = [0.0] + [b for b, _ in TRUST_BANDS[:-1]]
        out["genuine_trust_bands_pct"] = {name: 100 * float(np.mean((d >= l) & (d < h + (1e-9 if h == 1.0 else 0))))
                                          for l, (h, name) in zip(lo, TRUST_BANDS)}
    return out


def band(v, edges, names):
    if v is None or not np.isfinite(v):
        return "unknown"
    for e, n in zip(edges, names):
        if v < e:
            return n
    return names[-1]


# ------------------------------------------------------------------ calibration
def refit(rows: list[dict], min_per_class: int) -> dict:
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    leak = {r["speaker"] for r in val} & {r["speaker"] for r in test} - {""}
    if leak:
        return {"status": "refused", "reason": f"speakers in both val and test: {sorted(leak)}"}
    nr, nf = sum(r["y"] == 0 for r in val), sum(r["y"] == 1 for r in val)
    if nr < min_per_class or nf < min_per_class:
        return {"status": "refused", "reason": f"val has {nr} real and {nf} fake files; at least {min_per_class} of "
                                               "each are needed (genuine-only data would only push scores to REAL)"}
    from sklearn.linear_model import LogisticRegression
    zv = np.array([r["logit"] for r in val]).reshape(-1, 1)
    yv = np.array([r["y"] for r in val])
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(zv, yv)          # plain log-loss: calibration, not balancing
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    out = {"status": "fitted", "a": a, "b": b, "temperature": 1 / a if a else None, "n_val_real": nr, "n_val_fake": nf}
    if test:
        zt = np.array([r["logit"] for r in test])
        yt = np.array([r["y"] for r in test])
        out["test_before"] = metrics(np.array([r["p_fake"] for r in test]), yt)
        out["test_after"] = metrics(sigmoid(a * zt + b), yt)
    return out


# ------------------------------------------------------------------ main
def read_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = Path(r["path"])
            p = p if p.is_absolute() else (path.parent / p)
            lab = r["label"].strip().lower()
            if lab not in ("real", "fake"):
                raise SystemExit(f"{path}: label must be real or fake, got {r['label']!r}")
            rows.append({"path": str(p), "y": int(lab == "fake"), "speaker": r.get("speaker", "").strip(),
                         "device": r.get("device", "").strip() or "unknown",
                         "environment": r.get("environment", "").strip() or "unknown",
                         "style": r.get("style", "").strip() or "unknown",
                         "split": r.get("split", "test").strip().lower() or "test"})
    return rows


def template(folder: Path) -> None:
    w = csv.writer(sys.stdout)
    w.writerow(["path", "label", "speaker", "device", "environment", "style", "split"])
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in AUDIO_EXT:
            w.writerow([f.as_posix(), "real", "", "", "", "", "test"])


def report_md(res: dict) -> str:
    L = ["# Genuine-speech audit of E7a", "", f"Model run: `{res.get('run', '?')}` · files: {res['n_files']} · "
         "decision: SYNTHETIC at calibrated P(fake) >= 50% (the app's rule).", ""]
    cols = ["n_real", "n_fake", "real_recall_pct", "false_synthetic_on_genuine_pct", "real_precision_pct",
            "mean_p_real_on_genuine", "roc_auc", "eer_pct", "brier", "ece_pct"]
    f = lambda v: "–" if v is None else (f"{v:.3f}" if isinstance(v, float) and abs(v) < 1.5 else  # noqa: E731
                                          f"{v:.1f}" if isinstance(v, float) else str(v))
    for gname, groups in res["groups"].items():
        L += [f"## By {gname}", "", "| group | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for g, m in groups.items():
            L.append(f"| {g} | " + " | ".join(("–" if m.get(c) is None else f"{m[c]:.1f}") if c.endswith("_pct")
                                              else f(m.get(c)) for c in cols) + " |")
        L.append("")
    if res.get("degradations"):
        L += ["## Controlled degradations of genuine files (change in logit; positive = towards SYNTHETIC)", "",
              "| condition | n | mean Δlogit | median Δlogit | mean P(real) after | flips REAL→SYNTHETIC |",
              "|---|---|---|---|---|---|"]
        for k, d in res["degradations"].items():
            L.append(f"| {k} | {d['n']} | {d['mean_dlogit']:+.2f} | {d['median_dlogit']:+.2f} | "
                     f"{d['mean_p_real_after']:.3f} | {d['flips']} |")
        L.append("")
    dg = res["diagnostic_speech_windows_only"]
    L += ["## Diagnostic: verdict from speech windows only (not used by the app)", "",
          f"Genuine files with any window under 50% speech: {dg['n_affected']} of {dg['n_genuine']}; "
          f"mean P(real) all windows {f(dg['mean_p_real_all'])} vs speech windows only {f(dg['mean_p_real_speech'])}.", ""]
    if res.get("calibration"):
        c = res["calibration"]
        L += ["## Calibration refit (val → test)", "", "```", json.dumps(c, indent=1, default=str), "```", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--template", type=Path, help="print a starting manifest for the audio files under this folder")
    ap.add_argument("--run", default=None, help="model run folder (default: runs/e7a_wavlm_crnn_s42)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "genuine_audit")
    ap.add_argument("--degrade", action="store_true", help="also score controlled degradations of genuine files")
    ap.add_argument("--calibrate", action="store_true", help="refit calibration on split=val, report split=test")
    ap.add_argument("--min-per-class", type=int, default=30)
    a = ap.parse_args()
    if a.template:
        template(a.template)
        return
    if not a.manifest:
        ap.error("--manifest is required")
    from adfd.device import resolve
    from adfd.inference import Analyzer
    from adfd.paths import load_paths
    run = Path(a.run) if a.run else load_paths().runs_dir / "e7a_wavlm_crnn_s42"
    an = Analyzer(run, resolve(a.device))
    res = audit(an, read_manifest(a.manifest), degrade_on=a.degrade, calibrate=a.calibrate,
                min_per_class=a.min_per_class)
    res["run"] = str(run)
    write(res, a.out)


def audit(an, rows: list[dict], degrade_on: bool = False, calibrate: bool = False, min_per_class: int = 30) -> dict:
    rng = np.random.default_rng(0)
    done, deg = [], {k: [] for k in DEGRADATIONS} if degrade_on else {}
    for i, r in enumerate(rows, 1):
        try:
            x = load_audio(r["path"])
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(rows)}] SKIP {r['path']}: {e!r}", flush=True)
            continue
        info = file_info(Path(r["path"]))
        s = score(an, x)
        m = measure(x)
        row = {**r, **info, **m, **s, "duration_s": len(x) / SR}
        row["snr_band"] = band(m["snr_db"], [15, 25, 35], ["<15 dB", "15-25 dB", "25-35 dB", ">=35 dB"])
        row["duration_band"] = band(row["duration_s"], [4, 10, 30], ["<4 s", "4-10 s", "10-30 s", ">=30 s"])
        done.append(row)
        print(f"[{i}/{len(rows)}] {'fake' if r['y'] else 'real'} P(real) {1 - s['p_fake']:.3f} "
              f"({s['n_windows']} windows, {s['windows_over_50']} >= 50%) {Path(r['path']).name}", flush=True)
        if degrade_on and r["y"] == 0:
            for k in DEGRADATIONS:
                try:
                    sd = score(an, degrade(x, k, rng))
                    deg[k].append((s["logit"], sd["logit"], s["p_fake"], sd["p_fake"]))
                except Exception as e:  # noqa: BLE001
                    print(f"   degradation {k} failed: {e!r}", flush=True)
    p = np.array([d["p_fake"] for d in done])
    y = np.array([d["y"] for d in done])
    res = {"n_files": len(done), "overall": metrics(p, y), "groups": {}, "files": done}
    for g in ("device", "environment", "style", "format", "snr_band", "duration_band"):
        keys = sorted({str(d.get(g)) for d in done})
        res["groups"][g] = {k: metrics(p[[str(d.get(g)) == k for d in done]], y[[str(d.get(g)) == k for d in done]])
                            for k in keys}
    res["groups"] = {"all": {"all": res["overall"]}, **res["groups"]}
    if degrade_on:
        res["degradations"] = {}
        for k, v in deg.items():
            if v:
                v = np.array(v)
                res["degradations"][k] = {"n": len(v), "mean_dlogit": float(np.mean(v[:, 1] - v[:, 0])),
                                          "median_dlogit": float(np.median(v[:, 1] - v[:, 0])),
                                          "mean_p_real_after": float(1 - v[:, 3].mean()),
                                          "flips": int(np.sum((v[:, 2] < 0.5) & (v[:, 3] >= 0.5)))}
    gen = [d for d in done if d["y"] == 0]
    aff = [d for d in gen if d["windows_low_speech_share"] > 0]
    res["diagnostic_speech_windows_only"] = {
        "n_genuine": len(gen), "n_affected": len(aff),
        "mean_p_real_all": float(np.mean([1 - d["p_fake"] for d in gen])) if gen else None,
        "mean_p_real_speech": float(np.mean([1 - d["diag_p_fake_speech_windows_only"] for d in gen])) if gen else None}
    if calibrate:
        res["calibration"] = refit(done, min_per_class)
    return res


def write(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "audit.md").write_text(report_md(res), encoding="utf-8")
    keys = [k for k in res["files"][0] if not isinstance(res["files"][0][k], list)] if res["files"] else []
    with open(out / "files.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(res["files"])
    print(f"wrote {out / 'audit.md'}, audit.json, files.csv")


if __name__ == "__main__":
    main()
