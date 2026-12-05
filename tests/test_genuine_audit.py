"""Plumbing of scripts/evaluation/genuine_audit.py with a stand-in model (no checkpoint in CI)."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("genuine_audit", ROOT / "scripts/evaluation/genuine_audit.py")
ga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ga)
SR = 16000


class NoiseSensitiveStub:
    """Logit rises with the share of high-frequency noise, so degradations have a measurable effect."""

    def windows(self, x):
        n, c = len(x), 4 * SR
        if n <= c:
            return [(0, n)]
        s = list(range(0, n - c + 1, SR))
        return [(a, a + c) for a in s]

    def score_segments(self, x, spans):
        out = []
        for a, b in spans:
            seg = x[a:b].astype(float)
            hf = np.mean(np.diff(seg) ** 2) / (np.mean(seg ** 2) + 1e-9)
            out.append(-3.0 + 6.0 * hf)
        return np.array(out)

    def prob(self, z):
        return 1 / (1 + np.exp(-np.asarray(z, float)))


def voice(sec, f0, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    v = sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, 10)) * np.clip(np.sin(2 * np.pi * 3 * t), 0, None)
    return (0.2 * v + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.fixture()
def manifest(tmp_path):
    sf = pytest.importorskip("soundfile")
    rows = []
    for i in range(8):
        real = voice(6, 120 + 10 * i, i)
        fake = np.clip(real + 0.08 * np.random.default_rng(100 + i).standard_normal(len(real)), -1, 1).astype(np.float32)
        sf.write(tmp_path / f"r{i}.flac", real, SR)
        sf.write(tmp_path / f"f{i}.wav", fake, SR)
        split = "val" if i < 4 else "test"
        rows += [[f"r{i}.flac", "real", f"spk{i}", "phone" if i % 2 else "laptop", "room", "read", split],
                 [f"f{i}.wav", "fake", f"tts{i}", "tts", "studio", "read", split]]
    m = tmp_path / "m.csv"
    with open(m, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "speaker", "device", "environment", "style", "split"])
        w.writerows(rows)
    return m


def test_audit_metrics_groups_degradations_and_calibration(manifest, tmp_path):
    pytest.importorskip("av")
    res = ga.audit(NoiseSensitiveStub(), ga.read_manifest(manifest), degrade_on=True, calibrate=True, min_per_class=3)
    o = res["overall"]
    assert res["n_files"] == 16 and o["n_real"] == 8 and o["n_fake"] == 8
    assert o["roc_auc"] == pytest.approx(1.0) and o["eer_pct"] == pytest.approx(0.0)
    assert o["real_recall_pct"] + o["false_synthetic_on_genuine_pct"] == pytest.approx(100.0)
    assert sum(o["genuine_trust_bands_pct"].values()) == pytest.approx(100.0)
    assert set(res["groups"]["device"]) == {"laptop", "phone", "tts"}
    assert res["groups"]["device"]["phone"]["roc_auc"] is None             # one class only: not invented
    assert res["groups"]["format"].keys() == {"flac", "wav"}
    d = res["degradations"]
    assert d["white_10db"]["mean_dlogit"] > d["white_20db"]["mean_dlogit"] > 0      # more noise, more SYNTHETIC
    assert d["noise_tail_3s"]["n"] == 8
    c = res["calibration"]
    assert c["status"] == "fitted" and "test_before" in c and "test_after" in c
    ga.write(res, tmp_path / "out")
    assert "Controlled degradations" in (tmp_path / "out" / "audit.md").read_text()


def test_calibration_refuses_genuine_only_or_speaker_leak():
    rows = [{"split": "val", "speaker": "a", "y": 0, "logit": -1.0, "p_fake": 0.3}] * 40
    assert ga.refit(rows, 30)["status"] == "refused"                       # no fakes: would only push to REAL
    rows = ([{"split": "val", "speaker": "a", "y": k % 2, "logit": 1.0 * k, "p_fake": 0.5} for k in range(80)]
            + [{"split": "test", "speaker": "a", "y": 0, "logit": 0.0, "p_fake": 0.5}])
    r = ga.refit(rows, 30)
    assert r["status"] == "refused" and "both val and test" in r["reason"]
