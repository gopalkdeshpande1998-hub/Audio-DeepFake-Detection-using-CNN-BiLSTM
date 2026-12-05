"""Final REAL / FAKE / MIXED classification (adfd.recording): the seven recording types of the bug report.

Model outputs are stubbed (no checkpoints in CI): each case fixes E7a's P(fake) and the segment model's 0.16-s frame
probabilities and speech mask, as the real models would produce them for that kind of recording.
"""
from __future__ import annotations

import numpy as np
import pytest

from adfd import recording
from adfd.temporal import frame_labels, regions

F = 0.16


def frames(*parts):
    """parts: (seconds, p_fake or None for no speech) -> (p, speech) arrays on the 0.16-s grid."""
    p, s = [], []
    for sec, q in parts:
        n = int(round(sec / F))
        p += [0.5 if q is None else q] * n
        s += [q is not None] * n
    return np.array(p, float), np.array(s, bool)


def temporal_of(p, speech):
    dur = len(p) * F
    labs = frame_labels(p, speech)
    regs = regions(p, labs, dur)
    return {"regions": regs}


def final(p_model, parts, **cfg):
    p, s = frames(*parts)
    return recording.classify({"p_fake": p_model, "temporal": temporal_of(p, s)}, **cfg)


def consistent(f):
    c = f["composition"]
    assert c["REAL_pct"] + c["FAKE_pct"] == pytest.approx(100.0 if c["analysed_s"] else 0.0)
    assert c["analysed_s"] == pytest.approx(c["REAL_s"] + c["FAKE_s"])
    assert f["p_real"] + f["p_fake"] == pytest.approx(1.0)
    if f["label"] == "MIXED":
        assert f["meaningful_s"]["REAL"] > 0 and f["meaningful_s"]["FAKE"] > 0 and f["confidence"] is None
    else:
        assert 0.5 <= f["confidence"] <= 1.0
    return f


# 1. normal mobile recording: the case from the report (E7a REAL 64.4%, one 0.16-s FAKE blip, quiet tail)
def test_1_mobile_recording_with_a_blip_is_real_not_mixed():
    f = consistent(final(0.356, [(0.16, None), (0.16, 0.54), (11.1, 0.05), (2.6, None)]))
    assert f["label"] == "REAL" and f["basis"] == "model + segments"
    assert f["confidence"] == pytest.approx(0.644) and f["confidence_source"] == "model"
    assert f["composition"]["FAKE_s"] == pytest.approx(0.16)
    assert f["counts"] == {"REAL": 1, "FAKE": 1, "NO SPEECH": 2}


def test_1b_several_short_opposite_blips_do_not_make_it_mixed():
    parts = []
    for _ in range(6):
        parts += [(1.6, 0.1), (0.32, 0.7)]            # six 0.32-s FAKE blips in 11.5 s of real speech
    f = consistent(final(0.30, parts))
    assert f["label"] == "REAL" and f["isolated_s"]["FAKE"] == pytest.approx(6 * 0.32)


# 2. completely genuine
def test_2_genuine():
    f = consistent(final(0.08, [(0.5, None), (9.0, 0.06), (0.5, None)]))
    assert f["label"] == "REAL" and f["composition"]["REAL_pct"] == pytest.approx(100.0)


# 3. completely synthetic
def test_3_synthetic():
    f = consistent(final(0.97, [(0.3, None), (8.0, 0.93), (0.3, None)]))
    assert f["label"] == "FAKE" and f["confidence"] == pytest.approx(0.97)


# 4. genuine then synthetic
def test_4_genuine_then_synthetic_is_mixed():
    f = consistent(final(0.62, [(5.0, 0.1), (5.0, 0.9)]))
    assert f["label"] == "MIXED"
    assert f["composition"]["REAL_pct"] == pytest.approx(50.0, abs=1)


# 5. synthetic then genuine
def test_5_synthetic_then_genuine_is_mixed():
    f = consistent(final(0.41, [(4.0, 0.88), (6.0, 0.12)]))
    assert f["label"] == "MIXED"


# 6. long silences: silence never counts
def test_6_long_silences_do_not_change_percentages():
    a = final(0.2, [(3.0, 0.1), (2.0, 0.8)])
    b = final(0.2, [(4.0, None), (3.0, 0.1), (6.0, None), (2.0, 0.8), (5.0, None)])
    consistent(b)
    assert a["label"] == b["label"] == "MIXED"
    assert a["composition"]["FAKE_pct"] == pytest.approx(b["composition"]["FAKE_pct"])
    assert b["composition"]["analysed_s"] == pytest.approx(5.0, abs=0.2)
    assert b["composition"]["NO_SPEECH_s"] == pytest.approx(15.0, abs=0.2)


# 7. background noise: after the noise-floor fix the noise is NO SPEECH; if it still reaches the segment model as
#    one long confident FAKE run it is meaningful evidence and is reported, not hidden
def test_7_background_noise_marked_no_speech_stays_real():
    f = consistent(final(0.36, [(11.0, 0.08), (2.6, None)]))
    assert f["label"] == "REAL"


def test_7b_short_noisy_fake_tail_below_share_stays_real():
    f = consistent(final(0.36, [(12.0, 0.08), (1.2, 0.7)]))       # 9% of speech: not a meaningful share
    assert f["label"] == "REAL"


# rules 1-2: one class only is never MIXED; the segments can overrule a weak, contradicting model
def test_all_real_segments_never_mixed_and_override_weak_model():
    f = consistent(final(0.55, [(8.0, 0.1)]))
    assert f["label"] == "REAL" and f["basis"] == "segments" and f["segments_agree_with_model"] is False
    assert f["confidence_source"] == "segments" and f["confidence"] == pytest.approx(0.9)


def test_all_fake_segments_never_mixed():
    f = consistent(final(0.45, [(8.0, 0.9)]))
    assert f["label"] == "FAKE"


def test_model_supports_a_smaller_minority():
    parts = [(8.5, 0.1), (1.5, 0.9)]                              # 15% fake
    assert final(0.30, parts)["label"] == "REAL"                  # model says REAL: 15% is not enough
    assert final(0.70, parts)["label"] == "MIXED"                 # model says FAKE: 15% fake is enough


def test_too_little_speech_or_no_segments_falls_back_to_model():
    assert final(0.8, [(3.0, None), (0.48, 0.1)])["basis"] == "model"
    f = recording.classify({"p_fake": 0.8})
    assert f["label"] == "FAKE" and f["segments_source"] is None and f["confidence"] == pytest.approx(0.8)


def test_thresholds_are_configurable():
    parts = [(8.0, 0.1), (2.4, 0.9)]                              # 23% fake
    assert final(0.3, parts)["label"] == "MIXED"
    assert final(0.3, parts, mixed_min_share=0.3)["label"] == "REAL"


def test_sliding_timeline_fallback_uses_the_cards_blocks():
    from ui.lab import blocks_of
    steps = [{"start_s": float(i), "end_s": float(i + 1), "p_fake": q}
             for i, q in enumerate([0.1] * 5 + [0.9] * 5 + [None] * 2)]
    res = {"p_fake": 0.4, "time_resolved": True, "per_second": steps, "duration_s": 12.0, "step_s": 1.0,
           "local_window_s": 4.0}
    f = consistent(recording.classify(res))
    sb = blocks_of(res)
    assert f["label"] == "MIXED" and f["segments_source"].startswith("model timeline")
    assert f["counts"] == sb["counts"] | {"NO SPEECH": sb["counts"].get("NO SPEECH", 0)}
    assert f["composition"]["FAKE_pct"] == pytest.approx(sb["pct_of_speech"]["FAKE"])


def test_analyzer_and_api_carry_the_same_final_block():
    from adfd import service
    from adfd.single import SingleModelAnalyzer
    from tests.test_single import StubE7a, speech
    from tests.test_temporal_metrics import StubTemporal

    an = SingleModelAnalyzer(analyzer=StubE7a(0.356), temporal=StubTemporal([0.54] + [0.05] * 60))
    x = speech(9.76)
    res = an.analyze(x, explain=False)
    assert res["final"]["label"] == "REAL" and res["verdict"] == "Real"
    body = service.payload(an, x, "clip.wav", explanation=False)
    assert body["final"]["label"] == "REAL" and body["confidence"] == pytest.approx(body["final"]["confidence"])


def test_phone_pipeline_matches_python():
    """web/src/pipeline.js combineFinal (on-device app) gives the same block as adfd.recording.combine."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    cases = [(0.356, [(0.16, None), (0.16, 0.54), (11.1, 0.05), (2.6, None)]), (0.08, [(9, 0.06)]),
             (0.97, [(8, 0.93)]), (0.62, [(5, .1), (5, .9)]), (0.41, [(4, .88), (6, .12)]),
             (0.2, [(4, None), (3, .1), (6, None), (2, .8), (5, None)]), (0.36, [(12, .08), (1.2, .7)]),
             (0.55, [(8, .1)]), (0.7, [(8.5, .1), (1.5, .9)]), (0.3, [(8.5, .1), (1.5, .9)]),
             (0.8, [(3, None), (0.48, .1)])]
    data = []
    for pm, parts in cases:
        p, s = frames(*parts)
        regs = temporal_of(p, s)["regions"]
        data.append({"p": pm, "regs": regs, "py": recording.combine(pm, regs, "segment model (0.16 s)")})
    blocks = [{"label": lab, "start_s": float(i), "end_s": float(i + 1), "p_fake": q}      # 1-s fallback blocks
              for i, (lab, q) in enumerate([("REAL", .2)] * 4 + [("FAKE", .8), ("REAL", .3)] + [("FAKE", .7)] * 3)]
    data.append({"p": 0.45, "regs": blocks, "py": recording.combine(0.45, blocks, "segment model (0.16 s)")})
    root = Path(__file__).resolve().parents[1]
    script = ("import { combineFinal } from " + json.dumps((root / "web/src/pipeline.js").as_uri()) + ";"
              "let s='';process.stdin.on('data',d=>s+=d).on('end',()=>{const c=JSON.parse(s);"
              "console.log(JSON.stringify(c.map(x=>combineFinal(x.p,x.regs,'segment model (0.16 s)'))));});")
    out = subprocess.run([node, "--input-type=module", "-e", script], input=json.dumps(data), capture_output=True,
                         text=True, check=True, timeout=60).stdout
    for js, case in zip(json.loads(out), data):
        py = case["py"]
        assert js["label"] == py["label"] and js["basis"] == py["basis"] and js["summary"] == py["summary"]
        assert js["counts"] == py["counts"]
        assert (js["confidence"] is None) == (py["confidence"] is None)
        if py["confidence"] is not None:
            assert js["confidence"] == pytest.approx(py["confidence"])
        for k in ("REAL_pct", "FAKE_pct", "analysed_s"):
            assert js["composition"][k] == pytest.approx(py["composition"][k])
