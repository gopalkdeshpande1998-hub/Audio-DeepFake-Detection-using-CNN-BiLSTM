"""A recording with stray non-audio bytes inside the MP3 stream (seen from phone recorders) must still decode."""
from __future__ import annotations

import io

import numpy as np
import pytest

av = pytest.importorskip("av")


def _mp3(seconds: float = 6.0, sr: int = 44100) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp3") as out:
        s = out.add_stream("mp3", rate=sr)
        s.layout = "mono"
        for i in range(0, len(x), 1152):
            fr = av.AudioFrame.from_ndarray(x[None, i:i + 1152], format="flt", layout="mono")
            fr.sample_rate = sr
            for pkt in s.encode(fr):
                out.mux(pkt)
        for pkt in s.encode(None):
            out.mux(pkt)
    return buf.getvalue()


def test_mp3_with_stray_bytes_decodes_almost_whole():
    from adfd.inference import load_audio
    b = _mp3()
    cut = int(len(b) * 0.9)
    damaged = b[:cut] + b"08, recorder metadata " * 40 + b[cut:]       # libsndfile and plain PyAV both reject this
    x = load_audio(damaged)
    assert abs(len(x) / 16000 - 6.0) < 0.1                            # the audio after the damage is kept too
    assert np.isfinite(x).all() and np.quantile(np.abs(x), 0.999) < 0.32


def test_mp3_with_stray_bytes_decodes_without_pyav(monkeypatch):
    import adfd.inference as inf
    b = _mp3()
    cut = int(len(b) * 0.9)
    damaged = b[:cut] + b"08, recorder metadata " * 40 + b[cut:]
    monkeypatch.setattr(inf, "_decode_av", lambda f: (_ for _ in ()).throw(ImportError("no av")))
    x = inf.load_audio(damaged)
    assert abs(len(x) / 16000 - 6.0) < 0.1


def test_garbage_still_raises():
    from adfd.inference import load_audio
    with pytest.raises(Exception):
        load_audio(b"this is not audio at all " * 200)
