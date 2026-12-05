"""Final recording classification: REAL, FAKE or MIXED, from the E7a verdict and the segment labels together.

    final = recording.classify(res)        # res: SingleModelAnalyzer.analyze(...) output
    res["final"] = final                   # the one block every UI reads (verdict panel, segment card, timeline)

Why this exists
  The E7a verdict (res["verdict"], one score for the whole file) and the segment labels (res["temporal"], one label
  per 0.16 s) were shown side by side but never combined: the segment card said "Mixed" as soon as there was one
  REAL and one FAKE region, however short, even next to a confident REAL verdict. Here both are combined once and
  every number shown comes from this block.

How it decides (thresholds in DEFAULTS, overridable per call)
  1. Stage 1, the model: E7a's calibrated P(fake) -> REAL / FAKE at 50% (unchanged, res["verdict"]).
  2. Stage 2, the segments: exactly the blocks the segment card draws: the segment model's regions or, without it,
     E7a's own timeline blocks. NO SPEECH is left out of every percentage. A run of one label (consecutive blocks
     merged) is *meaningful* when it lasts at least min_region_s; shorter ones are shown but are isolated blips
     that never decide the recording.
  3. Stage 3, the recording: a class is *present* when its meaningful regions add up to at least min_class_s and to
     at least mixed_min_share of the analysed speech. The model verdict is supporting evidence: for the class the
     model chose, the share needed drops to mixed_min_share_supported.
        both classes present  -> MIXED
        one class present     -> that class
        neither / too little speech for segments (< min_speech_s) or no segment analysis -> the model verdict
  The segments can therefore overrule a weak model verdict (agreement is reported, and the confidence then comes from
  the segments), but a few short opposite segments never turn a recording MIXED.

Numbers (all from the same inference results)
  p_real / p_fake          the model's probabilities for the whole file (sum to 1)
  confidence               probability attached to the final label: the model's probability for that class when it
                           agrees, the time-weighted segment probability when the segments decide; None for MIXED
  composition              % of analysed speech time labelled REAL / FAKE (raw segment labels, silence excluded)
  counts                   number of REAL, FAKE and NO SPEECH regions
None of these is an accuracy: the held-out trust panel says how often calls like this were right.
"""

from __future__ import annotations

DEFAULTS = {
    "decision_p": 0.5,                  # E7a: FAKE at P(fake) >= 0.5
    "min_region_s": 0.5,                # shorter REAL / FAKE regions are isolated blips
    "min_class_s": 1.0,                 # a class needs this much meaningful speech to be present
    "mixed_min_share": 0.20,            # ... and this share of the analysed speech
    "mixed_min_share_supported": 0.10,  # ... or this share when the model verdict is that class
    "min_speech_s": 1.0,                # less analysed speech than this: the segments cannot decide
}
CLASSES = ("REAL", "FAKE")
SILENCE = "NO SPEECH"
_SLIDING = {"Real": "REAL", "Fake": "FAKE", "No speech": SILENCE}


def segment_regions(res: dict) -> tuple[list[dict], str | None]:
    """(regions as {label, start_s, end_s, p_fake}, source), exactly the blocks the segment card draws
    (ui.lab.blocks_of): the segment model's regions, else E7a's timeline grouped by adfd.timeline.segment_blocks."""
    tm = res.get("temporal")
    if tm and tm.get("regions"):
        return [{"label": r["label"], "start_s": float(r["start_s"]), "end_s": float(r["end_s"]),
                 "p_fake": r.get("p_fake")} for r in tm["regions"]], "segment model (0.16 s)"
    if res.get("per_second") and res.get("time_resolved"):
        from adfd.timeline import segment_blocks

        sb = segment_blocks(res["per_second"], res["duration_s"], res.get("step_s") or res["duration_s"],
                            res.get("local_window_s", 4.0), True)
        if sb["available"]:
            return [{"label": b["label"], "start_s": float(b["start_s"]), "end_s": float(b["end_s"]),
                     "p_fake": b["p_fake"]} for b in sb["blocks"]], f"model timeline ({sb['block_s']:g}-s blocks)"
    return [], None


def runs(regs: list[dict]) -> list[tuple[str, float]]:
    """Consecutive regions with one label merged: (label, duration) per run. Meaningful length is judged on runs."""
    out: list[list] = []
    for r in regs:
        d = max(0.0, r["end_s"] - r["start_s"])
        if out and out[-1][0] == r["label"]:
            out[-1][1] += d
        else:
            out.append([r["label"], d])
    return [(lab, d) for lab, d in out]


def classify(res: dict, **overrides) -> dict:
    """The final REAL / FAKE / MIXED block for one analysis result (see the module docstring)."""
    cfg = {**DEFAULTS, **overrides}
    regs, source = segment_regions(res)
    return combine(float(res["p_fake"]), regs, source, cfg)


def combine(p_fake: float, regs: list[dict], source: str | None, cfg: dict | None = None) -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    model = "FAKE" if p_fake >= cfg["decision_p"] else "REAL"
    secs = {k: 0.0 for k in CLASSES + (SILENCE,)}
    counts = {k: 0 for k in CLASSES + (SILENCE,)}
    meaningful = {k: 0.0 for k in CLASSES}
    isolated = {k: 0.0 for k in CLASSES}
    pweighted = {k: 0.0 for k in CLASSES}           # sum of (class probability x duration), for the segment confidence
    for r in regs:
        d = max(0.0, r["end_s"] - r["start_s"])
        lab = r["label"]
        if lab not in secs or d <= 0:
            continue
        secs[lab] += d
        counts[lab] += 1
        if lab in CLASSES:
            q = r.get("p_fake")
            if q is not None:
                pweighted[lab] += d * (q if lab == "FAKE" else 1.0 - q)
    for lab, d in runs(regs):
        if lab in CLASSES:
            (meaningful if d >= cfg["min_region_s"] else isolated)[lab] += d
    analysed = secs["REAL"] + secs["FAKE"]
    comp = {k: (100.0 * secs[k] / analysed if analysed else 0.0) for k in CLASSES}

    def present(k: str) -> bool:
        need = cfg["mixed_min_share_supported"] if k == model else cfg["mixed_min_share"]
        return meaningful[k] >= cfg["min_class_s"] and analysed > 0 and meaningful[k] / analysed >= need

    usable = source is not None and analysed >= cfg["min_speech_s"]
    pres = [k for k in CLASSES if present(k)] if usable else []
    if len(pres) == 2:
        label, basis = "MIXED", "segments"
    elif len(pres) == 1:
        label, basis = pres[0], "model + segments" if pres[0] == model else "segments"
    else:
        label, basis = model, "model"

    if label == "MIXED":
        conf, conf_src = None, None
    elif label == model:
        conf, conf_src = (p_fake if label == "FAKE" else 1.0 - p_fake), "model"
    else:                                           # the segments overrule the model: their own probability
        conf, conf_src = (pweighted[label] / secs[label] if secs[label] else None), "segments"

    seg_majority = None if not analysed else ("FAKE" if secs["FAKE"] > secs["REAL"] else "REAL")
    return {
        "label": label,
        "basis": basis,
        "model_verdict": model,
        "p_real": 1.0 - p_fake, "p_fake": p_fake,
        "confidence": conf, "confidence_source": conf_src,
        "segments_source": source,
        "segments_agree_with_model": None if seg_majority is None else seg_majority == model,
        "composition": {"REAL_pct": comp["REAL"], "FAKE_pct": comp["FAKE"],
                        "REAL_s": secs["REAL"], "FAKE_s": secs["FAKE"], "NO_SPEECH_s": secs[SILENCE],
                        "analysed_s": analysed},
        "meaningful_s": meaningful, "isolated_s": isolated,
        "counts": counts,
        "thresholds": {k: cfg[k] for k in DEFAULTS},
        "summary": _summary(label, basis, model, comp, meaningful, isolated, analysed, source, cfg),
    }


def _summary(label, basis, model, comp, meaningful, isolated, analysed, source, cfg) -> str:
    word = {"REAL": "REAL", "FAKE": "FAKE", "MIXED": "MIXED"}[label]
    if basis == "model":
        why = ("no segment analysis is available" if source is None else
               f"only {analysed:.1f} s of speech could be analysed" if analysed < cfg["min_speech_s"] else
               "no class has a meaningful share of the speech in the segments")
        txt = f"{word}: from the whole-recording model, because {why}."
    elif label == "MIXED":
        txt = (f"MIXED: meaningful real ({meaningful['REAL']:.1f} s) and fake ({meaningful['FAKE']:.1f} s) speech; "
               f"{comp['REAL']:.0f}% real / {comp['FAKE']:.0f}% fake of {analysed:.1f} s analysed.")
    else:
        other = "FAKE" if label == "REAL" else "REAL"
        txt = f"{word}: {comp[label]:.0f}% of {analysed:.1f} s analysed speech is {label}"
        if comp[other] > 0:
            txt += (f"; the {comp[other]:.0f}% {other} is too short or too small a share to make it MIXED "
                    f"({isolated[other]:.1f} s in isolated blips under {cfg['min_region_s']:g} s)")
        txt += "." if basis == "model + segments" else f"; the whole-recording model said {model}, the segments outweigh it."
    return txt
