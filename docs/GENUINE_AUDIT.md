# Why genuine phone recordings get modest REAL scores from E7a, and how to measure it

Status (2026-12-05): **investigation from the stored results; no new measurements yet.** The model weights and the
datasets are not in the development container, so nothing below was run on new audio. The audit script
(`scripts/evaluation/genuine_audit.py`) produces the measurements; run it before changing anything.

## The case

One genuine 14-s phone recording (MP3): P(real) 64.4%, trust "very low/low". Segment model: mostly REAL, a quiet
noise tail labelled FAKE (since fixed: background noise is now NO SPEECH).

## What the stored results already show

| Evidence | Source | What it means |
|---|---|---|
| Trained on 2,580 genuine clips from **20 studio speakers** (ASVspoof 2019 LA), calibrated on the same corpus's dev | `docs/MODEL_CARD.md` | No phone, laptop or noisy-room speech in training or calibration: a verified data gap. |
| E7a training augmentation: RawBoost + gain only; **no codec, resampling or background-noise augmentation** | `configs/experiments/e7a_wavlm_crnn.yaml` | Nothing taught it that MP3/AAC artefacts or room noise are not evidence of synthesis. |
| On degraded dev copies, precision for SYNTHETIC drops while its recall stays ~99%: Opus 10 kb/s 84.2%, MP3 19 kb/s 97.4%, white noise 5 dB 89.5% (clean 99.6%), at the dev EER threshold rather than the app's 50% line | `experiments/e7a_wavlm_crnn_s42__robustdev/summary.md` | Compression and noise push **genuine** speech towards SYNTHETIC. Same direction as the phone case. |
| In-the-Wild genuine speech called SYNTHETIC: 6.7–7.6% (ASVspoof eval genuine: 0.1%) | `experiments/error_analysis_e7a/`, `experiments/reliability/e7a_wavlm_crnn_s42.md` | Real-world genuine recordings are flagged ~70× more often than studio ones. |
| Accuracy at 60–70% confidence: 48% (ASVspoof eval), 53% (In-the-Wild) | `experiments/error_analysis_e7a/` | A 64% REAL score is close to a coin flip for this model. The "low" trust label is correct. |
| Calibration: P = sigmoid(0.706·z − 0.001), fitted on clean + 10 degraded dev conditions; ECE In-the-Wild 7.3% → 5.0% | `experiments/reliability/e7a_wavlm_crnn_s42.md` | Calibration is not the cause: undoing it, the case's raw P(real) is ~70%, still near the line. |
| E7b (E7a fine-tuned on In-the-Wild train + MP3/Opus/telephone/resampling augmentation): In-the-Wild EER 10.7% → 2.65%, ASVspoof eval 6.22% → 7.29%, DEEP-VOICE fake recall per recording 50% → 19.6% | `experiments/e7b_wavlm_crnn_itw_s42/summary.md` | Real-world data helps genuine/real-world speech but **costs fake detection** elsewhere. Retraining is a trade-off, not a free fix. |
| Verdict = mean of all 4-s windows inside the region within 40 dB of the loudest frame | `src/adfd/inference.py` | On noisy phone audio, windows that are mostly background noise enter the verdict. Training clips (studio, trimmed) never had such windows. Effect size unmeasured. |

## Diagnosis

- **Primary: data distribution.** Genuine phone speech (codec, small microphone, room noise, AGC / noise
  suppression) is outside E7a's training data, and the stored degradation results show those conditions move
  genuine speech towards SYNTHETIC.
- **Contributing, unmeasured: preprocessing.** Noise-only windows inside the 40-dB region are averaged into the
  verdict.
- **Not the cause: calibration** (well behaved on In-the-Wild; the raw score is near the line too), **the
  frontend** (it displays the backend's numbers), **the 0.5 threshold**.
- **Model performance is the honest ceiling:** the trust panel's "low" is the measured accuracy at that score.

## Protocol (run on the machine with the checkpoint)

1. Collect genuine recordings from **speakers who are not you alone**: at least 10 speakers, phone + laptop +
   a clean reference (WAV/FLAC from a good microphone), quiet room / noisy room / outdoors, read and spontaneous
   speech, the phone's own format (M4A/MP3) and a WAV export. Add fakes too (TTS / voice cloning of the same
   speakers) — REAL precision, AUC, EER and any calibration need both classes.
2. `python scripts/evaluation/genuine_audit.py --template recordings/ > audit.csv`, fill in label / speaker /
   device / environment / style / split (speaker-disjoint val and test).
3. `python scripts/evaluation/genuine_audit.py --manifest audit.csv --degrade --out experiments/genuine_audit`
4. Read `experiments/genuine_audit/audit.md`: which group has low P(real) / high false-synthetic rate; which
   controlled degradation moves the logit most; how much the speech-windows-only diagnostic changes the verdict.

## Decision rules (what evidence justifies which change)

| If the audit shows | Minimal correction | Trade-off |
|---|---|---|
| Noise-only windows move genuine files' P(real) materially (diagnostic) and ASVspoof / In-the-Wild EER do not get worse when re-scored the same way | Exclude windows with < 50% speech from the verdict mean (noise-floor detector), as for the segment display | Changes the validated scoring path: re-run `evaluate.py` on ASVspoof eval and In-the-Wild before shipping |
| Calibration error on a speaker-disjoint phone val/test set (real **and** fake) is high and `--calibrate` lowers test ECE/Brier | Install the refitted (a, b) for the app | Recalibrating on one domain can worsen another: check ASVspoof dev/eval ECE as well |
| Codec / noise degradations dominate (large Δlogit, flips) | Fine-tune E7a with codec + noise + resampling augmentation (as E7b) **and** add genuine phone speech with speaker-disjoint splits | E7b's history: real-world genuine accuracy up, DEEP-VOICE fake recall down. Must be re-evaluated on all test sets, including fakes |
| None of the above | No change; the low confidence is the model's real uncertainty and the trust panel already says so | – |

Not acceptable: lowering the decision threshold, scaling probabilities towards REAL, or fitting calibration on
genuine files only. Each makes genuine files look more confident by making fakes pass more often.
