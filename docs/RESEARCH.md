# WakePlus research notes

Design rationale, literature synthesis, licence audit, measured prototype
findings, and roadmap. Written Dec 2026. Claims below are tied to the cited
sources; local measurements are from this repository's test suite / smoke runs
and are labelled as such.

## 1. Landscape: why a new engine can win

**OpenWakeWord** (dscripka) — mel → frozen Google TFHub speech embedding
(96-dim per 80 ms, 16 frames stacked) → small FCN/RNN head. Positives 100%
synthetic (Piper TTS); negatives ~30k h stated for full models (2,000 h
ACAV100M features + an 11.3 h false-positive validation set — DiPCo, Santa
Barbara Corpus, reverberated MUSDB — redistributed on HF). Targets <0.5 FA/h,
<5% FRR; optional Speex NS and Silero VAD. Strengths: trivial custom-model
training, shared backbone. Weakness: the frozen front-end caps accuracy —
anything it discards is unrecoverable (community pipeline analysis
[Dethon/openwakeword-training](https://github.com/Dethon/openwakeword-training)
links this to loud-music false rejects). Beats Porcupine on its Alexa test
with explicit small-sample caveats.

**microWakeWord** (OHF-Voice, for ESPHome) — 40-feature PCAN/AGC preprocessor
every 10 ms; streaming MixedNet/Inception; INT8 TFLite-Micro on ESP32.
Checkpoint selection is lexicographic: ambient FA/h first, then accuracy.
This codebase adopts that selection rule. Its toolchain (TF/Keras) and
finicky training are the opening for a PyTorch-native successor with the
same deployment target.

**Porcupine** (Picovoice) — closed commercial engine; vendor benchmark uses
LibriSpeech test-clean background + DEMAND noise @10 dB, accuracy at
1 FA/10 h, Pi 5 CPU. Closed weights/data make independent verification
impossible — WakePlus's counter-move is a frozen, public DET harness
(`wakeplus.eval`, `scripts/benchmark.py`) run on identical audio.

**Efficient-backbone literature**
- *BC-ResNet* (Kim et al., Interspeech 2021): broadcasted residual learning
  (2D freq conv → pool freq → 1D temporal conv → broadcast back) + SSN.
  τ=1: 9.2k params, 96.9% Speech Commands v2; τ=8: 321k, 98.7%.
- *RepCNN* (Kundu et al., Interspeech 2024): train multi-branch, fuse to one
  branch for inference. ~15k params: 1.66% FRR @3 FA/h (matches BC-ResNet),
  10× faster, ½ peak memory on iPhone Xs. → WakePlus Micro backbone.
- *MDTC/WeKws* (2022): causal multi-scale depthwise temporal conv +
  refined max-pooling loss (learns phrase-end without alignment);
  33–53% relative FRR reduction vs DS-TCN @0.5/1 FA/h. → loss design.
- *Sub-8-bit QAT* (Google/E2E networks, 2022): INT8 parity on DET with
  ~3× CPU, ~4× memory savings at 250k params. → export target; WakePlus v1
  ships dynamic INT8 ONNX (measured below) with QAT fine-tuning as Phase 2.

**Teacher/pretraining literature**
- Foundation encoders as KWS features (MSLA, ICON 2024): Whisper > WavLM >
  wav2vec2 > HuBERT for open-vocabulary KWS (97.1 vs 93.2/89.3/89.4 AUC).
  Too large always-on → use as offline teachers (`pretrain.py` extractors).
- SSL pretraining on simulated noisy data (WavLM recipe; "Noise-Robust
  Keyword Spotting through SSL Pretraining", 2024) improves noise robustness.
- *MFA-KWS* (2025): CTC + Token-and-Duration Transducer, frame-asynchronous
  decoding; SOTA on Hey Snips at 0.05 FA/h (99.80% recall @1 FA/h).
- *DS/DMA-KWS* (2025–26): two-stage (streaming CTC phoneme search →
  Query-by-Text phoneme-matcher verifier) + dual data scaling
  (460→1,460 h ASR; ~155k anchor classes): LibriPhrase-Hard 97.85% AUC /
  6.13% EER; Hey Snips zero-shot ≈ fully-supervised. → WakePlus Phase-2
  custom-phrase verifier; v1 proves the fixed-phrase student first.
- *LLM-Synth4KWS* (Interspeech 2025): LLM-generated confusable keywords +
  TTS synthesis improves confusable AUC by 11.3%. → `confusables.py` +
  weighted confusable synthesis in `synth.py`.
- Personalised second stage: speaker verification after a candidate trigger
  cut FA/h 0.395→0.035 (−91%) in one study but raised FRR in multi-talker
  noise; Apple Personalized Hey Siri uses 5-shot explicit + implicit
  enrolment (cap 40 vectors). → opt-in soft gate only, never default.

## 2. WakePlus design decisions (defaults locked)

Phrase **"Hey WakePlus"** (bare "WakePlus" also trained as a variant);
both tiers in v1; English only; Apache-2.0 release; training on Colab Pro
(L4 default — student training is dataloader/augmentation-bound, not
GPU-bound; A100 reserved for Stage-2b teacher embedding extraction).

Training recipe pinned to evidence: focal BCE on max-pooled logits
(WeKws), top-K hardest-negative mining (RepCNN), negative-weight ramp
1→200 (OpenWakeWord-style; configurable), frame-auxiliary loss at clip end,
lexicographic checkpointing (microWakeWord), multi-condition augmentation
(RIR + noise −5…20 dB + SpecAugment; realistic RIRs beat single-coefficient
image-source by 35.8% relative in far-field KWS, `pyroomacoustics` study),
confusable oversampling, and a mined-false-positive second round.

Evaluation gates (release blockers, on held-out *real* far-field/noisy data,
3 seeds): Edge FRR ≤2% @0.5 FA/h and ≤5% @0.05 FA/h, Micro FRR ≤5% @0.5 FA/h
at ≤80 KB INT8, and strictly better than an OpenWakeWord head trained on
identical data at the same operating points (`scripts/benchmark.py`).
1 FA/h alone is not accepted as evidence — it is saturated on clean sets.

## 3. Measured prototype findings (this repo, local CPU smoke)

These are pipeline measurements, **not** wake-word accuracy claims (smoke
data is procedural chirps; no release weights exist yet).

- `pytest`: 12 passed — offline/streaming mel parity for arbitrary chunking
  (incl. 1-sample first chunk), BC-ResNet & RepCNN causality, RepCNN
  re-parameterisation equivalence (fused vs training graph, eval mode),
  DET/FA counting, confusable ranking, synth-plan determinism + licence
  guard, pretrain→backbone-init transfer, distill loss, 2-epoch train smoke.
- Params: Micro RepCNN τ=1 = **9,505**; Edge BC-ResNet τ=4 = **245,873**.
- ONNX mel-in FP32 matches PyTorch to max abs diff **3.0e-8** (verified in
  `export.py`); FP32 file 59 KB for Micro. Dynamic INT8 file was *larger*
  (85 KB) at this tiny scale — quantisation overhead dominates below
  ~100k params, so ship INT8 where the runtime (ESP32/ARM) benefits or
  after QAT, not by default. Recorded honestly in `export_report.json`.
- Smoke training (3 epochs, toy data) runs end-to-end via CLI; loss falls
  (0.48→0.33) — pipeline verification only.

## 4. Deviations forced by streaming causality / tooling (important)

1. **SSN is non-causal in the paper.** BC-ResNet's SubSpectralNorm
   normalises each sub-band over the whole utterance, leaking future frames
   into earlier outputs (caught by this repo's causality test). WakePlus
   uses a per-frame causal SSN variant (normalise over channels×sub-band
   at time *t*). Expect a possible small accuracy cost vs paper SSN — this
   is an ablation to measure, and the alternative (windowed SSN inside the
   trailing-context detector) is a Phase-2 experiment.
2. **Wav-in ONNX export is blocked** by the current PyTorch ONNX exporter
   (dynamic-length `unfold` and complex `stft` both unsupported, verified
   locally on torch 2.15). The canonical shipping graph is therefore
   **mel-in**, with hosts computing the identical `LogMel` in Python/C —
   exactly how OpenWakeWord structures its mel→embedding ONNX split.
   `export.py --wav-in` attempts it and records the failure in
   `export_report.json` instead of crashing the mel export.
3. **TFLite-Micro conversion is mechanical-only** (`scripts/export_tflite.py`,
   requires TF): microWakeWord's validated streaming-state conversion
   (valid-padding training graph → ring-buffer streaming graph) must be
   replicated and measured on ESP32-S3 before any Micro claim.

## 5. Licence audit (release-blocking)

| Source | Use in WakePlus | Licence posture |
|---|---|---|
| Kokoro-82M + voices | Primary synthetic positives/confusables | Apache-2.0 code+weights — clean for Apache-2.0 release |
| Piper voices | Optional extra voices | Engine GPL-3.0; **per-voice** dataset licence. Only commercially-usable voices, recorded per-clip in the plan. `lessac` (Blizzard research-only) denylisted in code |
| F5-TTS weights / XTTS | **Excluded** | CC-BY-NC / outputs-covering — would taint an Apache release; denylisted in code |
| LibriSpeech, Common Voice, Speech Commands, MUSAN, WHAM!, DEMAND | Pretrain/eval/negative corpora (downloaded by the user, not redistributed) | Respective open licences (CC-BY / CC0 / research terms) — redistribute manifests + download scripts, not audio |
| DiPCo, Santa Barbara, MUSDB | FP validation audio (user-downloaded) | As released by owners; same no-redistribution rule |
| Qualcomm Keyword dataset, Hey Snips | Eval reference only | Restricted/research terms — do not redistribute or train release weights on them without checking terms |

Rule: every synthetic clip's plan row carries its voice licence; a release
must be regenerable from plans + manifests + download scripts alone.

## 6. Colab execution notes

Pro sessions are ~12 h with unpublished, dynamic compute-unit limits;
A100 burns units far faster than L4. Hence: stage-resumable scripts, plans
generated before synthesis, checkpoints pushed to a private HF repo per
stage, data as shards/tarballs (not thousands of small Drive files), L4
default. The notebook encodes this; `torchrun`-style multi-GPU is
unnecessary at student scale — spend units on augmentation throughput,
teacher extraction, and the hard-negative mining round instead.

## 7. Roadmap (post-v1, in priority order)

1. Real crowd validation set (50+ speakers, far-field) + benchmark vs
   OpenWakeWord/Porcupine on identical audio; publish DET or don't claim.
2. CTC-phoneme pretraining (LibriPhrase-style anchors) replacing/augmenting
   SpeechCommands multiclass pretrain (`pretrain.py`).
3. QAT fine-tune + on-device ESP32-S3/Pi-5 latency/power; TFLite streaming conversion.
4. Zero-shot user-defined verifier (DS-KWS-style two-stage phoneme matcher)
   for custom phrases without retraining.
5. Opt-in speaker-gated personalisation (candidate-only second stage).
6. Multilingual (Kokoro covers 8 languages) and dysarthria/child-voice
   fine-tunes with subgroup reporting.

## References

- OpenWakeWord — https://github.com/dscripka/openWakeWord
- microWakeWord — https://github.com/OHF-Voice/micro-wake-word
- Picovoice wake-word benchmark — https://picovoice.ai/docs/benchmark/wake-word
- BC-ResNet — https://arxiv.org/abs/2106.04140
- RepCNN — https://arxiv.org/html/2406.02652
- WeKws (MDTC) — https://arxiv.org/abs/2210.16743
- DS-KWS dual data scaling — https://arxiv.org/html/2510.10740v1
- LLM-Synth4KWS — Interspeech 2025 (isca-archive)
- Kokoro/Piper/F5 licence comparison — https://www.codesota.com/guides/tts-models (verify against each model card before release)
- Colab resource limits — https://research.google.com/colaboratory/faq.html
