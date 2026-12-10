"""Deterministic, resumable synthetic-speech generation.

A *plan* (JSONL) is generated first: every clip pre-assigned a voice,
speed, label and text with a seeded RNG. Generation then fills wav files
idempotently (existing files are skipped), so a Colab session that dies
mid-run resumes by re-running the same command. This mirrors the manifest
approach of community pipelines (e.g. wakeword-lab) — provenance you can
audit before training, not after.

Licence guardrails (see docs/RESEARCH.md licence audit):
- Kokoro-82M voices: Apache-2.0 — allowed.
- Piper voices: per-voice licence. Denylisted patterns below are refused
  outright; everything else must be checked against the voice's MODEL_CARD
  and recorded in the plan's ``license`` field.
- F5-TTS / XTTS outputs: refused (non-commercial / output-covering licences
  conflict with an Apache-2.0 open-weights release).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import Clip, write_wav16, write_manifest

DENIED_VOICE_SUBSTRINGS = (
    "lessac",       # Blizzard 2013 research-only licence
    "f5-tts", "f5tts", "xtts", "coqui",
)
ALLOWED_PIPER_HINT = "check each Piper voice MODEL_CARD; record licence in plan"


def voice_allowed(voice_id: str) -> tuple[bool, str]:
    v = voice_id.lower()
    if any(d in v for d in DENIED_VOICE_SUBSTRINGS):
        return False, f"voice {voice_id!r} is denylisted (licence conflicts with Apache-2.0 release)"
    return True, ""


def plan_clips(*, phrase: str, confusables: list[dict], n_positive: int,
               n_negative_per_confusable: int, voices: list[str], seed: int = 17,
               speeds: tuple[float, ...] = (0.9, 1.0, 1.0, 1.1)) -> list[dict]:
    rng = np.random.default_rng(seed)
    plan: list[dict] = []

    def add(text: str, label: int, weight: int = 1):
        voice = voices[int(rng.integers(0, len(voices)))]
        ok, why = voice_allowed(voice)
        if not ok:
            raise ValueError(why)
        idx = len(plan)
        plan.append({
            "id": f"{label}_{idx:06d}_{hashlib.md5(f'{seed}:{idx}:{text}'.encode()).hexdigest()[:8]}",
            "text": text, "label": label, "voice": voice,
            "speed": float(speeds[int(rng.integers(0, len(speeds)))]),
            "weight": weight,
            "license": "Apache-2.0 (Kokoro)" if voice.startswith("kokoro") else ALLOWED_PIPER_HINT,
        })

    for _ in range(n_positive):
        add(phrase, 1)
    for c in confusables:
        w = int(c.get("weight", 1))
        for _ in range(n_negative_per_confusable):
            add(c["text"], 0, weight=w)
    return plan


def write_plan(plan: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in plan:
            f.write(json.dumps(row) + "\n")


def load_plan(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _resample(x: np.ndarray, sr_in: int, sr_out: int = 16000) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    idx = np.arange(0, len(x), sr_in / sr_out)
    idx[-1] = min(idx[-1], len(x) - 1)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def generate_kokoro(plan: list[dict], out_dir: str | Path, device: str = "cuda") -> list[Clip]:
    """Generate with Kokoro-82M (Apache-2.0). Voice ids like 'af_heart'."""
    from kokoro import KPipeline  # optional dep: pip install 'wakeplus[synth-kokoro]'
    out_dir = Path(out_dir)
    clips: list[Clip] = []
    pipes: dict[str, object] = {}
    for row in plan:
        dest = out_dir / f"{row['id']}.wav"
        if not dest.exists():
            lang = row["voice"].split("_")[0][:1]  # a->en-us, b->en-gb, ...
            lang_code = {"a": "a", "b": "b", "j": "j", "z": "z", "e": "e",
                         "f": "f", "h": "h", "i": "i", "p": "p"}.get(lang, "a")
            if lang_code not in pipes:
                pipes[lang_code] = KPipeline(lang_code=lang_code, device=device)
            gen = pipes[lang_code](row["text"], voice=row["voice"], speed=row["speed"])
            audio = np.concatenate([g.audio for g in gen]).astype(np.float32)
            audio = _resample(audio, 24000)
            write_wav16(dest, audio)
        clips.append(Clip(str(dest), int(row["label"]), source="kokoro",
                          speaker=row["voice"], text=row["text"]))
    return clips


def generate_piper(plan: list[dict], out_dir: str | Path, voices_dir: str | Path) -> list[Clip]:
    """Generate with Piper per-voice ONNX models via the piper-tts API."""
    from piper import PiperVoice  # optional dep: pip install 'wakeplus[synth-piper]'
    out_dir, voices_dir = Path(out_dir), Path(voices_dir)
    clips: list[Clip] = []
    loaded: dict[str, object] = {}
    for row in plan:
        dest = out_dir / f"{row['id']}.wav"
        if not dest.exists():
            voice = row["voice"]
            model_path = voices_dir / f"{voice}.onnx"
            if voice not in loaded:
                loaded[voice] = PiperVoice.load(str(model_path), use_cuda=False)
            wav_bytes = b""
            # piper-tts streams raw PCM16 chunks
            chunks = loaded[voice].synth(row["text"], length_scale=1.0 / row["speed"])
            audio = np.concatenate([
                np.frombuffer(c.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                for c in chunks])
            write_wav16(dest, audio)
        clips.append(Clip(str(dest), int(row["label"]), source=f"piper:{row['voice']}",
                          speaker=row["voice"], text=row["text"]))
    return clips


def main():
    ap = argparse.ArgumentParser(description="WakePlus synthetic data: plan + generate")
    ap.add_argument("--phrases-config", default="configs/phrases.yaml")
    ap.add_argument("--out-dir", default="data/synth")
    ap.add_argument("--plan", default=None, help="plan JSONL (default: <out>/plan.jsonl)")
    ap.add_argument("--n-positive", type=int, default=20000)
    ap.add_argument("--n-negative-per-confusable", type=int, default=1000)
    ap.add_argument("--engine", choices=["kokoro", "piper"], default="kokoro")
    ap.add_argument("--voices", nargs="+", default=["af_heart", "am_michael", "bf_emma", "bm_george"])
    ap.add_argument("--voices-dir", default="data/piper-voices")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    import yaml
    phrases = yaml.safe_load(Path(args.phrases_config).read_text())
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    plan_path = Path(args.plan) if args.plan else out / "plan.jsonl"
    if plan_path.exists():
        plan = load_plan(plan_path)
        print(f"resuming existing plan: {len(plan)} clips")
    else:
        plan = plan_clips(phrase=phrases["phrase"], confusables=phrases["confusables"],
                          n_positive=args.n_positive,
                          n_negative_per_confusable=args.n_negative_per_confusable,
                          voices=args.voices, seed=args.seed)
        write_plan(plan, plan_path)
        print(f"wrote plan: {len(plan)} clips -> {plan_path}")
    if args.plan_only:
        return
    clips = (generate_kokoro(plan, out, device=args.device) if args.engine == "kokoro"
             else generate_piper(plan, out, voices_dir=args.voices_dir))
    write_manifest(out / "manifest.csv", clips)
    print(f"manifest: {len(clips)} clips -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
