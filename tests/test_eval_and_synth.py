import numpy as np
import pytest

from wakeplus.confusables import generate_confusables, phoneme_distance
from wakeplus.eval import det_table, frr_at_fa
from wakeplus.inference import activations_from_probs
from wakeplus.synth import plan_clips, voice_allowed


def test_activations_refractory():
    probs = np.zeros(300, dtype=np.float32)
    probs[10:20] = 0.9
    probs[40:50] = 0.9   # within 1 s refractory at 100 fps (hop 0.01)
    probs[250:260] = 0.9
    ev = activations_from_probs(probs, hop_sec=0.01, threshold=0.5,
                                refractory_sec=1.0, smoothing=1)
    assert [e["frame"] for e in ev] == [10, 250]


def test_det_frr_at_far():
    pos = np.array([0.99, 0.95, 0.8, 0.4])
    neg = [(np.zeros(36000, dtype=np.float32), 360.0)]  # 0.1 h of silence: FAR 0
    rows = det_table(pos, neg, thresholds=np.array([0.5, 0.9]), hop_sec=0.01, smoothing=1)
    r = frr_at_fa(rows, 0.05)
    assert r["frr"] == 0.25  # only the 0.4 peak missed at thr 0.5


def test_confusable_ranking():
    ranked = generate_confusables("Hey WakePlus")
    texts = [r["text"] for r in ranked]
    assert "hey wake up" in texts or "wake up" in texts
    assert phoneme_distance("Hey WakePlus", "Hey wake up") <= phoneme_distance(
        "Hey WakePlus", "set a timer")


def test_synth_plan_deterministic_and_licence_guard():
    kw = dict(phrase="Hey WakePlus", confusables=[{"text": "Hey wake up", "weight": 2}],
              n_positive=5, n_negative_per_confusable=3, voices=["af_heart"], seed=7)
    a, b = plan_clips(**kw), plan_clips(**kw)
    assert a == b and len(a) == 8
    ok, _ = voice_allowed("kokoro-af_heart"); assert ok
    ok, why = voice_allowed("en_US-lessac-medium"); assert not ok and "denylist" in why
    with pytest.raises(ValueError):
        plan_clips(**{**kw, "voices": ["en_US-lessac-medium"]})
