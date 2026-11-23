"""Rebuild the studio's A/B example using parallel SLT/BDL audio, without a user model."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import starter_tts
import voice
import voice_profile


def main():
    # The two speakers read the same texts under matching corpus identifiers.
    training_ids = [3, 11, 23, 38, 51, 69]
    pairs = [
        tuple((ROOT / "corpus" / speaker / "wav" / f"arctic_a{number:04d}.wav").read_bytes()
              for speaker in ("slt", "bdl")) for number in training_ids
    ]
    profile, report = voice_profile.fit_pairs(pairs)
    line = "Nice to meet you. Where are you from?"
    baseline = starter_tts.synthesize(line)
    adapted = voice_profile.apply(profile, baseline)
    before, after = [voice._decode(clip) for clip in (baseline, adapted)]
    both = np.concatenate((before, np.zeros(int(.75 * voice.RATE)), after))
    (ROOT / "static" / "voice-demo.wav").write_bytes(voice._wav(both))
    print(f"{report['train_phrases']} paired sentences, demonstration {len(both)/voice.RATE:.1f} s.")


if __name__ == "__main__":
    main()
