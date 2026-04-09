from __future__ import annotations

import numpy as np

from .constants import (
    DEFAULT_BINS_PER_SEMITONE,
    DEFAULT_HOP_LENGTH,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TIME_FRAMES,
    PIANO_KEY_COUNT,
    PIANO_MIDI_MIN,
)

try:
    import librosa
except ImportError:  # pragma: no cover - dependency may not be installed yet
    librosa = None


def require_librosa() -> None:
    if librosa is None:
        raise RuntimeError(
            "librosa is not installed. Install project dependencies before running Stage 2 training."
        )


def resize_time_axis(features: np.ndarray, target_frames: int) -> np.ndarray:
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features, got shape={features.shape}")

    current_frames = features.shape[1]
    if current_frames == target_frames:
        return features.astype(np.float32, copy=False)
    if current_frames <= 1:
        return np.repeat(features, target_frames, axis=1).astype(np.float32, copy=False)

    old_positions = np.linspace(0.0, 1.0, num=current_frames, dtype=np.float32)
    new_positions = np.linspace(0.0, 1.0, num=target_frames, dtype=np.float32)
    resized = np.empty((features.shape[0], target_frames), dtype=np.float32)
    for bin_index in range(features.shape[0]):
        resized[bin_index] = np.interp(new_positions, old_positions, features[bin_index]).astype(np.float32)
    return resized


def extract_cqt(
    audio_path: str,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    bins_per_semitone: int = DEFAULT_BINS_PER_SEMITONE,
    target_frames: int = DEFAULT_TIME_FRAMES,
) -> np.ndarray:
    require_librosa()

    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty or unreadable: {audio_path}")

    bins_per_octave = bins_per_semitone * 12
    cqt = librosa.cqt(
        audio,
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.midi_to_hz(PIANO_MIDI_MIN),
        n_bins=PIANO_KEY_COUNT * bins_per_semitone,
        bins_per_octave=bins_per_octave,
    )
    magnitude = np.abs(cqt)
    log_cqt = librosa.amplitude_to_db(magnitude, ref=np.max)
    clipped = np.clip(log_cqt, a_min=-80.0, a_max=0.0)
    normalized = (clipped + 80.0) / 80.0
    return resize_time_axis(normalized.astype(np.float32), target_frames)
