from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REALISTIC_PIANO_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'realistic-piano'
CHROMATIC_NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def create_my_piano_file_name(note_name: str, octave_marker: str = '', *, prefix: str = '', lowercase: bool = False) -> str:
    letter = note_name[0]
    accidental = note_name[1:] if len(note_name) > 1 else ''
    accidental_suffix = '_sharp' if accidental == '#' else accidental
    return f"{prefix}{letter.lower() if lowercase else letter}{octave_marker}{accidental_suffix}"


def create_my_piano_samples(start_midi: int, *, prefix: str = '', octave_marker: str = '', lowercase: bool = False, note_names: list[str] | None = None) -> list[dict]:
    names = note_names or CHROMATIC_NOTE_NAMES
    return [
        {
            'root_note': start_midi + index,
            'path': REALISTIC_PIANO_DIR / f"{create_my_piano_file_name(note_name, octave_marker, prefix=prefix, lowercase=lowercase)}.wav",
        }
        for index, note_name in enumerate(names)
    ]


REALISTIC_PIANO_SAMPLES = [
    *[
        {'root_note': 21, 'path': REALISTIC_PIANO_DIR / f"{create_my_piano_file_name('A', '2')}.wav"},
        {'root_note': 22, 'path': REALISTIC_PIANO_DIR / f"{create_my_piano_file_name('A#', '2')}.wav"},
        {'root_note': 23, 'path': REALISTIC_PIANO_DIR / f"{create_my_piano_file_name('B', '2')}.wav"},
    ],
    *create_my_piano_samples(24, prefix='_', octave_marker='1'),
    *create_my_piano_samples(36, prefix='_'),
    *create_my_piano_samples(48, lowercase=True),
    *create_my_piano_samples(60, lowercase=True, octave_marker='1'),
    *create_my_piano_samples(72, lowercase=True, octave_marker='2', note_names=CHROMATIC_NOTE_NAMES[:9]),
    *create_my_piano_samples(84, lowercase=True, octave_marker='3'),
    *create_my_piano_samples(96, lowercase=True, octave_marker='4'),
    {'root_note': 108, 'path': REALISTIC_PIANO_DIR / f"{create_my_piano_file_name('C', '5', lowercase=True)}.wav"},
]


@dataclass
class PcmSample:
    sample_rate: int
    audio: np.ndarray


_SAMPLE_CACHE: dict[int, PcmSample] = {}


def pick_nearest_sample_root(midi: int) -> int:
    roots = [entry['root_note'] for entry in REALISTIC_PIANO_SAMPLES]
    return min(roots, key=lambda root: abs(root - midi))


def _resample_array(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    duration = len(audio) / float(src_rate)
    dst_length = max(1, int(round(duration * dst_rate)))
    src_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    dst_positions = np.linspace(0.0, 1.0, num=dst_length, endpoint=False)
    return np.interp(dst_positions, src_positions, audio).astype(np.float32)


def _pitch_shift_by_resample(audio: np.ndarray, semitone_offset: int) -> np.ndarray:
    if len(audio) == 0 or semitone_offset == 0:
        return audio
    ratio = 2 ** (semitone_offset / 12.0)
    new_length = max(1, int(round(len(audio) / ratio)))
    src_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    dst_positions = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
    return np.interp(dst_positions, src_positions, audio).astype(np.float32)


def load_sample(root_note: int) -> PcmSample:
    cached = _SAMPLE_CACHE.get(root_note)
    if cached:
        return cached

    match = next((entry for entry in REALISTIC_PIANO_SAMPLES if entry['root_note'] == root_note), None)
    if not match or not match['path'].exists():
        raise FileNotFoundError(f'Missing realistic piano sample for root note {root_note}: {match}')

    with wave.open(str(match['path']), 'rb') as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        if sample_width != 2:
            raise ValueError(f'Unsupported sample width: {sample_width}')
        raw = wav.readframes(wav.getnframes())

    audio = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    sample = PcmSample(sample_rate=sample_rate, audio=audio.astype(np.float32))
    _SAMPLE_CACHE[root_note] = sample
    return sample


def render_note_pcm(midi: int, duration_sec: float, target_sample_rate: int, velocity_scale: float = 1.0) -> bytes:
    root = pick_nearest_sample_root(midi)
    sample = load_sample(root)
    audio = sample.audio.copy()

    if sample.sample_rate != target_sample_rate:
        audio = _resample_array(audio, sample.sample_rate, target_sample_rate)

    semitone_offset = midi - root
    if semitone_offset:
        audio = _pitch_shift_by_resample(audio, semitone_offset)

    target_length = max(1, int(round(duration_sec * target_sample_rate)))
    if len(audio) >= target_length:
        audio = audio[:target_length]
    else:
        audio = np.pad(audio, (0, target_length - len(audio)))

    fade_len = min(max(1, target_length // 6), int(target_sample_rate * 0.03))
    if fade_len > 0:
        fade = np.linspace(1.0, 0.0, num=fade_len, endpoint=True, dtype=np.float32)
        audio[-fade_len:] *= fade

    audio *= velocity_scale
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype('<i2')
    return pcm.tobytes()
