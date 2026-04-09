from pathlib import Path
import wave
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_realistic_piano import render_note_pcm

out_path = ROOT / 'examples' / 'rendered_c4.wav'
pcm = render_note_pcm(midi=60, duration_sec=1.5, target_sample_rate=22050)

with wave.open(str(out_path), 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(22050)
    wav.writeframes(pcm)

print(f'wrote: {out_path.resolve()}')
