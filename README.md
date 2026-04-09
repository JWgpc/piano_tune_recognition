# piano_tune_recognition

A minimal piano tune recognition project containing:

- a Stage 2 CRNN piano note recognition model
- bundled realistic piano sample WAV assets covering the full 88-key piano range via mapped source samples
- a lightweight synthesis/rendering script that generates piano note audio from the bundled samples

## Project layout

- `model/` — minimal inference package, model code, checkpoint, and config summary
- `assets/realistic-piano/` — bundled piano sample WAV files
- `scripts/render_realistic_piano.py` — sample-based note renderer using project-relative paths
- `configs/piano_88_key_midi_map.json` — 88-key label map
- `configs/piano_88_key_sample_path_map.json` — label-to-sample path map

## Install

Recommended: create a conda env first.

```bash
conda create -n piano_tune_recognition python=3.11 -y
conda activate piano_tune_recognition
pip install -r model/requirements.txt
```

## Inference

```bash
python model/infer.py /path/to/audio.wav --checkpoint model/best.pt --device auto --output result.json
```

Outputs include:

- `active_midis`
- `onset_midis`
- `top_active_notes`

## Piano sample rendering

The renderer uses the bundled realistic piano WAV files and can pitch-shift from the nearest mapped root sample when needed.

Example import:

```python
from scripts.render_realistic_piano import render_note_pcm

pcm_bytes = render_note_pcm(midi=60, duration_sec=1.5, target_sample_rate=22050)
```

## Notes

- The recognition model is packaged for inference, not full training reproduction.
- The sample asset folder contains the realistic piano sample set used by the renderer.
- `configs/piano_88_key_sample_path_map.json` documents how all 88 piano labels map to the bundled samples.
