# Stage2 CRNN Minimal Migration Package

## Contents
- `best.pt`: best checkpoint
- `training_summary.json`: training summary and config
- `stage2/`: minimal model + constants + feature extraction
- `infer.py`: minimal standalone inference entrypoint
- `requirements.txt`: runtime dependencies

## Quick Start
```bash
pip install -r requirements.txt
python infer.py /path/to/audio.wav --checkpoint best.pt --device auto --output result.json
```
