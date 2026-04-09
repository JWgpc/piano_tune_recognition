from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from stage2.features import extract_cqt
from stage2.model import Stage2CrnnMultiTask


def top_k_active_notes(active_prob: torch.Tensor, k: int) -> list[dict]:
    note_conf = active_prob.max(dim=0).values
    values, indices = torch.topk(note_conf, k=min(k, note_conf.numel()))
    result = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        result.append({"midi": int(idx + 21), "score": float(round(score, 6))})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal inference for Stage2 CRNN piano model")
    parser.add_argument("audio_path", help="Path to wav/mp3 input")
    parser.add_argument("--checkpoint", default="best.pt", help="Path to checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--output", default="inference_result.json")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    cfg = checkpoint.get("config", {})

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = Stage2CrnnMultiTask(
        hidden_size=int(cfg.get("hidden_size", 192)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.2)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    features = extract_cqt(
        args.audio_path,
        sample_rate=int(cfg.get("sample_rate", 22050)),
        hop_length=int(cfg.get("hop_length", 256)),
        bins_per_semitone=int(cfg.get("bins_per_semitone", 3)),
        target_frames=int(cfg.get("target_frames", 96)),
    )

    x = torch.from_numpy(features).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        active_logits, onset_logits = model(x)
        active_prob = torch.sigmoid(active_logits[0]).cpu()
        onset_prob = torch.sigmoid(onset_logits[0]).cpu()

    active_mask = active_prob >= args.threshold
    onset_mask = onset_prob >= args.threshold

    active_midis = sorted({int(note + 21) for _, note in torch.nonzero(active_mask, as_tuple=False).tolist()})
    onset_midis = sorted({int(note + 21) for _, note in torch.nonzero(onset_mask, as_tuple=False).tolist()})

    payload = {
        "audio_path": str(Path(args.audio_path).resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "threshold": args.threshold,
        "active_midis": active_midis,
        "onset_midis": onset_midis,
        "top_active_notes": top_k_active_notes(active_prob, args.top_k),
    }

    out = Path(args.output)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote inference result to: {out.resolve()}")


if __name__ == "__main__":
    main()
