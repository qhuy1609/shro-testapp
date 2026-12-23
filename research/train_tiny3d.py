from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / "research"))

if __package__:
    from .tiny3d import Tiny3DFallNet
else:
    from tiny3d import Tiny3DFallNet


def sample_indices(count, length):
    return np.linspace(0, count - 1, length).astype(int)


def clip_array(frames):
    return np.transpose(np.stack(frames).astype(np.float32) / 255.0, (3, 0, 1, 2))


def optimizer_for(model, lr=2e-4):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


class ClipDataset(Dataset):
    def __init__(self, root: Path, clip_length: int = 24, size: int = 112, mode: str = "rgb"):
        self.clip_length = clip_length
        self.size = size
        self.mode = mode
        self.samples = []
        for label_name, label in (("non_fall", 0), ("fall", 1)):
            for path in (root / label_name).glob("*.*"):
                if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                    self.samples.append((path, label))
        if not self.samples:
            raise ValueError(f"No clips found under {root}/fall and {root}/non_fall")

    def __len__(self):
        return len(self.samples)

    def _read(self, path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (self.size, self.size))
            if self.mode == "silhouette":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        if not frames:
            raise ValueError(f"Empty clip: {path}")
        indices = sample_indices(len(frames), self.clip_length)
        return clip_array([frames[i] for i in indices])

    def __getitem__(self, index):
        path, label = self.samples[index]
        return torch.from_numpy(self._read(path)), torch.tensor(label, dtype=torch.long)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)
            prediction = model(clips).argmax(1)
            correct += int((prediction == labels).sum())
            total += labels.numel()
    return correct / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--mode", choices=["rgb", "silhouette"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=315)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = ClipDataset(args.data / "train", mode=args.mode)
    val = ClipDataset(args.data / "val", mode=args.mode)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = Tiny3DFallNet(input_channels=3).to(device)
    optimiser = optimizer_for(model)
    criterion = nn.CrossEntropyLoss()
    best = 0.0
    run_dir = ROOT / "research" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(clips), labels)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.item()))
        accuracy = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "val_accuracy": accuracy}
        history.append(record)
        print(record)
        if accuracy > best:
            best = accuracy
            torch.save({"model": model.state_dict(), "mode": args.mode}, run_dir / "best.pt")

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation accuracy: {best:.3f}")


if __name__ == "__main__":
    main()
