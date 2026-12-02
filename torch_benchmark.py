"""Compare a CPU PyTorch network on the same holdout split."""

import json

from maintenance import load, transform
from sklearn.metrics import average_precision_score


def benchmark(readings, labels):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    matrix = torch.tensor(transform(readings), dtype=torch.float32)
    target = torch.tensor(labels, dtype=torch.float32)
    train_end = len(matrix) * 6 // 10
    test_start = len(matrix) * 8 // 10
    if set(labels[:train_end]) != {0, 1} or set(labels[test_start:]) != {0, 1}:
        raise ValueError("train and test partitions must contain both classes")
    train_rows = matrix[:train_end]
    center = train_rows.mean(dim=0)
    scale = train_rows.std(dim=0, unbiased=False).clamp_min(1e-6)
    train_x = (train_rows - center) / scale
    train_y = target[:train_end]
    network = nn.Sequential(nn.Linear(matrix.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.015)
    weight = (len(train_y) - train_y.sum()) / train_y.sum()
    objective = nn.BCEWithLogitsLoss(pos_weight=weight)
    for _ in range(120):
        optimizer.zero_grad()
        loss = objective(network(train_x).flatten(), train_y)
        loss.backward()
        optimizer.step()
    network.eval()
    with torch.no_grad():
        scores = network((matrix[test_start:] - center) / scale).flatten().sigmoid().tolist()
    return {
        "average_precision": average_precision_score(labels[test_start:], scores),
        "test_rows": len(scores),
    }


if __name__ == "__main__":
    x, y, fingerprint = load()
    print(json.dumps({"source_sha256": fingerprint, **benchmark(x, y)}, indent=2))
