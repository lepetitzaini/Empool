"""One disposable training step and a validation forward pass per prepared config."""
import time

import torch

from _dataset_cli import run
from Lefschetz.Model import check_deterministic
from Lefschetz.Training import Stats, build_model, per_graph_loss, resolve_device, train_step
from Lefschetz.data import loader
from Lefschetz.data.audit import batch_bytes


def smoke(data, cfg, args):
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(cfg, data.info).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batch = next(iter(loader(data, "train", cfg.batch_size, shuffle=True, seed=cfg.seed)))
    batch.complex.validate()
    batch = batch.to(device)
    if cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    stats = Stats()
    loss = train_step(model, batch, cfg, data.info, stats)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip or float("inf"), error_if_nonfinite=True)
    if norm == 0:
        raise ValueError("all training gradients are zero or missing")
    optimizer.step()
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    val = next(iter(loader(data, "val", cfg.eval_batch_size))).to(device)
    model.eval()
    with torch.no_grad():
        check_deterministic(model, val.complex, val.x)
        pred = model(val.complex, val.x, mode="map").prediction
        val_loss = per_graph_loss(pred, val.y, data.info.loss).mean()
        if not torch.isfinite(val_loss) or not torch.isfinite(pred).all():
            raise ValueError("nonfinite validation output")
    return dict(smoke=dict(device=str(device), torch_version=str(torch.__version__), seed=cfg.seed,
                           train_size=len(batch), validation_size=len(val), train=stats.mean(),
                           gradient_norm=float(norm), val_map_loss=float(val_loss), step_seconds=elapsed,
                           train_input_bytes=batch_bytes(batch), peak_train_cuda_bytes=peak))


if __name__ == "__main__":
    run(__doc__, smoke)
