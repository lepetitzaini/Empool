"""One disposable training step and a validation forward pass per prepared config."""
import time

import torch

from _dataset_cli import run
from Lefschetz.Model import check_deterministic
from Lefschetz.Training import Stats, build_model, build_optimizer, optimization_step, per_graph_loss, resolve_device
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
    optimizer = build_optimizer(cfg, model)
    batch = next(iter(loader(data, "train", cfg.batch_size, shuffle=True, seed=cfg.seed)))
    batch.complex.validate()
    batch = batch.to(device)
    if cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    stats = Stats()
    optimization_step(model, batch, cfg, data.info, stats, optimizer, validate_gradients=True)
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
    train = stats.mean()
    return dict(smoke=dict(device=str(device), torch_version=str(torch.__version__), seed=cfg.seed,
                           train_size=len(batch), validation_size=len(val), train=train,
                           gradient_norm=train["gradient_norm"], val_map_loss=float(val_loss), step_seconds=elapsed,
                           train_input_bytes=batch_bytes(batch), peak_train_cuda_bytes=peak))


if __name__ == "__main__":
    run(__doc__, smoke)
