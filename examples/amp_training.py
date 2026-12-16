"""
Train a segmentation model with automatic mixed precision (AMP).

AMP runs most of the forward and backward pass in a 16-bit floating point type
(float16 or bfloat16) and keeps the weights and the optimizer state in float32.
On GPUs with tensor cores this usually trains faster and needs less memory,
with the same accuracy.

Only three things change compared to a float32 training loop:

1. the forward pass and the loss run inside ``torch.autocast``;
2. with float16, a ``torch.amp.GradScaler`` scales the loss so that small
   gradients do not underflow (bfloat16 has the range of float32 and needs no
   scaler);
3. the loss is computed in float32 (``logits.float()``) for numerical safety.

The script trains a binary Unet on the Oxford-IIIT Pet dataset (downloaded on
the first run, about 800 MB) and reports, for each precision, the time per
epoch, the peak GPU memory and the validation IoU.

Usage:

    python examples/amp_training.py --precision fp16
    python examples/amp_training.py --compare        # fp32, fp16 and bf16

bfloat16 needs a GPU with compute capability 8.0 or higher (Ampere or newer);
on older GPUs it is skipped.
"""

import argparse
import statistics
import time

import torch
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.datasets import SimpleOxfordPetDataset

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", default="data/oxford_pet")
    parser.add_argument("--precision", choices=list(DTYPES), default="fp16")
    parser.add_argument(
        "--compare", action="store_true", help="train once in each precision"
    )
    parser.add_argument("--arch", default="Unet")
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def bf16_supported():
    # torch.cuda.is_bf16_supported() also returns True when bfloat16 is only
    # emulated; check for native support (Ampere or newer) instead.
    return torch.cuda.get_device_capability()[0] >= 8


class SegmentationModel(torch.nn.Module):
    """Normalize uint8 images on the GPU, then run the smp model."""

    def __init__(self, arch, encoder_name):
        super().__init__()
        params = smp.encoders.get_preprocessing_params(encoder_name)
        self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
        self.model = smp.create_model(
            arch, encoder_name=encoder_name, encoder_weights="imagenet", classes=1
        )

    def forward(self, image):
        image = (image.float() / 255.0 - self.mean) / self.std
        return self.model(image)


def train(args, precision, train_loader, valid_loader, device):
    torch.manual_seed(args.seed)
    dtype = DTYPES[precision]
    use_amp = precision != "fp32"

    model = SegmentationModel(args.arch, args.encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    # The scaler is only needed for float16; when disabled it is a no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    torch.cuda.reset_peak_memory_stats(device)
    epoch_times = []
    for epoch in range(args.epochs):
        model.train()
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                logits = model(image)
            loss = loss_fn(logits.float(), mask)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - start)

        iou = evaluate(model, valid_loader, device, dtype, use_amp)
        print(
            f"[{precision}] epoch {epoch + 1}/{args.epochs}: "
            f"loss {loss.item():.4f}, valid IoU {iou:.4f}, "
            f"{epoch_times[-1]:.1f} s"
        )

    # The first epoch includes cuDNN autotuning and data loader start-up.
    timed = epoch_times[1:] or epoch_times
    return {
        "precision": precision,
        "epoch_s": statistics.median(timed),
        "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        "valid_iou": iou,
    }


@torch.inference_mode()
def evaluate(model, loader, device, dtype, use_amp):
    model.eval()
    stats = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).long()
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
            logits = model(image)
        pred = (logits.float().sigmoid() > 0.5).long()
        stats.append(smp.metrics.get_stats(pred, mask, mode="binary"))
    tp, fp, fn, tn = (torch.cat(s) for s in zip(*stats))
    return smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro").item()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This example needs a CUDA GPU.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    SimpleOxfordPetDataset.download(args.data_dir)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(
        SimpleOxfordPetDataset(args.data_dir, "train"),
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    valid_loader = DataLoader(
        SimpleOxfordPetDataset(args.data_dir, "valid"), **loader_kwargs
    )

    precisions = list(DTYPES) if args.compare else [args.precision]
    results = []
    for precision in precisions:
        if precision == "bf16" and not bf16_supported():
            print(f"Skipping bf16: {torch.cuda.get_device_name()} has no native bf16.")
            continue
        results.append(train(args, precision, train_loader, valid_loader, device))

    print(f"\nGPU: {torch.cuda.get_device_name()}, torch {torch.__version__}")
    print(f"{args.arch} + {args.encoder}, batch size {args.batch_size}, 256x256")
    print(f"{'precision':>9} {'s/epoch':>8} {'peak GB':>8} {'IoU':>7}")
    for r in results:
        print(
            f"{r['precision']:>9} {r['epoch_s']:>8.1f} "
            f"{r['peak_mem_gb']:>8.2f} {r['valid_iou']:>7.4f}"
        )


if __name__ == "__main__":
    main()
