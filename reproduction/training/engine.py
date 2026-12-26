"""Train a dSprites baseline or time a short run with the same optimizer."""

import argparse
import math
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np
import torch

from .data import ARCHIVE_NAME, NUM_IMAGES, SHAPE_NAMES, DSprites
from .latents import CIRCLE_FAMILIES
from .losses import objective
from .model import LATENT_DIM, build_vae_from_config

BATCH_SIZE = 64
LEARNING_RATE = 1e-4
BETAS = {"vae": 1.0, "btcvae": 6.0, "dipvae-i": 1.0}
DIP_VAE_I_WEIGHTS = (10.0, 100.0)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable.")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def snapshot(terms: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: value.detach().item() for name, value in terms.items()}


def device_rng(device):
    if device.type == "mps":
        return torch.mps.get_rng_state()
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return None


def save_checkpoint(path, args, step, model, optimizer, rng, device, first):
    temporary = path.with_suffix(".partial")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": args,
        "step": step,
        "first_step": first,
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "device_rng": device_rng(device),
    }, temporary)
    temporary.replace(path)


def restore_checkpoint(path, config, model, optimizer, rng, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for field in ("model", "data", "device", "seed", "batch_size", "beta", "lr", "dip_weights",
                  "ccvae_dataset", "ccvae_alpha", "ccvae_kl_weight", "ccvae_label_sd",
                  "architecture", "ccvae_renderer", "ccvae_kl_estimator", "tc_reference_size", "rotation_max_rad",
                  "ccvae_fixed_x_scale"):
        if state["config"].get(field) != config.get(field):
            raise ValueError(f"Cannot resume with a different {field}.")
    if state["config"].get("latent_dim", LATENT_DIM) != config["latent_dim"]:
        raise ValueError("Cannot resume with a different latent dimension.")
    if state["config"].get("shape") != config.get("shape"):
        raise ValueError("Cannot resume with a different dSprites shape subset.")
    if tuple(state["config"].get("circle") or ()) != tuple(config.get("circle") or ()):
        raise ValueError("Cannot resume with different circular blocks.")
    if tuple(state["config"].get("multinoulli") or ()) != tuple(config.get("multinoulli") or ()):
        raise ValueError("Cannot resume with different Multinoulli blocks.")
    if state["config"]["pilot"]:
        raise ValueError("Pilot checkpoints use a separate update count.")
    step = state["step"]
    if step > config["steps"]:
        raise ValueError("Checkpoint is past the requested total step count.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if "numpy_rng" in state:
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        elif device.type == "cuda":
            torch.cuda.set_rng_state(state["device_rng"], device)
    else:
        # Earlier MPS checkpoints precede RNG serialization. Each step drew
        # one fixed-size image batch and one batch of Gaussian posterior noise.
        if device.type != "mps":
            raise ValueError("Legacy checkpoints can only be resumed on MPS.")
        rng.integers(NUM_IMAGES, size=(step, config["batch_size"]))
        torch.manual_seed(config["seed"])
        noise = torch.empty((config["batch_size"], config["latent_dim"]), device=device)
        for _ in range(step):
            noise.normal_()
    return step, state.get("first_step")


def run(args: argparse.Namespace, *, training_data=None, batch_objective=None) -> dict:
    batch_size = getattr(args, "batch_size", BATCH_SIZE)
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if (training_data is None) != (batch_objective is None):
        raise ValueError("Custom training data and objective must be supplied together.")
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    requested_tc_weight = getattr(args, "tc_weight", None)
    beta = BETAS[args.model] if requested_tc_weight is None else 1.0 + requested_tc_weight
    if not math.isfinite(beta) or beta < 1.0 or (requested_tc_weight is not None and requested_tc_weight < 0):
        raise ValueError("The additional TC weight must be finite and non-negative.")
    if args.model == "dipvae-i" and beta != 1.0:
        raise ValueError("DIP-VAE-I uses its covariance penalty with zero additional TC weight.")
    circles = getattr(args, "circle", ()) or ()
    multinoulli = getattr(args, "multinoulli", ()) or ()
    if (circles or multinoulli) and args.model == "dipvae-i":
        raise ValueError("DIP-VAE-I uses Gaussian latents. Choose vae or btcvae for other blocks.")
    latent_dim = getattr(args, "latent_dim", LATENT_DIM)
    model = build_vae_from_config(vars(args)).to(device)
    data = DSprites(args.data, shape=getattr(args, "shape", None)) if training_data is None else training_data
    learning_rate = getattr(args, "learning_rate", LEARNING_RATE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)
    config = {
        **vars(args), "data": str(args.data.resolve()) if args.data is not None else None,
        "output": str(args.output.resolve()),
        "device": str(device), "batch_size": batch_size, "beta": beta, "tc_weight": beta - 1.0,
        "latent_dim": latent_dim,
        "lr": learning_rate, "torch": str(torch.__version__), "numpy": np.__version__,
        "platform": platform.platform(),
    }
    dip_weights = DIP_VAE_I_WEIGHTS if args.model == "dipvae-i" else None
    if dip_weights is not None:
        config["dip_weights"] = dip_weights
    checkpoint_path = args.output / "latest.pt"
    log_path = args.output / "train.jsonl"
    start_step, first = 0, None
    if args.resume:
        start_step, first = restore_checkpoint(checkpoint_path, config, model, optimizer, rng, device)
        if start_step == args.steps:
            summary = args.output / "summary.json"
            if summary.is_file():
                return json.loads(summary.read_text())
            result = {
                "model": args.model, "device": str(device), "batch_size": batch_size,
                "steps": start_step, "resumed_from_step": start_step,
                "elapsed_seconds": None,
            }
            summary.write_text(json.dumps(result, indent=2) + "\n")
            return result
        if log_path.is_file():
            lines = [line for line in log_path.read_text().splitlines()
                     if json.loads(line)["step"] <= start_step]
            recovered_log = log_path.with_suffix(".partial")
            recovered_log.write_text("".join(line + "\n" for line in lines))
            recovered_log.replace(log_path)
        print(f"Resuming from step {start_step}", flush=True)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def train_step():
        batch = data.sample(rng, batch_size)
        optimizer.zero_grad(set_to_none=True)
        if batch_objective is None:
            images = batch.to(device)
            terms = objective(images, model(images), beta, dip_weights=dip_weights)
        else:
            images, labels = (part.to(device) for part in batch)
            terms = batch_objective(images, model(images), labels)
        terms["loss"].backward()
        optimizer.step()
        return terms

    if args.pilot:
        first = snapshot(train_step())
        for _ in range(args.warmup - 1):
            train_step()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    mps_driver_bytes = 0
    start = perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        terms = train_step()
        if not args.pilot and step == 1:
            first = snapshot(terms)
        if device.type == "mps":
            mps_driver_bytes = max(mps_driver_bytes, torch.mps.driver_allocated_memory())
        if not args.pilot and (step % args.log_every == 0 or step == args.steps):
            scores = snapshot(terms)
            with log_path.open("a") as log:
                log.write(json.dumps({"step": step, **scores}, allow_nan=False) + "\n")
            print(f"step {step:>6}   reconstruction={scores['reconstruction_nll']:.2f}", flush=True)
        if not args.pilot and step % args.checkpoint_every == 0:
            save_checkpoint(checkpoint_path, config, step, model, optimizer, rng, device, first)
    synchronize(device)
    elapsed = perf_counter() - start
    last = snapshot(terms)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "model": args.model, "device": str(device), "batch_size": batch_size,
        "warmup_steps": args.warmup if args.pilot else 0,
        "steps": args.steps, "elapsed_seconds": elapsed,
        "resumed_from_step": start_step,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_process_rss_mib": rss * (1 if sys.platform == "darwin" else 1024) / 2**20,
        "first_step": first, "last_step": last,
    }
    session_steps = args.steps - start_step
    result["ms_per_step"] = elapsed * 1000 / session_steps
    result["images_per_second"] = batch_size * session_steps / elapsed
    if device.type == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    elif device.type == "mps":
        sampled_bytes = max(mps_driver_bytes, torch.mps.driver_allocated_memory())
        result["max_sampled_mps_driver_mib"] = sampled_bytes / 2**20
    completed_updates = args.steps + (args.warmup if args.pilot else 0)
    save_checkpoint(checkpoint_path, config, completed_updates, model, optimizer, rng, device, first)
    summary = args.output / "summary.partial"
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary.replace(args.output / "summary.json")
    return result
