"""Train/evaluate BMCL from an existing IMG or Gaussian-CDL checkpoint.

Run from the IMG repository root. The original backbone is evaluated once per
split; only a small router is trained. No base-model file is overwritten.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model.bmcl import (
    ROUTES, BMCLRouter, boundary_log_probs, joint_log_scores, iou_grid,
    expected_quality, route_features, route_loss, mixture_log_scores,
    decoded_ious,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("oracle", "train", "test"), required=True)
    p.add_argument("--checkpoint", required=True, help="existing IMG .t7 weight file")
    p.add_argument("--config", help="configs.json (default: alongside checkpoint)")
    p.add_argument("--dataset-cache", help="optional exact processed dataset .pkl")
    p.add_argument("--save-dir", help="override configs.json processed dataset directory")
    p.add_argument("--router", help="router output (train) or input (test) .pt")
    p.add_argument("--trust-router-checkpoint", action="store_true",
                   help="allow legacy pickle loading only for a router you created/trust")
    p.add_argument("--split", choices=("train", "val", "test"), default=None,
                   help="oracle/test split (defaults: oracle=val, test=test)")
    p.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    p.add_argument("--batch-size", type=int, default=None, help="IMG inference batch size")
    p.add_argument("--router-batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--val-fraction", type=float, default=None,
                   help="video-disjoint router validation fraction when official val is absent")
    p.add_argument("--report", help="write JSON metrics to this file")
    p.add_argument("--overwrite", action="store_true", help="allow replacing a router output")
    a = p.parse_args()
    if a.mode in ("train", "test") and not a.router:
        p.error("--router is required in train/test mode")
    if a.mode == "train" and a.split is not None:
        p.error("train uses only train and val; do not set --split")
    if a.mode == "train" and Path(a.router).exists() and not a.overwrite:
        p.error("router output exists; pick another path or explicitly use --overwrite")
    if a.batch_size is not None and a.batch_size <= 0:
        p.error("--batch-size must be positive")
    if a.epochs <= 0 or a.router_batch_size <= 0 or a.hidden_dim <= 0:
        p.error("epochs, router batch size and hidden dimension must be positive")
    if not math.isfinite(a.lr) or a.lr <= 0 or not math.isfinite(a.temperature) or a.temperature <= 0:
        p.error("learning rate and temperature must be finite and positive")
    if not 0 <= a.dropout < 1:
        p.error("--dropout must be in [0,1)")
    if a.val_fraction is not None and not 0 < a.val_fraction < 1:
        p.error("--val-fraction must be in (0,1)")
    return a


def read_weights(path):
    # Older PyTorch releases do not accept weights_only; use it when available.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_router_checkpoint(path, trust=False):
    """Prefer a restricted load; only opt in to legacy pickle for trusted files."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, TypeError) as exc:
        if not trust:
            raise RuntimeError(
                "This PyTorch version cannot safely deserialize the router checkpoint. "
                "If you generated this file yourself or trust its source, rerun with "
                "--trust-router-checkpoint. Do not use that option for unknown files."
            ) from exc
        print("Loading explicitly trusted legacy router checkpoint.", flush=True)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("router checkpoint must be a dictionary")
    if "metadata_json" in payload:
        # JSON avoids float opcodes unsupported by older weights-only unpicklers.
        meta = json.loads(payload["metadata_json"])
        if not isinstance(meta, dict) or "router_state" in meta or "router_state" not in payload:
            raise ValueError("invalid router metadata/state")
        return dict(meta, router_state=payload["router_state"])
    return payload


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(args):
    config_path = Path(args.config) if args.config else Path(args.checkpoint).parent / "configs.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {config_path}; supply the checkpoint's --config")
    with config_path.open(encoding="utf-8") as f:
        configs = SimpleNamespace(**json.load(f))
    if args.save_dir:
        configs.save_dir = args.save_dir
    if args.batch_size is not None:
        configs.batch_size = args.batch_size
    if not hasattr(configs, "suffix"):
        configs.suffix = None
    return configs


def load_img_data(configs, dataset_cache):
    # Reuse the exact datasets, preprocessing and feature paths used in main.py.
    from util.data_util import (
        load_i3d_video_features, load_internvideo_features,
        load_video_clip_sf_features, load_audio_features, fix_json, load_pickle,
    )
    from util.data_gen import gen_or_load_dataset
    from util.data_gen_iv2 import gen_or_load_dataset_iv2

    task, visual = configs.task, configs.visual_features
    text_features = None
    if task in ("charades", "charadesAM"):
        root = Path("data/features/charades")
        audio = load_audio_features(str(root / "audio"), None, mode="PANN")
        if visual == "i3d":
            video, audio = load_i3d_video_features(str(root / "i3d_video"), configs.max_pos_len, audio)
            shape = "feature_shapes_i3d_v.json"
        elif visual == "clip+sf":
            video, audio, text_features = load_video_clip_sf_features(
                str(root / "clip_features"), configs.max_pos_len, audio)
            shape = "feature_shapes_clip_v.json"
        elif visual == "iv2":
            video, audio, text_features = load_internvideo_features(
                str(root / "iv2_features"), configs.max_pos_len, audio)
            shape = "feature_shapes_iv2_v.json"
        else:
            raise ValueError(f"unsupported Charades visual features: {visual}")
    elif task == "activitynet" and visual == "i3d":
        root = Path("data/features/activitynet")
        audio = load_audio_features(str(root / "audio/VGGish.pickle"), None, mode="VGGish")
        video, audio = load_i3d_video_features(str(root / "i3d_video"), configs.max_pos_len, audio)
        shape = "feature_shapes_i3d_v.json"
    else:
        raise ValueError(f"unsupported IMG combination: {task}/{visual}")

    if dataset_cache:
        dataset = load_pickle(dataset_cache)
    else:
        new_json, old_json = fix_json(str(root / shape), str(root / "feature_shapes_a.json"))
        generator = gen_or_load_dataset_iv2 if visual == "iv2" else gen_or_load_dataset
        # Some older non-IV2 dataset generators do not support a custom suffix.
        if visual != "iv2" and configs.suffix is not None:
            raise ValueError("custom suffix: supply the exact processed --dataset-cache .pkl")
        dataset = generator(configs, new_json, old_json)

    for key, size_key in (("word_size", "n_words"), ("char_size", "n_chars")):
        previous = getattr(configs, key, None)
        if previous is not None and previous != dataset[size_key]:
            raise ValueError(f"dataset vocabulary mismatch: checkpoint {key}={previous}, "
                             f"dataset {size_key}={dataset[size_key]}; use its exact cache")
        setattr(configs, key, dataset[size_key])
    return dataset, video, audio, text_features


def video_split(records, fraction, seed):
    """Disjoint by video ID, not by individual text query."""
    vids = sorted({r["vid"] for r in records})
    if len(vids) < 2:
        raise ValueError("router train/val split requires at least two training videos")
    random.Random(seed).shuffle(vids)
    nval = max(1, min(len(vids) - 1, round(len(vids) * fraction)))
    val_ids = set(vids[:nval])
    return ([r for r in records if r["vid"] not in val_ids],
            [r for r in records if r["vid"] in val_ids])


def split_records(dataset, fraction, seed):
    if dataset.get("val_set"):
        return dataset["train_set"], dataset["val_set"], "official validation"
    train, val = video_split(dataset["train_set"], fraction, seed)
    return train, val, "video-disjoint subset of original training data (router validation only)"


def load_base(configs, dataset, text_features, checkpoint, device):
    from model.IMGNet import IMGNet, IMGNet4VLM
    cls = IMGNet if text_features is None else IMGNet4VLM
    model = cls(configs=configs, word_vectors=dataset["word_vector"])
    state = read_weights(checkpoint)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if isinstance(state, dict) and state and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def make_loader(records, video, audio, text_features, configs):
    from util.data_loader import get_test_loader
    if not records:
        raise ValueError("selected split is empty")
    # Test collator returns the records and boundary data without saliency labels.
    return get_test_loader(dataset=records, video_features=video,
                           audio_features=audio, text_features=text_features, configs=configs)


def normalized_gt(records, lengths, device):
    # Same clip discretization as IMG's index_to_time and actual GT timestamps.
    values = []
    for r, length in zip(records, lengths.tolist()):
        if int(r["v_len"]) != int(length):
            raise ValueError(f"video {r['vid']}: record v_len={r['v_len']} != feature length={length}; "
                             "check feature shapes and dataset cache")
        duration = float(r["duration"])
        start, end = float(r["s_time"]), float(r["e_time"])
        if not all(math.isfinite(x) for x in (duration, start, end)) or duration <= 0:
            raise ValueError(f"invalid timestamp/duration for video {r['vid']}")
        # Permit tiny metadata rounding errors, not large out-of-video annotations.
        if start < -1e-5 * duration or end > duration * (1 + 1e-5) or start > end:
            raise ValueError(f"invalid ground-truth span for video {r['vid']}: {start}, {end}, {duration}")
        values.append([max(0.0, min(1.0, start / duration)),
                       max(0.0, min(1.0, end / duration))])
    return torch.tensor(values, device=device, dtype=torch.float32)


@torch.no_grad()
def collect(model, loader, device, training=False):
    """One frozen IMG pass, cache small CPU tensors, not O(T^2) joint maps."""
    from util.runner_utils import convert_length_to_mask
    batches = []
    model.eval()
    for data in tqdm(loader, desc="cache frozen IMG predictions"):
        records, v, lengths, a, t, t_lengths, words, chars, _, _ = data
        v, a = v.to(device), a.to(device)
        mask = convert_length_to_mask(lengths.to(device))
        if t is None:
            words, chars = words.to(device), chars.to(device)
            result = model(words, chars, v, mask, a, words.ne(0).float(), 1)
        else:
            text_mask = convert_length_to_mask(t_lengths.to(device))
            result = model(v, mask, a, t.to(device), text_mask, 1)
        s_av, e_av, s_v, e_v = result[:4]
        lp = boundary_log_probs(s_v, e_v, s_av, e_av, mask)
        joint = joint_log_scores(lp, mask)
        features = route_features(lp, mask, joint, result[-1])
        gt = normalized_gt(records, lengths, device)
        if not torch.isfinite(features).all():
            raise ValueError("non-finite routing features")
        if training:
            quality = expected_quality(joint, iou_grid(mask, gt))
            batches.append({"features": features.cpu(), "quality": quality.cpu()})
        else:
            batches.append({"features": features.cpu(), "log_probs": lp.cpu(),
                            "mask": mask.bool().cpu(), "gt": gt.cpu()})
    return batches


def metrics(ious):
    ious = torch.cat(ious).float()
    return {
        "n": ious.numel(),
        "R1@0.3": 100 * ious.ge(0.3).float().mean().item(),
        "R1@0.5": 100 * ious.ge(0.5).float().mean().item(),
        "R1@0.7": 100 * ious.ge(0.7).float().mean().item(),
        "mIoU": 100 * ious.mean().item(),
    }


@torch.no_grad()
def evaluate(batches, device, router=None):
    names = list(ROUTES) + ["oracle_same_branch", "oracle_four_routes", "uniform_mixture"]
    if router is not None:
        names.append("BMCL")
        router.eval()
    all_ious = {name: [] for name in names}
    weights = []
    hybrid_gain = []
    for batch in batches:
        p, mask = batch["log_probs"].to(device), batch["mask"].to(device)
        grid = iou_grid(mask, batch["gt"].to(device))
        joint = joint_log_scores(p, mask)
        candidates = decoded_ious(joint, grid)
        for k, name in enumerate(ROUTES):
            all_ious[name].append(candidates[:, k].cpu())
        same = candidates[:, [0, 3]].max(dim=1).values
        four = candidates.max(dim=1).values
        all_ious["oracle_same_branch"].append(same.cpu())
        all_ious["oracle_four_routes"].append(four.cpu())
        hybrid_gain.append((four > same + 1e-6).float().cpu())
        uniform = p.new_zeros((p.shape[0], len(ROUTES)))
        all_ious["uniform_mixture"].append(
            decoded_ious(mixture_log_scores(joint, uniform), grid).cpu())
        if router is not None:
            logits = router(batch["features"].to(device))
            weights.append(logits.softmax(-1).cpu())
            all_ious["BMCL"].append(
                decoded_ious(mixture_log_scores(joint, logits), grid).cpu())
    out = {"metrics": {name: metrics(xs) for name, xs in all_ious.items()},
           "hybrid_oracle_improved_percent": 100 * torch.cat(hybrid_gain).mean().item()}
    if weights:
        mean_weights = torch.cat(weights).mean(0).tolist()
        out["mean_route_weights"] = dict(zip(ROUTES, mean_weights))
    return out


def print_report(report):
    print(f"{'route':<25} {'R1@0.3':>8} {'R1@0.5':>8} {'R1@0.7':>8} {'mIoU':>8}")
    for name, m in report["metrics"].items():
        print(f"{name:<25} {m['R1@0.3']:8.2f} {m['R1@0.5']:8.2f} "
              f"{m['R1@0.7']:8.2f} {m['mIoU']:8.2f}")
    print("Hybrid routes strictly improve over same-branch oracle on "
          f"{report['hybrid_oracle_improved_percent']:.2f}% of samples.")
    if "mean_route_weights" in report:
        print("Mean BMCL route weights:", report["mean_route_weights"])


def save_router(path, router, meta):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in router.state_dict().items()}
    # Older PyTorch zip writers reject dot-prefixed file paths. Use a normal
    # temporary filename and a binary stream to keep saving compatible.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix="bmcl-", suffix=".pt", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            torch.save({"metadata_json": json.dumps(meta), "router_state": state}, f)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    args = parse_args()
    base = Path(args.checkpoint)
    if not base.is_file():
        raise FileNotFoundError(base)
    # Guard the user's trained checkpoint and configuration from accidental writes.
    config_path = Path(args.config) if args.config else base.parent / "configs.json"
    protected = {base.resolve(), config_path.resolve()}
    if args.dataset_cache:
        protected.add(Path(args.dataset_cache).resolve())
    if args.mode == "train" and Path(args.router).resolve() in protected:
        raise ValueError("router output must not overwrite base/config/dataset files")
    if args.report and (Path(args.report).resolve() in protected
                        or (args.router and Path(args.report).resolve() == Path(args.router).resolve())):
        raise ValueError("report must have a separate output path")
    configs = load_config(args)
    saved = read_router_checkpoint(args.router, args.trust_router_checkpoint) if args.mode == "test" else None
    base_hash = sha256_file(base) if args.mode != "oracle" else None
    identity = {"task": configs.task, "visual_features": configs.visual_features,
                "max_pos_len": configs.max_pos_len}
    if saved is not None:
        if saved.get("format_version") != 1 or tuple(saved.get("routes", ())) != ROUTES:
            raise ValueError("unsupported router checkpoint")
        if saved["base_sha256"] != base_hash or saved["model_config"] != identity:
            raise ValueError("router was trained with a different base checkpoint/config")
    if saved is not None and args.batch_size is None:
        configs.batch_size = saved["inference_batch_size"]
    seed = args.seed if args.seed is not None else (
        saved["seed"] if saved is not None else (getattr(configs, "seed", None) or 515))
    fraction = args.val_fraction if args.val_fraction is not None else (
        saved["val_fraction"] if saved is not None else 0.1)
    random.seed(seed)
    torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    dataset, video, audio, text = load_img_data(configs, args.dataset_cache)
    train_records, val_records, val_source = split_records(dataset, fraction, seed)
    print("Router validation:", val_source)
    model = load_base(configs, dataset, text, base, device)

    def cache(records, training=False):
        # IMG's SlotAttention samples random slots even in eval mode. Reset
        # the seed for each split, so oracle-val and train-val see the same
        # frozen predictions for the same seed/batch size and environment.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return collect(model, make_loader(records, video, audio, text, configs), device, training)

    if args.mode == "train":
        train_cache = cache(train_records, training=True)
        val_cache = cache(val_records)
        # Release frozen backbone and feature dictionaries before router training.
        del model, video, audio, text, dataset
        if device.type == "cuda":
            torch.cuda.empty_cache()
        train_features = torch.cat([b["features"] for b in train_cache])
        train_quality = torch.cat([b["quality"] for b in train_cache])
        del train_cache
        train_loader = DataLoader(TensorDataset(train_features, train_quality),
                                  batch_size=args.router_batch_size, shuffle=True)
        torch.manual_seed(seed)
        router = BMCLRouter(args.hidden_dim, args.dropout).to(device)
        optim = torch.optim.AdamW(router.parameters(), lr=args.lr)
        best = (-1.0, -1.0)
        best_report = None
        for epoch in range(1, args.epochs + 1):
            router.train()
            total = 0.0
            for f, q in train_loader:
                optim.zero_grad()
                loss = route_loss(router(f.to(device)), q.to(device), args.temperature)
                loss.backward()
                optim.step()
                total += loss.item() * f.shape[0]
            report = evaluate(val_cache, device, router)
            bmcl = report["metrics"]["BMCL"]
            score = (bmcl["R1@0.7"], bmcl["mIoU"])
            print(f"epoch {epoch:03d}: loss={total / len(train_features):.6f}, "
                  f"val R1@0.7={score[0]:.2f}, mIoU={score[1]:.2f}", flush=True)
            if score > best:
                best = score
                best_report = dict(report, best_epoch=epoch, split="val", validation_source=val_source)
                save_router(args.router, router, {
                    "format_version": 1, "routes": list(ROUTES), "base_sha256": base_hash,
                    "model_config": identity, "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout, "temperature": args.temperature,
                    "seed": seed, "val_fraction": fraction, "best_epoch": epoch,
                    "inference_batch_size": configs.batch_size,
                })
        report = best_report
        print(f"Saved best validation router: {args.router}")
    else:
        split = args.split or ("val" if args.mode == "oracle" else "test")
        records = {"train": train_records, "val": val_records, "test": dataset["test_set"]}[split]
        batches = cache(records)
        router = None
        if saved is not None:
            router = BMCLRouter(saved["hidden_dim"], saved["dropout"]).to(device)
            router.load_state_dict(saved["router_state"], strict=True)
        report = dict(evaluate(batches, device, router), split=split,
                      validation_source=val_source)

    report.update(mode=args.mode, task=configs.task, visual_features=configs.visual_features,
                  seed=seed, val_fraction=fraction, inference_batch_size=configs.batch_size)
    print_report(report)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("Report:", path)


if __name__ == "__main__":
    main()
