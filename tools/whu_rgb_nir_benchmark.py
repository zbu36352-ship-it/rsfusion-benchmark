"""WHU RGB+NIR baselines on the existing batch16 training runtime."""
import argparse
from contextlib import ExitStack, contextmanager
import copy
import fcntl
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml
from rsbench_innovation import model as fusion_model, runtime
from rsbench_innovation.flops import measure, require_complete
from rsbench_unimodal import model as single_model
from rsbench_unimodal.data import SingleModalDataset
from work.potsdam_rgb_nir_adapter import AddInnovationBaseline, MeanInnovationBaseline
import work.potsdam_rgb_nir_adapter as elementwise

COHORT = "WHU_RGB_NIR_SEED100_104_B16_V1"
SEEDS = (100, 101, 102, 103, 104)
METHODS = {
    "concat": "concat_r18_fpn64",
    "nir": "nir_single_r18_fpn64",
    "add": "add_r18_fpn64",
    "mean": "mean_r18_fpn64",
}
WAIVER = {
    "authorization": "inherited_user_recipe",
    "scope": COHORT,
    "reason": "Use the same no-pilot protocol as the referenced single-modality suite.",
}
BASELINE_MODULE = "rsbench_innovation.whu_rgb_nir_elementwise"


def configurations():
    data = yaml.safe_load((ROOT / "configs/whu_rgb_nir/data.yaml").read_text())
    entries = {}
    for seed in SEEDS:
        directory = "unimodal" if seed == 100 else "unimodal_multiseed"
        template = ROOT / f"configs/{directory}/whu_rgb_seed{seed}_b16.yaml"
        base = yaml.safe_load(template.read_text())
        for method in METHODS if seed == 100 else ("concat", "nir"):
            cfg = copy.deepcopy(base)
            cfg.update(copy.deepcopy(data))
            cfg.update(
                dataset="WHUOPTSAR_RGB_NIR",
                experiment_cohort=COHORT,
                protocol_version=COHORT,
                method=METHODS[method],
                auxiliary_modality="NIR",
                input_modality="nir" if method == "nir" else "rgb+nir",
                adaptation_status="SINGLE_ENCODER_EXACT_COMMON_FPN64" if method == "nir"
                    else "FOUR_STAGE_FEATURE_FUSION_NO_FEEDBACK",
                recipe_status="USER_WAIVED_PILOT",
                pilot_waiver=copy.deepcopy(WAIVER),
                source_recipe=str(template),
            )
            if method != "nir":
                cfg["fusion_interface_widths"] = list(fusion_model.WIDTHS)
            entries[f"{method}_seed{seed}"] = cfg
    return entries


def validate(cfg):
    method = cfg.get("method")
    seed = cfg.get("seed")
    if type(seed) is not int or seed not in SEEDS or type(cfg.get("init_seed")) is not int or cfg["init_seed"] != seed:
        raise ValueError("Expected matching integer seed/init_seed 100–104")
    if method not in METHODS.values() or (method in (METHODS["add"], METHODS["mean"]) and seed != 100):
        raise ValueError("Unregistered method/seed combination")
    required = {k: v for k, v in single_model.RECIPE.items() if k not in ("seed", "init_seed")}
    required.update(
        classes=7, strict_scene=True, dataset="WHUOPTSAR_RGB_NIR",
        experiment_cohort=COHORT, protocol_version=COHORT,
        protocol="WHU_OFFICIAL_TEST_SCENE_HOLDOUT_V1", purpose="benchmark",
        auxiliary_modality="NIR", mechanism={"image_size": 256},
        input_modality="nir" if method == METHODS["nir"] else "rgb+nir",
        label_map={0: 255, **{i: i - 1 for i in range(1, 8)}, 255: 255},
    )
    for key, expected in required.items():
        if cfg.get(key) != expected:
            raise ValueError(f"WHU RGB+NIR recipe mismatch: {key}")
    return cfg


class NIRModel(single_model.SingleModalModel):
    @property
    def encoders(self):
        # The existing FLOPs recorder excludes the encoder using this attribute.
        return self.encoder


def build(cfg):
    validate(cfg)
    if cfg["method"] == METHODS["nir"]:
        # The original single-encoder constructor is reused with our own validation.
        with patch.object(single_model, "validate_config", validate):
            result = NIRModel(cfg)
    else:
        # Register the same Add/Mean implementations already used in Potsdam RGB+NIR.
        baselines = {
            METHODS["add"]: ("whu_rgb_nir_elementwise", AddInnovationBaseline.__name__),
            METHODS["mean"]: ("whu_rgb_nir_elementwise", MeanInnovationBaseline.__name__),
        }
        with (
            patch.dict(sys.modules, {BASELINE_MODULE: elementwise}),
            patch.dict(fusion_model.BASELINES, baselines),
            patch.object(fusion_model, "validate_config", validate),
        ):
            result = fusion_model.InnovationModel(cfg)
        result.identity["initial_backbone_hashes"]["nir"] = result.identity["initial_backbone_hashes"].pop("sar")
    result.identity.update(track=COHORT, dataset=cfg["dataset"],
                           input_modality=cfg["input_modality"],
                           training_objective="common dense CE over valid pixels",
                           scope="WHU RGB+NIR baseline")
    return result


@contextmanager
def install_runtime():
    original_loader = runtime.make_loader
    original_source_lock = runtime.source_lock

    def make_loader(cfg, split, epoch=0):
        if cfg["input_modality"] == "nir":
            with patch.object(runtime, "PairedDataset", SingleModalDataset):
                return original_loader(cfg, split, epoch)
        return original_loader(cfg, split, epoch)

    def prepare_training(cfg, pilot, skip_pilot=False):
        validate(cfg)
        if pilot or not skip_pilot or cfg.get("pilot_waiver") != WAIVER:
            raise ValueError("Use the registered no-pilot WHU RGB+NIR recipe")
        return cfg["epochs"]

    def source_lock():
        lock = original_source_lock()
        paths = (Path(__file__).resolve(), ROOT / "tools/prepare_whu_rgb_nir.py",
                 ROOT / "rsbench_unimodal/model.py", ROOT / "rsbench_unimodal/data.py",
                 Path(elementwise.__file__).resolve())
        lock["external_host_source"][COHORT] = {
            str(p.relative_to(ROOT)): runtime.file_sha(p) for p in paths
        }
        lock["sha256"] = runtime.digest({k: v for k, v in lock.items() if k != "sha256"})
        return lock

    with ExitStack() as stack:
        for module, name, replacement in (
            (fusion_model, "build", build),
            (runtime, "validate", validate),
            (runtime, "make_loader", make_loader),
            (runtime, "_prepare_training", prepare_training),
            (runtime, "source_lock", source_lock),
        ):
            stack.enter_context(patch.object(module, name, replacement))
        yield


def plan(entries):
    records = {}
    resources = {}
    for name, cfg in entries.items():
        validate(cfg)
        resources.update({path: cfg["split_sha256"][split] for split, path in cfg["manifests"].items()})
        checkpoint = cfg["backbone_checkpoint"]
        resources[checkpoint["path"]] = checkpoint["sha256"]
        resources[cfg["data_fingerprint_manifest"]] = cfg["data_fingerprint_sha256"]
        records[name] = {"config_sha256": runtime.digest(cfg), "seed": cfg["seed"],
                         "method": cfg["method"], "batch": cfg["microbatch"],
                         "epochs": cfg["epochs"], "pilot_epochs": 0}
    for path, digest in resources.items():
        if runtime.file_sha(path) != digest:
            raise ValueError(f"Pinned input changed: {path}")
    return records


def check(entries, device):
    # Verify all underlying image bytes and split isolation once.
    first = next(iter(entries.values()))
    data = runtime.data_identity(first)
    verified = set()
    for name, cfg in entries.items():
        if cfg["method"] in verified:
            continue
        runtime.seed_all(cfg["seed"])
        model = build(cfg).to(device)
        batch = next(iter(runtime.make_loader(cfg, "train")))
        if batch[2].shape != (16, 256, 256):
            raise ValueError(f"Unexpected train label shape for {name}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", init_scale=cfg["amp_init_scale"]) if device.type == "cuda" else None
        stats = runtime.train_epoch(cfg, model, [batch], optimizer, scaler=scaler)
        if stats["optimizer_steps"] != 1:
            raise RuntimeError(f"Batch16 diagnostic update failed for {name}: {stats}")
        metric = runtime.evaluate(cfg, model, [next(iter(runtime.make_loader(cfg, "val")))])
        compute = require_complete(measure(cfg, device, model))["GFLOPs_fusion"]
        if (compute == 0) != (cfg["method"] == METHODS["nir"]):
            raise RuntimeError(f"Unexpected fusion operation count for {name}")
        print(json.dumps({"check": name, "data": data["splits"]["counts"],
                          "optimizer_steps": stats["optimizer_steps"],
                          "validation_samples": metric["samples"],
                          "fusion_gflops": compute}), flush=True)
        verified.add(cfg["method"])
        del model, optimizer


def train(entries, device, run_root):
    for name, cfg in entries.items():
        path = run_root / name
        receipt = path / "receipt.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            expected = {
                "status": "COMPLETED", "epochs_completed": cfg["epochs"], "seeds": [cfg["seed"]],
                "pilot_waived": True, "config_sha256": runtime.digest(cfg),
                "source_sha256": runtime.source_lock()["sha256"],
                "checkpoint_sha256": runtime.file_sha(path / "best.pt"),
            }
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Existing receipt mismatch: {receipt}")
            print(f"SKIP verified {name}", flush=True)
            continue
        resume = path / "last.pt" if path.exists() else None
        if resume is not None and not resume.is_file():
            raise FileNotFoundError(f"Run exists without an epoch checkpoint: {path}")
        print(f"{'Resuming' if resume else 'Training'} {name}", flush=True)
        runtime.train(cfg, device, path, resume=resume, skip_pilot=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--plan", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs/whu_rgb_nir_seed100_104_b16_no_pilot")
    args = parser.parse_args()
    torch.set_num_threads(2)
    entries = configurations()
    records = plan(entries)
    if not (args.train or args.check):
        print(json.dumps(records, indent=2))
        return
    device = torch.device(args.device)
    if args.train and device.type != "cuda":
        parser.error("--train requires --device cuda")
    with install_runtime():
        if device.type == "cpu":
            check(entries, device)
            return
        with (ROOT / "runs/.potsdam_seed100_serial.lock").open("a") as lock:
            print("Waiting for shared GPU queue lock.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            if args.train:
                args.run_root.mkdir(parents=True, exist_ok=True)
                train(entries, device, args.run_root.resolve())
            else:
                check(entries, device)


if __name__ == "__main__":
    main()
