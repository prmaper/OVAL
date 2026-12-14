#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量提取 OGSV / GPV 视觉特征。

输入目录：
ORIGINAL_ROOT/train_images/... 与 ORIGINAL_ROOT/test_images/...
GUIDED_ROOT/train_images/...   与 GUIDED_ROOT/test_images/...

原图和 guided 图像必须具有相同的相对路径与文件名。

输出文件示例：
RN101_ogsv_train.pt
RN101_ogsv_train.images.txt
RN101_ogsv_train.meta.json
RN101_gpv_train.pt
...

OGSV：直接对 guided 图像执行 OpenCLIP 官方预处理并提取特征。
GPV ：原图先 resize 到 224×224，再执行 31×31 GaussianBlur，
      然后执行 OpenCLIP 官方预处理并提取特征。
"""

from __future__ import annotations

import gc
import argparse
import os
import json
import platform
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple

import cv2
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ============================================================
# 1. 数据集与路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = "EEG"
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str.upper, choices=("EEG", "MEG"), default="EEG",
                        help="Dataset for image and feature paths (default: EEG)")
    DATASET = parser.parse_args().dataset

DATASET_DIR = f"things-{DATASET.lower()}"
DATA_ROOT = Path(
    os.environ.get(f"OVAL_THINGS_{DATASET}_ROOT", PROJECT_ROOT / "data" / DATASET_DIR)
)

ORIGINAL_ROOT = DATA_ROOT / "Image_set_Resize"
GUIDED_ROOT = DATA_ROOT / "guided"
OUTPUT_ROOT = PROJECT_ROOT / "features" / DATASET_DIR / "RN101_guided"

OPENCLIP_CACHE_DIR = Path(
    os.environ.get(
        "OPENCLIP_CACHE_DIR",
        PROJECT_ROOT / "features" / "openclip_cache",
    )
)


# ============================================================
# 2. 运行配置
# ============================================================

GPU_ID = 0

SPLITS: Dict[str, str] = {
    "train": "train_images",
    "test": "test_images",
}

OVERWRITE = False
NORMALIZE_FEATURES = False
SAVE_FLOAT16 = False
USE_AMP = False

NUM_WORKERS = 8
PIN_MEMORY = True

GPV_RESIZE = 224
GPV_BLUR_KERNEL = 31

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


# ============================================================
# 3. 模型配置
# checkpoint=None 时根据 pretrained 标签自动下载或从缓存加载。
# checkpoint=Path(...) 时优先加载本地 checkpoint。
# ============================================================

MODEL_CONFIGS = [
    {
        "model_name": "RN50",
        "pretrained": "openai",
        "checkpoint": None,
        "batch_size": 256,
    },
    {
        "model_name": "RN101",
        "pretrained": "openai",
        "checkpoint": None,
        "batch_size": 256,
    },
    {
        "model_name": "ViT-B-32",
        "pretrained": "openai",
        "checkpoint": None,
        "batch_size": 256,
    },
    {
        "model_name": "ViT-B-16",
        "pretrained": "openai",
        "checkpoint": None,
        "batch_size": 256,
    },
    {
        "model_name": "ViT-L-14",
        "pretrained": "openai",
        "checkpoint": None,
        "batch_size": 128,
    },
    {
        "model_name": "ViT-H-14",
        "pretrained": "laion2b_s32b_b79k",
        "checkpoint": None,
        "batch_size": 32,
    },
]


BranchName = Literal["ogsv", "gpv"]
ImageRecord = Tuple[Path, Path, str]


def validate_config() -> None:
    if not ORIGINAL_ROOT.is_dir():
        raise NotADirectoryError(f"原图根目录不存在：{ORIGINAL_ROOT}")
    if not GUIDED_ROOT.is_dir():
        raise NotADirectoryError(f"Guided 根目录不存在：{GUIDED_ROOT}")

    if GPV_RESIZE <= 0:
        raise ValueError("GPV_RESIZE 必须大于 0。")
    if GPV_BLUR_KERNEL <= 0 or GPV_BLUR_KERNEL % 2 == 0:
        raise ValueError(
            f"GPV_BLUR_KERNEL 必须是正奇数，当前为 {GPV_BLUR_KERNEL}"
        )

    for split_name, split_dir_name in SPLITS.items():
        original_split = ORIGINAL_ROOT / split_dir_name
        guided_split = GUIDED_ROOT / split_dir_name
        if not original_split.is_dir():
            raise NotADirectoryError(
                f"{split_name} 原图目录不存在：{original_split}"
            )
        if not guided_split.is_dir():
            raise NotADirectoryError(
                f"{split_name} guided 目录不存在：{guided_split}"
            )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    OPENCLIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        if GPU_ID < 0 or GPU_ID >= torch.cuda.device_count():
            raise ValueError(
                f"GPU_ID={GPU_ID} 无效，当前检测到 "
                f"{torch.cuda.device_count()} 块 GPU。"
            )
        return torch.device(f"cuda:{GPU_ID}")

    print("[WARN] CUDA 不可用，将使用 CPU。")
    return torch.device("cpu")


def collect_image_records(split_dir_name: str) -> List[ImageRecord]:
    """按原图相对路径排序，并检查 guided 图像一一对应。"""
    original_split_root = ORIGINAL_ROOT / split_dir_name
    guided_split_root = GUIDED_ROOT / split_dir_name

    original_paths = sorted(
        [
            path
            for path in original_split_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: str(path.relative_to(original_split_root)),
    )

    if not original_paths:
        raise RuntimeError(f"没有在目录中找到图像：{original_split_root}")

    records: List[ImageRecord] = []
    missing_guided: List[Tuple[Path, Path]] = []

    for original_path in original_paths:
        relative_path = original_path.relative_to(original_split_root)
        guided_path = guided_split_root / relative_path

        if not guided_path.is_file():
            missing_guided.append((original_path, guided_path))
            continue

        records.append(
            (original_path, guided_path, relative_path.as_posix())
        )

    if missing_guided:
        preview = "\n".join(
            f"  原图：{original}\n  缺少：{guided}"
            for original, guided in missing_guided[:20]
        )
        remaining = len(missing_guided) - 20
        suffix = (
            f"\n  ……另外还有 {remaining} 个缺失文件。"
            if remaining > 0 else ""
        )
        raise FileNotFoundError(
            f"发现 {len(missing_guided)} 张原图缺少对应 guided 图片：\n"
            f"{preview}{suffix}"
        )

    return records


def build_gpv_image(original: Image.Image) -> Image.Image:
    """resize 到 224×224 后执行 31×31 GaussianBlur。"""
    original = original.convert("RGB")
    original = original.resize(
        (GPV_RESIZE, GPV_RESIZE),
        resample=Image.Resampling.BICUBIC,
    )

    original_rgb = np.asarray(original, dtype=np.uint8)
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    blurred_bgr = cv2.GaussianBlur(
        original_bgr,
        (GPV_BLUR_KERNEL, GPV_BLUR_KERNEL),
        sigmaX=0,
    )
    blurred_rgb = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(blurred_rgb, mode="RGB")


class VisualFeatureDataset(Dataset):
    """读取 OGSV 或 GPV 图像并执行 OpenCLIP 官方预处理。"""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        branch: BranchName,
        preprocess,
    ) -> None:
        self.records = list(records)
        self.branch = branch
        self.preprocess = preprocess

        if branch not in {"ogsv", "gpv"}:
            raise ValueError(f"不支持的 branch：{branch}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        original_path, guided_path, relative_path = self.records[index]
        source_path = guided_path if self.branch == "ogsv" else original_path

        try:
            with Image.open(source_path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"读取图像失败：{source_path}") from exc

        if self.branch == "gpv":
            image = build_gpv_image(image)

        tensor = self.preprocess(image)
        return tensor, relative_path


def load_local_checkpoint(model: torch.nn.Module, checkpoint: Path) -> None:
    """兼容不同 open_clip 版本的 checkpoint 加载接口。"""
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"本地模型权重不存在：{checkpoint}")

    try:
        open_clip.load_checkpoint(model, str(checkpoint))
        return
    except AttributeError:
        pass

    try:
        from open_clip.factory import load_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "当前 open_clip 版本未提供可用的 load_checkpoint 接口。"
        ) from exc

    load_checkpoint(model, str(checkpoint))


def load_model_and_preprocess(model_config: dict, device: torch.device):
    model_name = model_config["model_name"]
    pretrained = model_config["pretrained"]
    checkpoint = model_config.get("checkpoint")

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        print(f"[INFO] 本地加载 {model_name}: {checkpoint}")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=None,
            cache_dir=str(OPENCLIP_CACHE_DIR),
        )
        load_local_checkpoint(model, checkpoint)
        weight_source = str(checkpoint.expanduser().resolve())
    else:
        print(
            f"[INFO] 自动加载 {model_name}, pretrained={pretrained}, "
            f"cache={OPENCLIP_CACHE_DIR}"
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            cache_dir=str(OPENCLIP_CACHE_DIR),
        )
        weight_source = f"open_clip:{pretrained}"

    model = model.eval().to(device)
    return model, preprocess, weight_source


def output_prefix(model_name: str, branch: BranchName, split_name: str) -> Path:
    safe_model_name = model_name.replace("/", "-")
    return OUTPUT_ROOT / f"{safe_model_name}_{branch}_{split_name}"


def output_paths(prefix: Path) -> Tuple[Path, Path, Path]:
    return (
        Path(str(prefix) + ".pt"),
        Path(str(prefix) + ".images.txt"),
        Path(str(prefix) + ".meta.json"),
    )


def output_is_complete(prefix: Path) -> bool:
    feature_path, image_list_path, metadata_path = output_paths(prefix)
    return (
        feature_path.is_file()
        and image_list_path.is_file()
        and metadata_path.is_file()
    )


def save_image_order(relative_paths: Sequence[str], path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        for relative_path in relative_paths:
            file.write(relative_path + "\n")


def save_metadata(
    path: Path,
    *,
    model_name: str,
    pretrained: str,
    weight_source: str,
    branch: BranchName,
    split_name: str,
    feature_count: int,
    feature_dim: int,
    dtype: str,
    batch_size: int,
    device: torch.device,
) -> None:
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "pretrained": pretrained,
        "weight_source": weight_source,
        "branch": branch,
        "split": split_name,
        "feature_count": feature_count,
        "feature_dim": feature_dim,
        "dtype": dtype,
        "l2_normalized": NORMALIZE_FEATURES,
        "use_amp": USE_AMP,
        "batch_size": batch_size,
        "original_root": str(ORIGINAL_ROOT.resolve()),
        "guided_root": str(GUIDED_ROOT.resolve()),
        "output_root": str(OUTPUT_ROOT.resolve()),
        "gpv_resize": GPV_RESIZE if branch == "gpv" else None,
        "gpv_blur_kernel": GPV_BLUR_KERNEL if branch == "gpv" else None,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "open_clip_version": getattr(open_clip, "__version__", "unknown"),
        "opencv_version": cv2.__version__,
        "device": str(device),
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


@torch.inference_mode()
def extract_branch_features(
    *,
    model: torch.nn.Module,
    preprocess,
    records: Sequence[ImageRecord],
    branch: BranchName,
    split_name: str,
    model_name: str,
    pretrained: str,
    weight_source: str,
    batch_size: int,
    device: torch.device,
) -> None:
    prefix = output_prefix(model_name, branch, split_name)
    feature_path, image_list_path, metadata_path = output_paths(prefix)

    if output_is_complete(prefix) and not OVERWRITE:
        print(f"[SKIP] 已存在完整输出：{prefix.name}")
        return

    dataset = VisualFeatureDataset(
        records=records,
        branch=branch,
        preprocess=preprocess,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
        drop_last=False,
    )

    all_features: List[torch.Tensor] = []
    all_relative_paths: List[str] = []
    description = f"{model_name} | {split_name} | {branch.upper()}"

    for image_batch, relative_paths in tqdm(
        dataloader,
        desc=description,
        leave=True,
    ):
        image_batch = image_batch.to(device, non_blocking=True)

        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if USE_AMP and device.type == "cuda"
            else nullcontext()
        )

        with amp_context:
            features = model.encode_image(image_batch)

        features = features.float()
        if NORMALIZE_FEATURES:
            features = F.normalize(features, dim=-1)

        all_features.append(features.cpu())
        all_relative_paths.extend(list(relative_paths))

    if not all_features:
        raise RuntimeError(
            f"未提取到任何特征：{model_name}, {split_name}, {branch}"
        )

    feature_tensor = torch.cat(all_features, dim=0)

    if feature_tensor.shape[0] != len(records):
        raise RuntimeError(
            f"特征数与图片数不一致："
            f"{feature_tensor.shape[0]} != {len(records)}"
        )

    expected_paths = [record[2] for record in records]
    if all_relative_paths != expected_paths:
        raise RuntimeError("DataLoader 返回的图片顺序与预期顺序不一致。")

    feature_tensor = (
        feature_tensor.half() if SAVE_FLOAT16 else feature_tensor.float()
    )

    torch.save(feature_tensor, feature_path)
    save_image_order(all_relative_paths, image_list_path)
    save_metadata(
        metadata_path,
        model_name=model_name,
        pretrained=pretrained,
        weight_source=weight_source,
        branch=branch,
        split_name=split_name,
        feature_count=feature_tensor.shape[0],
        feature_dim=feature_tensor.shape[1],
        dtype=str(feature_tensor.dtype),
        batch_size=batch_size,
        device=device,
    )

    print(
        f"[SAVED] {feature_path}\n"
        f"        shape={tuple(feature_tensor.shape)}, "
        f"dtype={feature_tensor.dtype}"
    )


def process_one_model(
    model_config: dict,
    split_records: Dict[str, List[ImageRecord]],
    device: torch.device,
) -> None:
    model_name = model_config["model_name"]
    pretrained = model_config["pretrained"]
    batch_size = int(model_config["batch_size"])

    print("\n" + "=" * 72)
    print(f"[MODEL] {model_name}")
    print("=" * 72)

    model, preprocess, weight_source = load_model_and_preprocess(
        model_config=model_config,
        device=device,
    )

    try:
        for split_name in SPLITS:
            records = split_records[split_name]

            extract_branch_features(
                model=model,
                preprocess=preprocess,
                records=records,
                branch="ogsv",
                split_name=split_name,
                model_name=model_name,
                pretrained=pretrained,
                weight_source=weight_source,
                batch_size=batch_size,
                device=device,
            )

            extract_branch_features(
                model=model,
                preprocess=preprocess,
                records=records,
                branch="gpv",
                split_name=split_name,
                model_name=model_name,
                pretrained=pretrained,
                weight_source=weight_source,
                batch_size=batch_size,
                device=device,
            )
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[DONE MODEL] {model_name}")


def main() -> None:
    validate_config()
    device = get_device()
    cv2.setNumThreads(0)

    print("=" * 72)
    print("OpenCLIP OGSV / GPV Feature Extraction")
    print("=" * 72)
    print(f"[INFO] Device        : {device}")
    print(f"[INFO] Original root : {ORIGINAL_ROOT.resolve()}")
    print(f"[INFO] Guided root   : {GUIDED_ROOT.resolve()}")
    print(f"[INFO] Output root   : {OUTPUT_ROOT.resolve()}")
    print(f"[INFO] Normalize     : {NORMALIZE_FEATURES}")
    print(f"[INFO] Save float16  : {SAVE_FLOAT16}")
    print(f"[INFO] Use AMP       : {USE_AMP}")
    print(f"[INFO] GPV resize    : {GPV_RESIZE}")
    print(f"[INFO] GPV blur      : {GPV_BLUR_KERNEL}×{GPV_BLUR_KERNEL}")

    split_records: Dict[str, List[ImageRecord]] = {}
    for split_name, split_dir_name in SPLITS.items():
        records = collect_image_records(split_dir_name)
        split_records[split_name] = records
        print(f"[INFO] {split_name:<5} images : {len(records)}")

    for model_config in MODEL_CONFIGS:
        process_one_model(
            model_config=model_config,
            split_records=split_records,
            device=device,
        )

    print("\n" + "=" * 72)
    print("[ALL DONE]")
    print(f"特征已保存到：{OUTPUT_ROOT.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
