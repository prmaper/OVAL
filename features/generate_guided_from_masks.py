#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据已经生成好的前景 mask，重新生成 guided / OGSV 图像。

处理流程：
1. 读取原图与对应的灰度 mask；
2. 使用原图作为 guide，对 mask 执行 Guided Filter；
3. 对原图执行 31×31 Gaussian Blur；
4. 按照下式融合：

   guided = original * soft_mask + blurred * (1 - soft_mask)

输出会保留原图的子目录结构和文件扩展名。

依赖：
    pip install numpy pillow tqdm opencv-contrib-python
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image, ImageOps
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

IMAGE_ROOT = DATA_ROOT / "Image_set_Resize"
MASK_ROOT = DATA_ROOT / "masks"
GUIDED_ROOT = DATA_ROOT / "guided"


# ============================================================
# 2. 参数配置
# ============================================================

BLUR_KERNEL = 31
GUIDED_RADIUS = 15
GUIDED_EPS = 1e-3
OVERWRITE = False
JPEG_QUALITY = 95

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def validate_config() -> None:
    if not IMAGE_ROOT.is_dir():
        raise NotADirectoryError(f"原图目录不存在：{IMAGE_ROOT}")

    if not MASK_ROOT.is_dir():
        raise NotADirectoryError(f"Mask 目录不存在：{MASK_ROOT}")

    if IMAGE_ROOT.resolve() == GUIDED_ROOT.resolve():
        raise ValueError("GUIDED_ROOT 不能与 IMAGE_ROOT 相同。")

    if MASK_ROOT.resolve() == GUIDED_ROOT.resolve():
        raise ValueError("GUIDED_ROOT 不能与 MASK_ROOT 相同。")

    if BLUR_KERNEL <= 0 or BLUR_KERNEL % 2 == 0:
        raise ValueError(
            f"BLUR_KERNEL 必须是正奇数，当前为 {BLUR_KERNEL}"
        )

    if GUIDED_RADIUS <= 0:
        raise ValueError(
            f"GUIDED_RADIUS 必须大于 0，当前为 {GUIDED_RADIUS}"
        )

    if GUIDED_EPS <= 0:
        raise ValueError(
            f"GUIDED_EPS 必须大于 0，当前为 {GUIDED_EPS}"
        )

    if not 1 <= JPEG_QUALITY <= 100:
        raise ValueError("JPEG_QUALITY 必须在 1 到 100 之间。")

    GUIDED_ROOT.mkdir(parents=True, exist_ok=True)


def collect_images(root: Path) -> List[Path]:
    return sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: str(path.relative_to(root)),
    )


def get_mask_path(image_path: Path) -> Path:
    relative_path = image_path.relative_to(IMAGE_ROOT)
    return (MASK_ROOT / relative_path).with_suffix(".png")


def get_guided_path(image_path: Path) -> Path:
    relative_path = image_path.relative_to(IMAGE_ROOT)
    return GUIDED_ROOT / relative_path


def make_guided_image(
    original: Image.Image,
    mask: np.ndarray,
    blur_kernel: int = 31,
    guided_radius: int = 15,
    guided_eps: float = 1e-3,
) -> Image.Image:
    """
    使用原图作为 guide，对前景 mask 进行 Guided Filter，
    然后生成主体清晰、背景模糊的 guided / OGSV 图像。
    """
    try:
        import cv2.ximgproc as ximgproc
    except ImportError as exc:
        raise ImportError(
            "缺少 cv2.ximgproc。请安装：\n"
            "pip install opencv-contrib-python"
        ) from exc

    original_rgb = np.asarray(
        original.convert("RGB"),
        dtype=np.uint8,
    )
    height, width = original_rgb.shape[:2]

    mask_float = np.asarray(mask, dtype=np.float32)

    if mask_float.ndim == 3:
        if mask_float.shape[2] == 1:
            mask_float = mask_float[..., 0]
        else:
            mask_float = cv2.cvtColor(
                mask_float,
                cv2.COLOR_RGB2GRAY,
            )

    if mask_float.ndim != 2:
        raise ValueError(
            f"Mask 必须是二维灰度图，当前形状为 {mask_float.shape}"
        )

    if mask_float.shape != (height, width):
        mask_float = cv2.resize(
            mask_float,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

    if mask_float.max() > 1.0:
        mask_float /= 255.0

    mask_float = np.clip(mask_float, 0.0, 1.0)

    original_bgr = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR,
    )

    guide_bgr = original_bgr.astype(np.float32) / 255.0

    soft_mask = ximgproc.guidedFilter(
        guide=guide_bgr,
        src=mask_float,
        radius=guided_radius,
        eps=guided_eps,
    )

    soft_mask = np.clip(soft_mask, 0.0, 1.0)

    blurred_bgr = cv2.GaussianBlur(
        original_bgr,
        (blur_kernel, blur_kernel),
        sigmaX=0,
    )

    blurred_rgb = cv2.cvtColor(
        blurred_bgr,
        cv2.COLOR_BGR2RGB,
    )

    alpha = soft_mask[..., None]

    guided_rgb = (
        original_rgb.astype(np.float32) * alpha
        + blurred_rgb.astype(np.float32) * (1.0 - alpha)
    )

    guided_rgb = np.clip(
        guided_rgb,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(guided_rgb, mode="RGB")


def save_guided_image(
    image: Image.Image,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = output_path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        image.save(
            output_path,
            quality=JPEG_QUALITY,
            subsampling=0,
        )
    elif suffix == ".webp":
        image.save(
            output_path,
            quality=JPEG_QUALITY,
        )
    else:
        image.save(output_path)


def process_one_image(image_path: Path) -> str:
    mask_path = get_mask_path(image_path)
    guided_path = get_guided_path(image_path)

    if guided_path.exists() and not OVERWRITE:
        return "skipped"

    if not mask_path.is_file():
        print(f"\n[MASK NOT FOUND] {mask_path}")
        return "mask_missing"

    try:
        with Image.open(image_path) as opened:
            original = ImageOps.exif_transpose(
                opened
            ).convert("RGB")

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(f"无法读取 mask：{mask_path}")

        guided = make_guided_image(
            original=original,
            mask=mask,
            blur_kernel=BLUR_KERNEL,
            guided_radius=GUIDED_RADIUS,
            guided_eps=GUIDED_EPS,
        )

        save_guided_image(
            image=guided,
            output_path=guided_path,
        )

        return "success"

    except Exception as exc:
        print(
            f"\n[FAILED] {image_path}\n"
            f"原因：{exc}"
        )
        return "failed"


def main() -> None:
    validate_config()
    cv2.setNumThreads(0)

    image_paths = collect_images(IMAGE_ROOT)

    if not image_paths:
        raise RuntimeError(
            f"没有在原图目录中找到图片：{IMAGE_ROOT}"
        )

    print("=" * 72)
    print("Generate Guided / OGSV Images from Existing Masks")
    print("=" * 72)
    print(f"[INFO] 原图目录     ：{IMAGE_ROOT.resolve()}")
    print(f"[INFO] Mask 目录   ：{MASK_ROOT.resolve()}")
    print(f"[INFO] 输出目录     ：{GUIDED_ROOT.resolve()}")
    print(f"[INFO] 图片数量     ：{len(image_paths)}")
    print(f"[INFO] Blur kernel ：{BLUR_KERNEL}")
    print(f"[INFO] GF radius   ：{GUIDED_RADIUS}")
    print(f"[INFO] GF eps      ：{GUIDED_EPS}")
    print(f"[INFO] Overwrite   ：{OVERWRITE}")

    counters = {
        "success": 0,
        "skipped": 0,
        "mask_missing": 0,
        "failed": 0,
    }

    progress = tqdm(
        image_paths,
        desc="Generating guided images",
    )

    for image_path in progress:
        status = process_one_image(image_path)
        counters[status] += 1

        progress.set_postfix(
            success=counters["success"],
            skipped=counters["skipped"],
            missing=counters["mask_missing"],
            failed=counters["failed"],
        )

    print("\n" + "=" * 72)
    print("[DONE]")
    print(f"成功生成：{counters['success']}")
    print(f"跳过已有：{counters['skipped']}")
    print(f"缺少 Mask：{counters['mask_missing']}")
    print(f"处理失败：{counters['failed']}")
    print(f"输出位置：{GUIDED_ROOT.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
