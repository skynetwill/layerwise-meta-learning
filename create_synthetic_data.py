#!/usr/bin/env python
"""
创建 miniImageNet 模拟数据集

用于测试训练流程，无需下载真实数据集
生成小规模的合成图像数据
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image
import argparse
from tqdm import tqdm


def create_synthetic_miniimagenet(
    data_root: str = 'data_synthetic',
    num_classes_train: int = 64,
    num_classes_val: int = 16,
    num_classes_test: int = 20,
    images_per_class: int = 600,
    image_size: int = 84
):
    """
    创建合成 miniImageNet 数据集

    参数:
        data_root: 输出目录
        num_classes_train: 训练集类别数
        num_classes_val: 验证集类别数
        num_classes_test: 测试集类别数
        images_per_class: 每个类别的图像数
        image_size: 图像大小
    """
    data_root = Path(data_root)

    print("=" * 60)
    print("创建合成 miniImageNet 数据集")
    print("=" * 60)
    print(f"输出目录: {data_root.absolute()}")
    print(f"训练集: {num_classes_train} 类 × {images_per_class} 图像")
    print(f"验证集: {num_classes_val} 类 × {images_per_class} 图像")
    print(f"测试集: {num_classes_test} 类 × {images_per_class} 图像")
    print(f"图像大小: {image_size}×{image_size}")
    print("=" * 60)

    splits = {
        'train': num_classes_train,
        'val': num_classes_val,
        'test': num_classes_test
    }

    for split, num_classes in splits.items():
        print(f"\n生成 {split} 集...")
        split_dir = data_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for class_idx in tqdm(range(num_classes), desc=f"{split} 类别"):
            # 创建类别目录（模拟 ImageNet 类别名）
            class_name = f"n{class_idx:08d}"
            class_dir = split_dir / class_name
            class_dir.mkdir(exist_ok=True)

            # 为每个类别生成特征模式（颜色 + 纹理）
            # 不同类别有不同的颜色和模式
            base_color = np.random.randint(0, 256, size=3, dtype=np.uint8)
            pattern_type = class_idx % 5  # 5种不同的模式

            for img_idx in range(images_per_class):
                # 生成合成图像
                img_array = generate_synthetic_image(
                    image_size, base_color, pattern_type, img_idx
                )

                # 保存图像
                img = Image.fromarray(img_array.astype('uint8'))
                img_path = class_dir / f"{class_name}_{img_idx:05d}.jpg"
                img.save(img_path, quality=95)

    print("\n" + "=" * 60)
    print("[OK] 合成数据集创建完成!")
    print("=" * 60)
    print(f"数据集位置: {data_root.absolute()}")
    print("\n使用方法:")
    print(f"  python train_baseline.py --data-root {data_root} --epochs 5 --batch-size 2")
    print("\n注意: 这是合成数据，性能指标仅用于测试流程，不代表真实性能")


def generate_synthetic_image(size: int, base_color: np.ndarray, pattern_type: int, seed: int) -> np.ndarray:
    """
    生成合成图像

    参数:
        size: 图像大小
        base_color: 基础颜色 (RGB)
        pattern_type: 模式类型 (0-4)
        seed: 随机种子（用于变化）

    返回:
        图像数组 (size, size, 3)
    """
    np.random.seed(seed)

    # 创建基础图像
    img = np.ones((size, size, 3), dtype=np.float32)

    if pattern_type == 0:
        # 纯色 + 噪声
        img[:, :] = base_color
        noise = np.random.randn(size, size, 3) * 20
        img += noise

    elif pattern_type == 1:
        # 渐变
        for i in range(3):
            gradient = np.linspace(base_color[i] - 50, base_color[i] + 50, size)
            img[:, :, i] = gradient.reshape(-1, 1)

    elif pattern_type == 2:
        # 棋盘格
        block_size = size // 8
        for i in range(0, size, block_size):
            for j in range(0, size, block_size):
                if (i // block_size + j // block_size) % 2 == 0:
                    img[i:i+block_size, j:j+block_size] = base_color
                else:
                    img[i:i+block_size, j:j+block_size] = 255 - base_color

    elif pattern_type == 3:
        # 圆形
        center = size // 2
        y, x = np.ogrid[:size, :size]
        mask = (x - center)**2 + (y - center)**2 <= (size // 3)**2
        img[mask] = base_color
        img[~mask] = 255 - base_color

    else:  # pattern_type == 4
        # 条纹
        stripe_width = size // 10
        for i in range(0, size, stripe_width * 2):
            img[i:i+stripe_width, :] = base_color

    # 添加随机变化
    variation = np.random.randn(size, size, 3) * 15
    img += variation

    # 裁剪到有效范围
    img = np.clip(img, 0, 255)

    return img


def main():
    parser = argparse.ArgumentParser(description='创建合成 miniImageNet 数据集')
    parser.add_argument(
        '--data-root',
        type=str,
        default='data_synthetic',
        help='输出目录 (默认: data_synthetic)'
    )
    parser.add_argument(
        '--num-classes-train',
        type=int,
        default=64,
        help='训练集类别数 (默认: 64)'
    )
    parser.add_argument(
        '--num-classes-val',
        type=int,
        default=16,
        help='验证集类别数 (默认: 16)'
    )
    parser.add_argument(
        '--num-classes-test',
        type=int,
        default=20,
        help='测试集类别数 (默认: 20)'
    )
    parser.add_argument(
        '--images-per-class',
        type=int,
        default=100,
        help='每个类别的图像数 (默认: 100，真实数据集为600)'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='快速模式：使用更少的类别和图像 (10类 × 20图像)'
    )

    args = parser.parse_args()

    if args.quick:
        print("快速模式：使用小规模数据集")
        create_synthetic_miniimagenet(
            data_root=args.data_root,
            num_classes_train=10,
            num_classes_val=5,
            num_classes_test=5,
            images_per_class=20,
            image_size=84
        )
    else:
        create_synthetic_miniimagenet(
            data_root=args.data_root,
            num_classes_train=args.num_classes_train,
            num_classes_val=args.num_classes_val,
            num_classes_test=args.num_classes_test,
            images_per_class=args.images_per_class,
            image_size=84
        )


if __name__ == '__main__':
    main()
