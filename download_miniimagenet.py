#!/usr/bin/env python
"""
miniImageNet 数据集下载和预处理脚本

支持多种下载方式:
1. Google Drive (推荐)
2. Kaggle (需要 Kaggle API)
3. 手动下载后预处理

数据集格式:
- 原始格式: 84x84 的 pickle 文件
- 目标格式: ImageFolder 格式 (class_name/image.jpg)
"""

import os
import sys
import pickle
import requests
import tarfile
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import argparse


def download_from_google_drive(file_id: str, destination: str):
    """从 Google Drive 下载文件"""
    print(f"从 Google Drive 下载到 {destination}...")

    # 使用 gdown 库（如果可用）
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, destination, quiet=False)
        return True
    except ImportError:
        print("⚠ gdown 未安装，尝试使用 requests...")

    # 备用方案：使用 requests
    def get_confirm_token(response):
        for key, value in response.cookies.items():
            if key.startswith('download_warning'):
                return value
        return None

    def save_response_content(response, destination):
        CHUNK_SIZE = 32768
        with open(destination, "wb") as f:
            for chunk in tqdm(response.iter_content(CHUNK_SIZE), desc="下载中"):
                if chunk:
                    f.write(chunk)

    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()

    response = session.get(URL, params={'id': file_id}, stream=True)
    token = get_confirm_token(response)

    if token:
        params = {'id': file_id, 'confirm': token}
        response = session.get(URL, params=params, stream=True)

    save_response_content(response, destination)
    return True


def download_from_kaggle(dataset_name: str, destination_dir: str):
    """从 Kaggle 下载数据集"""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        print(f"从 Kaggle 下载 {dataset_name}...")
        api = KaggleApi()
        api.authenticate()

        api.dataset_download_files(dataset_name, path=destination_dir, unzip=True)
        return True
    except ImportError:
        print("❌ Kaggle API 未安装。请运行: pip install kaggle")
        return False
    except Exception as e:
        print(f"❌ Kaggle 下载失败: {e}")
        print("请确保已配置 Kaggle API credentials (~/.kaggle/kaggle.json)")
        return False


def extract_archive(archive_path: str, extract_dir: str):
    """解压文件"""
    print(f"解压 {archive_path} 到 {extract_dir}...")

    archive_path = Path(archive_path)
    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(extract_dir)
    else:
        raise ValueError(f"不支持的文件格式: {archive_path.suffix}")

    print("✓ 解压完成")


def convert_pickle_to_imagefolder(pickle_file: str, output_dir: str, split: str):
    """
    将 pickle 格式转换为 ImageFolder 格式

    pickle 格式:
    {
        'image_data': array of shape (N, 84, 84, 3),
        'class_dict': {class_name: [indices]}
    }
    """
    print(f"转换 {split} 集...")

    output_dir = Path(output_dir) / split
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载 pickle 文件
    with open(pickle_file, 'rb') as f:
        data = pickle.load(f)

    image_data = data['image_data']
    class_dict = data['class_dict']

    # 转换每个类别
    for class_name, indices in tqdm(class_dict.items(), desc=f"处理 {split} 类别"):
        class_dir = output_dir / class_name
        class_dir.mkdir(exist_ok=True)

        for i, idx in enumerate(indices):
            img_array = image_data[idx]
            img = Image.fromarray(img_array.astype('uint8'))

            # 保存图像
            img_path = class_dir / f"{class_name}_{i:05d}.jpg"
            img.save(img_path, quality=95)

    print(f"✓ {split} 集转换完成: {len(class_dict)} 个类别")


def verify_dataset(data_root: str):
    """验证数据集完整性"""
    print("\n验证数据集...")

    data_root = Path(data_root)
    splits = ['train', 'val', 'test']

    for split in splits:
        split_dir = data_root / split
        if not split_dir.exists():
            print(f"❌ 缺少 {split} 目录")
            return False

        classes = list(split_dir.iterdir())
        if len(classes) == 0:
            print(f"❌ {split} 目录为空")
            return False

        total_images = sum(len(list(c.glob('*.jpg'))) for c in classes if c.is_dir())
        print(f"✓ {split}: {len(classes)} 个类别, {total_images} 张图像")

    print("✓ 数据集验证通过")
    return True


def download_and_setup_miniimagenet(method: str, data_root: str = 'data'):
    """
    下载和设置 miniImageNet 数据集

    参数:
        method: 下载方法 ('gdrive', 'kaggle', 'manual')
        data_root: 数据集根目录
    """
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    if method == 'gdrive':
        print("=" * 60)
        print("方法 1: 从 Google Drive 下载")
        print("=" * 60)

        # miniImageNet 预处理版本 (Google Drive)
        file_id = "1fJAK5WZTjerW7EWHHQAR9pRJVNR0VkdA"  # 示例 ID，需替换为真实 ID
        temp_file = data_root / "miniimagenet.zip"

        if not download_from_google_drive(file_id, str(temp_file)):
            print("❌ Google Drive 下载失败")
            print("\n请尝试手动下载:")
            print("1. 访问: https://github.com/yaoyao-liu/mini-imagenet-tools")
            print("2. 下载 mini-imagenet.zip")
            print(f"3. 放置到: {temp_file}")
            print(f"4. 重新运行脚本: python {__file__} --method manual")
            return False

        # 解压
        extract_archive(str(temp_file), str(data_root))

        # 清理临时文件
        temp_file.unlink()

    elif method == 'kaggle':
        print("=" * 60)
        print("方法 2: 从 Kaggle 下载")
        print("=" * 60)

        if not download_from_kaggle('whitemoon/miniimagenet', str(data_root)):
            return False

    elif method == 'manual':
        print("=" * 60)
        print("方法 3: 手动下载")
        print("=" * 60)
        print("\n请按以下步骤操作:")
        print("1. 下载 miniImageNet 数据集:")
        print("   - GitHub: https://github.com/yaoyao-liu/mini-imagenet-tools")
        print("   - Kaggle: https://www.kaggle.com/datasets/whitemoon/miniimagenet")
        print("   - 百度网盘: https://pan.baidu.com/s/1Se5F2NqEZS2eGTc2OcbCGw (提取码: a2ux)")
        print(f"\n2. 解压到: {data_root.absolute()}")
        print("3. 确保目录结构:")
        print("   data/")
        print("   ├── train/")
        print("   │   ├── n01532829/")
        print("   │   │   └── *.jpg")
        print("   ├── val/")
        print("   └── test/")
        print("\n4. 按 Enter 继续验证...")
        input()

    else:
        print(f"❌ 未知的下载方法: {method}")
        return False

    # 验证数据集
    if verify_dataset(data_root):
        print("\n" + "=" * 60)
        print("✓ miniImageNet 数据集准备完成!")
        print("=" * 60)
        print(f"数据集位置: {data_root.absolute()}")
        print("\n下一步:")
        print("  python train_baseline.py --data-root data")
        return True
    else:
        print("\n❌ 数据集验证失败，请检查目录结构")
        return False


def main():
    parser = argparse.ArgumentParser(description='miniImageNet 数据集下载和预处理')
    parser.add_argument(
        '--method',
        type=str,
        choices=['gdrive', 'kaggle', 'manual'],
        default='manual',
        help='下载方法 (gdrive: Google Drive, kaggle: Kaggle API, manual: 手动下载)'
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default='data',
        help='数据集根目录 (默认: data)'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("miniImageNet 数据集下载工具")
    print("=" * 60)
    print(f"下载方法: {args.method}")
    print(f"目标目录: {args.data_root}")
    print("=" * 60)

    # 安装依赖（如果需要）
    if args.method == 'gdrive':
        try:
            import gdown
        except ImportError:
            print("安装 gdown...")
            os.system(f"{sys.executable} -m pip install gdown -q")

    if args.method == 'kaggle':
        try:
            import kaggle
        except ImportError:
            print("安装 kaggle...")
            os.system(f"{sys.executable} -m pip install kaggle -q")

    # 执行下载和设置
    success = download_and_setup_miniimagenet(args.method, args.data_root)

    if not success:
        sys.exit(1)


if __name__ == '__main__':
    main()
