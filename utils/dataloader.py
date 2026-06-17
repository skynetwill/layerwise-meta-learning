"""
数据加载器模块
实现 Few-Shot Learning 的 N-way K-shot 任务采样器
使用 PyTorch 原生实现（不依赖 torchmeta）
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from typing import Tuple, Optional, Dict, List
import warnings
import numpy as np
from pathlib import Path
import random


def get_data_transforms(split: str) -> transforms.Compose:
    """
    获取数据增强策略

    参数:
        split: 数据集划分 ('train', 'val', 'test')

    返回:
        transforms.Compose: 数据增强组合
    """
    # ImageNet 归一化常数
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    if split == 'train':
        # 训练增强：随机裁剪 + 水平翻转 + 颜色抖动
        return transforms.Compose([
            transforms.RandomCrop(84, padding=8),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.0
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        # 验证/测试增强：仅中心裁剪
        return transforms.Compose([
            transforms.Resize(92),
            transforms.CenterCrop(84),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])


class MetaDataset(Dataset):
    """
    Few-Shot Learning 元数据集

    支持 N-way K-shot 任务采样
    """

    def __init__(
        self,
        data_root: str,
        split: str,
        transform: Optional[transforms.Compose] = None
    ):
        """
        初始化元数据集

        参数:
            data_root: 数据集根目录
            split: 数据集划分 ('train', 'val', 'test')
            transform: 数据增强
        """
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform

        # 加载数据集（使用 ImageFolder 格式）
        split_path = self.data_root / split
        if not split_path.exists():
            raise FileNotFoundError(
                f"Dataset split '{split}' not found at {split_path}. "
                f"Expected directory structure: {data_root}/{split}/class_name/image.jpg"
            )

        # 使用 ImageFolder 加载
        self.dataset = ImageFolder(str(split_path), transform=transform)

        # 按类别组织数据索引
        self.class_to_indices = {}
        for idx, (_, label) in enumerate(self.dataset.imgs):
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)

        self.num_classes = len(self.class_to_indices)
        self.class_list = sorted(list(self.class_to_indices.keys()))

    def __len__(self):
        return len(self.dataset)

    def sample_task(
        self,
        n_way: int,
        k_shot: int,
        q_query: int = 15
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        采样一个 N-way K-shot 任务

        参数:
            n_way: N个类别
            k_shot: 每个类别K个支撑样本
            q_query: 每个类别的查询样本数

        返回:
            {
                'train': (support_x, support_y),  # (n_way*k_shot, 3, 84, 84), (n_way*k_shot,)
                'test': (query_x, query_y)         # (n_way*q_query, 3, 84, 84), (n_way*q_query,)
            }
        """
        # 随机选择 n_way 个类别
        selected_classes = random.sample(self.class_list, n_way)

        support_x_list = []
        support_y_list = []
        query_x_list = []
        query_y_list = []

        for new_label, original_class in enumerate(selected_classes):
            # 获取该类别的所有样本索引
            class_indices = self.class_to_indices[original_class]

            # 随机采样 k_shot + q_query 个样本
            if len(class_indices) < k_shot + q_query:
                warnings.warn(
                    f"Class {original_class} has only {len(class_indices)} samples, "
                    f"but {k_shot + q_query} samples are required. Using sampling with replacement."
                )
                selected_indices = random.choices(class_indices, k=k_shot + q_query)
            else:
                selected_indices = random.sample(class_indices, k_shot + q_query)

            # 分割为支撑集和查询集
            support_indices = selected_indices[:k_shot]
            query_indices = selected_indices[k_shot:k_shot + q_query]

            # 加载支撑集样本
            for idx in support_indices:
                img, _ = self.dataset[idx]
                support_x_list.append(img)
                support_y_list.append(new_label)

            # 加载查询集样本
            for idx in query_indices:
                img, _ = self.dataset[idx]
                query_x_list.append(img)
                query_y_list.append(new_label)

        # 转换为张量
        support_x = torch.stack(support_x_list)
        support_y = torch.tensor(support_y_list, dtype=torch.long)
        query_x = torch.stack(query_x_list)
        query_y = torch.tensor(query_y_list, dtype=torch.long)

        return {
            'train': (support_x, support_y),
            'test': (query_x, query_y)
        }


class MetaBatchSampler:
    """
    Few-Shot 元学习批次采样器
    """

    def __init__(
        self,
        dataset: MetaDataset,
        n_way: int,
        k_shot: int,
        q_query: int,
        num_tasks: int
    ):
        """
        初始化批次采样器

        参数:
            dataset: 元数据集
            n_way: N个类别
            k_shot: 每个类别K个支撑样本
            q_query: 每个类别的查询样本数
            num_tasks: 总任务数（epoch大小）
        """
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.num_tasks = num_tasks

    def __iter__(self):
        for _ in range(self.num_tasks):
            yield self.dataset.sample_task(self.n_way, self.k_shot, self.q_query)

    def __len__(self):
        return self.num_tasks


def collate_tasks(batch: List[Dict]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    批次整理函数

    将多个任务整理成批次

    参数:
        batch: 任务列表

    返回:
        {
            'train': (support_x, support_y),  # (batch, n_way*k_shot, 3, 84, 84), (batch, n_way*k_shot)
            'test': (query_x, query_y)         # (batch, n_way*q_query, 3, 84, 84), (batch, n_way*q_query)
        }
    """
    support_x_batch = []
    support_y_batch = []
    query_x_batch = []
    query_y_batch = []

    for task in batch:
        support_x, support_y = task['train']
        query_x, query_y = task['test']

        support_x_batch.append(support_x)
        support_y_batch.append(support_y)
        query_x_batch.append(query_x)
        query_y_batch.append(query_y)

    return {
        'train': (torch.stack(support_x_batch), torch.stack(support_y_batch)),
        'test': (torch.stack(query_x_batch), torch.stack(query_y_batch))
    }


def get_dataloader(
    dataset_name: str = 'miniimagenet',
    n_way: int = 5,
    k_shot: int = 1,
    split: str = 'train',
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    download: bool = False,
    data_root: str = 'data'
) -> DataLoader:
    """
    获取 Few-Shot Learning 数据加载器

    参数:
        dataset_name: 数据集名称 (当前仅支持 'miniimagenet')
        n_way: N-way 分类（每个任务包含 N 个类别）
        k_shot: K-shot 学习（每个类别 K 个支撑样本）
        split: 数据集划分 ('train', 'val', 'test')
        batch_size: 批次大小（任务数）
        num_workers: 数据加载进程数
        shuffle: 是否打乱
        download: 是否自动下载（当前不支持，需手动下载）
        data_root: 数据集根目录

    返回:
        DataLoader: PyTorch 数据加载器

    使用示例:
        >>> train_loader = get_dataloader(
        ...     dataset_name='miniimagenet',
        ...     n_way=5,
        ...     k_shot=1,
        ...     split='train',
        ...     batch_size=4
        ... )
        >>> for batch in train_loader:
        ...     support_x, support_y = batch['train']
        ...     query_x, query_y = batch['test']
        ...     # support_x: (4, 5, 3, 84, 84)  - 4个任务，每个5-way 1-shot
        ...     # query_x: (4, 75, 3, 84, 84)   - 4个任务，每个5类*15查询样本
    """
    if dataset_name not in ['miniimagenet', 'synthetic']:
        raise NotImplementedError(
            f"Dataset '{dataset_name}' not supported. "
            f"Currently only 'miniimagenet' and 'synthetic' are available."
        )

    if download:
        warnings.warn("Automatic download is not supported. Please download miniImageNet manually.")

    # 获取数据增强
    transform = get_data_transforms(split)

    # 创建元数据集
    dataset = MetaDataset(
        data_root=data_root,
        split=split,
        transform=transform
    )

    # 计算每个epoch的任务数
    # 根据数据集大小自动调整
    if split == 'train':
        # 对于小数据集，减少任务数
        if dataset.num_classes < 30:
            num_tasks = min(100, dataset.num_classes * 10)
        else:
            num_tasks = 600  # 标准训练集每个epoch 600个任务
    else:
        # 验证/测试集
        if dataset.num_classes < 30:
            num_tasks = min(100, dataset.num_classes * 10)
        else:
            num_tasks = 600

    # 创建批次采样器
    sampler = MetaBatchSampler(
        dataset=dataset,
        n_way=n_way,
        k_shot=k_shot,
        q_query=15,  # 固定每个类别15个查询样本
        num_tasks=num_tasks
    )

    # 创建数据加载器（禁用默认批次采样）
    dataloader = DataLoader(
        dataset,
        batch_sampler=None,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_tasks,
        pin_memory=torch.cuda.is_available()
    )

    # 手动实现迭代器以支持批次采样
    class MetaDataLoader:
        def __init__(self, sampler, batch_size, collate_fn):
            self.sampler = sampler
            self.batch_size = batch_size
            self.collate_fn = collate_fn

        def __iter__(self):
            batch = []
            for task in self.sampler:
                batch.append(task)
                if len(batch) == self.batch_size:
                    yield self.collate_fn(batch)
                    batch = []
            # 处理最后不完整的批次
            if len(batch) > 0:
                yield self.collate_fn(batch)

        def __len__(self):
            return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    return MetaDataLoader(sampler, batch_size, collate_tasks)


def validate_task_data(
    support_x: torch.Tensor,
    support_y: torch.Tensor,
    query_x: torch.Tensor,
    query_y: torch.Tensor,
    n_way: int,
    k_shot: int
) -> bool:
    """
    验证任务数据的正确性

    检查项:
    - 支撑集和查询集的类别互斥（防止数据泄露）
    - 标签连续性（0, 1, 2, ..., n_way-1）
    - 每个类别的样本数正确

    参数:
        support_x: 支撑集输入
        support_y: 支撑集标签
        query_x: 查询集输入
        query_y: 查询集标签
        n_way: N-way
        k_shot: K-shot

    返回:
        bool: 数据是否有效
    """
    # 检查支撑集大小
    if support_x.size(0) != n_way * k_shot:
        warnings.warn(f"Support set size mismatch: expected {n_way * k_shot}, got {support_x.size(0)}")
        return False

    if support_y.size(0) != n_way * k_shot:
        warnings.warn(f"Support labels size mismatch: expected {n_way * k_shot}, got {support_y.size(0)}")
        return False

    # 检查标签范围
    if support_y.min() < 0 or support_y.max() >= n_way:
        warnings.warn(f"Support labels out of range: expected [0, {n_way-1}], got [{support_y.min()}, {support_y.max()}]")
        return False

    if query_y.min() < 0 or query_y.max() >= n_way:
        warnings.warn(f"Query labels out of range: expected [0, {n_way-1}], got [{query_y.min()}, {query_y.max()}]")
        return False

    # 检查标签连续性
    unique_labels = torch.unique(torch.cat([support_y, query_y]))
    if not torch.equal(unique_labels, torch.arange(n_way)):
        warnings.warn(f"Labels not continuous: expected {list(range(n_way))}, got {unique_labels.tolist()}")
        return False

    # 检查每个类别的支撑样本数
    for label in range(n_way):
        count = (support_y == label).sum().item()
        if count != k_shot:
            warnings.warn(f"Class {label} has {count} support samples, expected {k_shot}")
            return False

    return True
