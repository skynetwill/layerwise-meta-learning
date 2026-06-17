"""
训练静态基线模型 (Static Baseline Training)

使用全局统一超参数训练 ResNet-12 基线模型，为后续动态层级超参数提供性能对比基准。

Usage:
    # 使用默认配置
    python train_baseline.py

    # 使用自定义配置文件
    python train_baseline.py --config configs/baseline.yaml

    # 从检查点恢复训练
    python train_baseline.py --resume checkpoints/checkpoint_epoch_50.pth

    # 小规模测试（快速验证训练流程）
    python train_baseline.py --epochs 5 --batch-size 2
"""

import os
import sys
import json
import yaml
import argparse
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from models.backbone import ResNet12
from utils.dataloader import get_dataloader
from utils.metrics import compute_accuracy, compute_loss, format_accuracy_with_ci
from utils.checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train Few-Shot Learning Baseline')

    # 配置文件
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                        help='Path to config file')

    # 训练参数（命令行参数优先级高于配置文件）
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (number of tasks per batch)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--wd', '--weight-decay', type=float, default=None, dest='weight_decay',
                        help='Weight decay')

    # 数据参数
    parser.add_argument('--n-way', type=int, default=None,
                        help='N-way classification')
    parser.add_argument('--k-shot', type=int, default=None,
                        help='K-shot per class')

    # 设备和路径
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--data-root', type=str, default=None,
                        help='Root directory for datasets')
    parser.add_argument('--log-dir', type=str, default=None,
                        help='Directory for logs')

    # 检查点
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save-interval', type=int, default=None,
                        help='Save checkpoint every N epochs')

    # 其他
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Number of data loading workers')

    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """加载 YAML 配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def merge_config(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """合并配置文件和命令行参数（命令行参数优先级更高）"""
    # 训练参数
    if args.epochs is not None:
        config['training']['num_epochs'] = args.epochs
    if args.lr is not None:
        config['training']['lr'] = args.lr
    if args.weight_decay is not None:
        config['training']['weight_decay'] = args.weight_decay
    if args.save_interval is not None:
        config['training']['save_interval'] = args.save_interval

    # 数据参数
    if args.batch_size is not None:
        config['data']['batch_size'] = args.batch_size
    if args.n_way is not None:
        config['data']['n_way'] = args.n_way
        config['model']['num_classes'] = args.n_way
    if args.k_shot is not None:
        config['data']['k_shot'] = args.k_shot
    if args.data_root is not None:
        config['data']['data_root'] = args.data_root
    if args.num_workers is not None:
        config['data']['num_workers'] = args.num_workers

    # 设备和路径
    if args.device is not None:
        config['device'] = args.device
    if args.log_dir is not None:
        config['logging']['log_dir'] = args.log_dir

    # 其他
    if args.seed is not None:
        config['seed'] = args.seed

    return config


def set_random_seed(seed: int):
    """设置随机种子确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 注意: 设置 deterministic 会降低性能，仅在调试时启用
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def create_directories(config: Dict[str, Any]):
    """创建必要的目录"""
    Path('checkpoints').mkdir(exist_ok=True)
    Path(config['logging']['log_dir']).mkdir(exist_ok=True)
    if config['logging']['tensorboard']:
        Path('runs').mkdir(exist_ok=True)


def train_one_epoch(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
    config: Dict[str, Any],
    writer: SummaryWriter = None
) -> Dict[str, float]:
    """训练一个 epoch"""
    model.train()

    total_loss = 0.0
    total_accuracy = 0.0
    num_batches = len(train_loader)

    for batch_idx, batch in enumerate(train_loader):
        # 获取支撑集和查询集
        support_x, support_y = batch['train']
        query_x, query_y = batch['test']

        # 移动到设备
        support_x = support_x.to(device)
        support_y = support_y.to(device)
        query_x = query_x.to(device)
        query_y = query_y.to(device)

        # 合并支撑集和查询集（联合训练）
        # support_x: (batch, n_way*k_shot, 3, 84, 84)
        # query_x: (batch, n_way*q_query, 3, 84, 84)
        batch_size = support_x.size(0)
        n_support = support_x.size(1)
        n_query = query_x.size(1)

        # Reshape and concatenate
        x = torch.cat([
            support_x.view(batch_size * n_support, 3, 84, 84),
            query_x.view(batch_size * n_query, 3, 84, 84)
        ], dim=0)

        y = torch.cat([
            support_y.view(batch_size * n_support),
            query_y.view(batch_size * n_query)
        ], dim=0)

        # 前向传播
        logits = model(x)
        loss = compute_loss(logits, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        if 'gradient_clip' in config['optimization']:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['optimization']['gradient_clip']
            )

        optimizer.step()

        # 计算准确率
        accuracy, _ = compute_accuracy(logits, y)

        # 累计统计
        total_loss += loss.item()
        total_accuracy += accuracy

        # 打印进度
        if (batch_idx + 1) % config['logging']['print_interval'] == 0:
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = total_accuracy / (batch_idx + 1)
            print(f"Epoch [{epoch}/{config['training']['num_epochs']}] "
                  f"Batch [{batch_idx+1}/{num_batches}] "
                  f"Loss: {avg_loss:.4f} Acc: {avg_acc:.2%}")

    # 计算平均值
    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches

    # 记录到 TensorBoard
    if writer is not None:
        writer.add_scalar('Train/Loss', avg_loss, epoch)
        writer.add_scalar('Train/Accuracy', avg_accuracy, epoch)
        writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], epoch)

    return {
        'loss': avg_loss,
        'accuracy': avg_accuracy,
        'lr': optimizer.param_groups[0]['lr']
    }


def validate(
    model: nn.Module,
    val_loader,
    device: str,
    epoch: int,
    config: Dict[str, Any],
    writer: SummaryWriter = None
) -> Dict[str, float]:
    """在验证集上评估模型"""
    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            # 仅使用查询集进行评估
            query_x, query_y = batch['test']

            query_x = query_x.to(device)
            query_y = query_y.to(device)

            # Reshape
            batch_size = query_x.size(0)
            n_query = query_x.size(1)

            x = query_x.view(batch_size * n_query, 3, 84, 84)
            y = query_y.view(batch_size * n_query)

            # 前向传播
            logits = model(x)

            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    # 合并所有批次
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # 计算准确率和置信区间
    accuracy, ci = compute_accuracy(all_logits, all_labels)

    # 计算损失
    loss = compute_loss(all_logits, all_labels).item()

    print(f"Validation - Epoch [{epoch}/{config['training']['num_epochs']}] "
          f"Loss: {loss:.4f} {format_accuracy_with_ci(accuracy, ci)}")

    # 记录到 TensorBoard
    if writer is not None:
        writer.add_scalar('Val/Loss', loss, epoch)
        writer.add_scalar('Val/Accuracy', accuracy, epoch)

    return {
        'loss': loss,
        'accuracy': accuracy,
        'confidence_interval': ci
    }


def main():
    # 解析参数
    args = parse_args()

    # 加载配置
    config = load_config(args.config)
    config = merge_config(config, args)

    print("=" * 80)
    print("Training Configuration:")
    print(yaml.dump(config, default_flow_style=False, allow_unicode=True))
    print("=" * 80)

    # 设置随机种子
    set_random_seed(config['seed'])

    # 创建目录
    create_directories(config)

    # 设备设置
    device = config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("[WARN] CUDA not available, using CPU")
        device = 'cpu'

    # 创建数据加载器
    print("\n[1/6] Loading datasets...")
    train_loader = get_dataloader(
        dataset_name=config['data']['dataset'],
        n_way=config['data']['n_way'],
        k_shot=config['data']['k_shot'],
        split='train',
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=True,
        download=config['data']['download'],
        data_root=config['data']['data_root']
    )

    val_loader = get_dataloader(
        dataset_name=config['data']['dataset'],
        n_way=config['data']['n_way'],
        k_shot=config['data']['k_shot'],
        split='val',
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=False,
        download=config['data']['download'],
        data_root=config['data']['data_root']
    )

    print(f"[OK] Train: {len(train_loader)} batches")
    print(f"[OK] Val: {len(val_loader)} batches")

    # 创建模型
    print("\n[2/6] Creating model...")
    model = ResNet12(num_classes=config['model']['num_classes'])
    model = model.to(device)
    print(f"[OK] ResNet-12 created with {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")

    # 创建优化器
    print("\n[3/6] Setting up optimizer...")
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['training']['lr'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay']
    )

    # 创建学习率调度器
    scheduler_config = config['training']['scheduler']
    if scheduler_config['type'] == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config['step_size'],
            gamma=scheduler_config['gamma']
        )
    elif scheduler_config['type'] == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs']
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_config['type']}")

    print(f"[OK] Optimizer: SGD (LR={config['training']['lr']}, WD={config['training']['weight_decay']})")
    print(f"[OK] Scheduler: {scheduler_config['type']}")

    # 从检查点恢复（如果指定）
    start_epoch = 1
    best_acc = 0.0
    patience_counter = 0

    if args.resume:
        print(f"\n[4/6] Resuming from checkpoint: {args.resume}")
        metadata = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device
        )
        start_epoch = metadata['epoch'] + 1
        best_acc = metadata['best_acc']
        print(f"[OK] Resumed from epoch {metadata['epoch']} (best acc: {best_acc:.2%})")
    else:
        print("\n[4/6] Training from scratch")

    # 创建 TensorBoard writer
    writer = None
    if config['logging']['tensorboard']:
        log_dir = f"runs/{datetime.now().strftime('%Y%m%d_%H%M%S')}_baseline"
        writer = SummaryWriter(log_dir)
        print(f"[OK] TensorBoard logging to {log_dir}")

    # 创建 JSON 日志
    json_log = []
    json_log_path = Path(config['logging']['log_dir']) / 'training_log.json'

    # 训练循环
    print("\n[5/6] Training...")
    print("=" * 80)

    for epoch in range(start_epoch, config['training']['num_epochs'] + 1):
        # 训练一个 epoch
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch, config, writer
        )

        # 验证（按间隔）
        if epoch % config['training']['eval_interval'] == 0:
            val_metrics = validate(
                model, val_loader, device, epoch, config, writer
            )

            # 早停检查
            if config['training']['early_stopping']['enabled']:
                if val_metrics['accuracy'] > best_acc + config['training']['early_stopping']['min_delta']:
                    best_acc = val_metrics['accuracy']
                    patience_counter = 0

                    # 保存最佳模型
                    save_checkpoint(
                        model, optimizer, epoch, best_acc,
                        'checkpoints/best.pth',
                        config=config,
                        scheduler=scheduler
                    )
                else:
                    patience_counter += 1

                    if patience_counter >= config['training']['early_stopping']['patience']:
                        print(f"\n[WARN] Early stopping triggered (patience={patience_counter})")
                        break
        else:
            val_metrics = None

        # 保存定期检查点
        if epoch % config['training']['save_interval'] == 0:
            save_checkpoint(
                model, optimizer, epoch, best_acc,
                f'checkpoints/checkpoint_epoch_{epoch}.pth',
                config=config,
                scheduler=scheduler
            )

        # 保存 latest 检查点（用于恢复训练）
        save_checkpoint(
            model, optimizer, epoch, best_acc,
            'checkpoints/latest.pth',
            config=config,
            scheduler=scheduler
        )

        # 记录到 JSON
        if config['logging']['save_json']:
            log_entry = {
                'epoch': epoch,
                'timestamp': datetime.now().isoformat(),
                'train': train_metrics,
                'val': val_metrics if val_metrics else {}
            }
            json_log.append(log_entry)

            with open(json_log_path, 'w', encoding='utf-8') as f:
                json.dump(json_log, f, indent=2, ensure_ascii=False)

        # 更新学习率
        scheduler.step()

    print("=" * 80)
    print("\n[6/6] Training completed!")
    print(f"[OK] Best validation accuracy: {best_acc:.2%}")
    print(f"[OK] Checkpoints saved to: checkpoints/")
    print(f"[OK] Logs saved to: {config['logging']['log_dir']}/")

    if writer:
        writer.close()


if __name__ == '__main__':
    main()
