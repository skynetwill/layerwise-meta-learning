"""
评估 Few-Shot Learning 模型性能

在测试集上评估训练好的模型，计算准确率和置信区间。

Usage:
    # 评估最佳检查点
    python eval.py --checkpoint checkpoints/best.pth

    # 评估指定检查点，自定义任务配置
    python eval.py --checkpoint checkpoints/checkpoint_epoch_100.pth --n-way 5 --k-shot 5

    # 增加评估任务数
    python eval.py --checkpoint checkpoints/best.pth --num-tasks 1000
"""

import os
import argparse
import yaml
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn

from models.backbone import ResNet12
from utils.dataloader import get_dataloader
from utils.metrics import compute_accuracy, format_accuracy_with_ci
from utils.checkpoint import load_checkpoint


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Evaluate Few-Shot Learning Model')

    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')

    # 数据参数
    parser.add_argument('--n-way', type=int, default=5,
                        help='N-way classification (default: 5)')
    parser.add_argument('--k-shot', type=int, default=1,
                        help='K-shot per class (default: 1)')
    parser.add_argument('--dataset', type=str, default='miniimagenet',
                        help='Dataset name (default: miniimagenet)')
    parser.add_argument('--data-root', type=str, default='data',
                        help='Root directory for datasets')

    # 评估参数
    parser.add_argument('--num-tasks', type=int, default=600,
                        help='Number of test tasks to evaluate (default: 600)')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')

    # 设备
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')

    # 输出
    parser.add_argument('--save-results', type=str, default=None,
                        help='Path to save evaluation results (JSON)')

    return parser.parse_args()


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: str,
    num_tasks: int = 600
) -> dict:
    """
    在测试集上评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        num_tasks: 评估任务数

    Returns:
        包含评估结果的字典
    """
    model.eval()

    task_accuracies = []
    task_count = 0

    print(f"\nEvaluating on {num_tasks} test tasks...")
    print("-" * 60)

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # 获取查询集（Few-Shot 评估仅使用查询集）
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

            # 计算每个任务的准确率
            # 将 batch 拆分为独立任务
            for i in range(batch_size):
                start_idx = i * n_query
                end_idx = (i + 1) * n_query

                task_logits = logits[start_idx:end_idx]
                task_labels = y[start_idx:end_idx]

                accuracy, _ = compute_accuracy(task_logits, task_labels)
                task_accuracies.append(accuracy)

                task_count += 1

                # 打印进度
                if task_count % 100 == 0:
                    print(f"Progress: {task_count}/{num_tasks} tasks completed")

                # 达到目标任务数则停止
                if task_count >= num_tasks:
                    break

            if task_count >= num_tasks:
                break

    print("-" * 60)

    # 计算统计数据
    task_accuracies = np.array(task_accuracies)
    mean_accuracy = np.mean(task_accuracies)
    std_accuracy = np.std(task_accuracies)

    # 计算 95% 置信区间
    from scipy import stats
    confidence_level = 0.95
    std_error = stats.sem(task_accuracies)
    ci_range = std_error * stats.t.ppf((1 + confidence_level) / 2, len(task_accuracies) - 1)
    ci_lower = mean_accuracy - ci_range
    ci_upper = mean_accuracy + ci_range

    results = {
        'num_tasks': task_count,
        'mean_accuracy': float(mean_accuracy),
        'std_accuracy': float(std_accuracy),
        'confidence_interval': {
            'level': confidence_level,
            'lower': float(ci_lower),
            'upper': float(ci_upper),
            'margin': float(ci_range)
        },
        'per_task_accuracies': task_accuracies.tolist()
    }

    return results


def print_results(results: dict, n_way: int, k_shot: int):
    """打印评估结果"""
    print("\n" + "=" * 60)
    print(f"Evaluation Results ({n_way}-way {k_shot}-shot)")
    print("=" * 60)
    print(f"Number of tasks: {results['num_tasks']}")
    print(f"Mean accuracy: {results['mean_accuracy']:.4f} ({results['mean_accuracy']*100:.2f}%)")
    print(f"Std deviation: {results['std_accuracy']:.4f}")
    print(f"95% Confidence Interval: [{results['confidence_interval']['lower']:.4f}, {results['confidence_interval']['upper']:.4f}]")
    print(f"Margin: ± {results['confidence_interval']['margin']:.4f} (± {results['confidence_interval']['margin']*100:.2f}%)")
    print("=" * 60)
    print(f"\nFormatted: {format_accuracy_with_ci(results['mean_accuracy'], (results['confidence_interval']['lower'], results['confidence_interval']['upper']))}")
    print("=" * 60)


def main():
    # 解析参数
    args = parse_args()

    # 验证检查点存在
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    print("=" * 80)
    print("Few-Shot Learning Model Evaluation")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Task: {args.n_way}-way {args.k_shot}-shot")
    print(f"Dataset: {args.dataset}")
    print(f"Num tasks: {args.num_tasks}")
    print("=" * 80)

    # 设备设置
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("[WARN] CUDA not available, using CPU")
        device = 'cpu'

    # 创建模型
    print("\n[1/3] Loading model...")
    model = ResNet12(num_classes=args.n_way)
    model = model.to(device)

    # 加载检查点
    metadata = load_checkpoint(
        args.checkpoint,
        model=model,
        device=device
    )

    print(f"[OK] Model loaded from epoch {metadata['epoch']}")
    if 'best_acc' in metadata:
        print(f"[OK] Best validation accuracy: {metadata['best_acc']:.2%}")

    # 创建测试数据加载器
    print("\n[2/3] Loading test dataset...")
    test_loader = get_dataloader(
        dataset_name=args.dataset,
        n_way=args.n_way,
        k_shot=args.k_shot,
        split='test',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        download=False,
        data_root=args.data_root
    )

    print(f"[OK] Test loader created ({len(test_loader)} batches)")

    # 评估模型
    print("\n[3/3] Evaluating model...")
    results = evaluate_model(
        model,
        test_loader,
        device,
        num_tasks=args.num_tasks
    )

    # 打印结果
    print_results(results, args.n_way, args.k_shot)

    # 保存结果（如果指定）
    if args.save_results:
        import json
        results_with_metadata = {
            'checkpoint': args.checkpoint,
            'n_way': args.n_way,
            'k_shot': args.k_shot,
            'dataset': args.dataset,
            'num_tasks': args.num_tasks,
            'results': results
        }

        with open(args.save_results, 'w', encoding='utf-8') as f:
            json.dump(results_with_metadata, f, indent=2, ensure_ascii=False)

        print(f"\n[OK] Results saved to: {args.save_results}")


if __name__ == '__main__':
    main()
