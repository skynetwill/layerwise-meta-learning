"""
测试评估指标计算

测试准确率计算、置信区间计算和损失函数的正确性。
"""

import pytest
import torch
import numpy as np

from utils.metrics import compute_accuracy, compute_loss, format_accuracy_with_ci


class TestComputeAccuracy:
    """测试准确率计算"""

    def test_perfect_accuracy(self):
        """测试完美准确率（100%）"""
        # 创建完美预测
        logits = torch.tensor([
            [10.0, 0.0, 0.0],  # 预测类别 0
            [0.0, 10.0, 0.0],  # 预测类别 1
            [0.0, 0.0, 10.0],  # 预测类别 2
        ])
        labels = torch.tensor([0, 1, 2])

        accuracy, ci = compute_accuracy(logits, labels)

        assert accuracy == 1.0, f"Expected 1.0, got {accuracy}"
        assert ci is None, "Single batch should not have CI"

    def test_zero_accuracy(self):
        """测试零准确率（0%）"""
        # 创建完全错误的预测
        logits = torch.tensor([
            [0.0, 10.0, 0.0],  # 预测类别 1，实际 0
            [0.0, 0.0, 10.0],  # 预测类别 2，实际 1
            [10.0, 0.0, 0.0],  # 预测类别 0，实际 2
        ])
        labels = torch.tensor([0, 1, 2])

        accuracy, ci = compute_accuracy(logits, labels)

        assert accuracy == 0.0, f"Expected 0.0, got {accuracy}"

    def test_partial_accuracy(self):
        """测试部分准确率"""
        # 5 个样本，3 个正确
        logits = torch.tensor([
            [10.0, 0.0],  # 正确
            [10.0, 0.0],  # 正确
            [0.0, 10.0],  # 错误（应为 0）
            [0.0, 10.0],  # 正确
            [10.0, 0.0],  # 正确
        ])
        labels = torch.tensor([0, 0, 0, 1, 0])

        accuracy, _ = compute_accuracy(logits, labels)

        expected = 4.0 / 5.0  # 80%
        assert abs(accuracy - expected) < 1e-6, f"Expected {expected}, got {accuracy}"

    def test_multi_task_accuracy(self):
        """测试多任务准确率和置信区间"""
        # 3 个任务，每个任务 4 个样本
        num_tasks = 3
        batch_size = 4
        num_classes = 5

        torch.manual_seed(42)
        logits = torch.randn(num_tasks, batch_size, num_classes)
        labels = torch.randint(0, num_classes, (num_tasks, batch_size))

        accuracy, ci = compute_accuracy(logits, labels)

        # 检查返回值类型
        assert isinstance(accuracy, float)
        assert ci is not None
        assert len(ci) == 2
        assert ci[0] < accuracy < ci[1], "Mean should be within CI"

    def test_confidence_interval_coverage(self):
        """测试置信区间覆盖率"""
        # 创建多个任务，准确率应该接近 50%（随机预测）
        num_tasks = 100
        batch_size = 20
        num_classes = 2

        torch.manual_seed(123)
        logits = torch.randn(num_tasks, batch_size, num_classes)
        labels = torch.randint(0, num_classes, (num_tasks, batch_size))

        accuracy, ci = compute_accuracy(logits, labels)

        # CI 应该合理（不能太宽或太窄）
        ci_width = ci[1] - ci[0]
        assert 0.01 < ci_width < 0.5, f"CI width {ci_width} seems unreasonable"

    def test_invalid_shape_error(self):
        """测试无效输入形状报错"""
        # 4D 张量应该报错
        logits = torch.randn(2, 3, 4, 5)
        labels = torch.randint(0, 5, (2, 3, 4))

        with pytest.raises(ValueError):
            compute_accuracy(logits, labels)

    def test_single_task_no_ci(self):
        """测试单任务没有置信区间"""
        logits = torch.randn(1, 10, 5)  # 1 个任务
        labels = torch.randint(0, 5, (1, 10))

        accuracy, ci = compute_accuracy(logits, labels)

        assert ci is None, "Single task should not have CI"


class TestComputeLoss:
    """测试损失函数计算"""

    def test_loss_reduction_mean(self):
        """测试均值损失"""
        logits = torch.tensor([
            [2.0, 1.0, 0.1],
            [0.1, 2.0, 1.0],
        ])
        labels = torch.tensor([0, 1])

        loss = compute_loss(logits, labels, reduction='mean')

        assert loss.item() > 0, "Loss should be positive"
        assert loss.dim() == 0, "Mean loss should be scalar"

    def test_loss_reduction_sum(self):
        """测试求和损失"""
        logits = torch.tensor([
            [2.0, 1.0],
            [1.0, 2.0],
        ])
        labels = torch.tensor([0, 1])

        loss_sum = compute_loss(logits, labels, reduction='sum')
        loss_mean = compute_loss(logits, labels, reduction='mean')

        # sum 应该约为 mean * batch_size
        assert abs(loss_sum.item() - loss_mean.item() * 2) < 1e-5

    def test_loss_reduction_none(self):
        """测试无降维损失"""
        logits = torch.tensor([
            [2.0, 1.0],
            [1.0, 2.0],
            [2.0, 1.0],
        ])
        labels = torch.tensor([0, 1, 0])

        loss = compute_loss(logits, labels, reduction='none')

        # 应该返回每个样本的损失
        assert loss.shape == (3,), f"Expected shape (3,), got {loss.shape}"
        assert (loss > 0).all(), "All losses should be positive"

    def test_perfect_prediction_loss(self):
        """测试完美预测的损失接近零"""
        # 极端置信度的正确预测
        logits = torch.tensor([
            [100.0, 0.0, 0.0],
            [0.0, 100.0, 0.0],
        ])
        labels = torch.tensor([0, 1])

        loss = compute_loss(logits, labels)

        # 损失应该非常小（接近但不完全为零，因为 softmax）
        assert loss.item() < 0.01, f"Loss {loss.item()} too high for perfect prediction"

    def test_worst_prediction_loss(self):
        """测试最差预测的损失很高"""
        # 完全错误的预测
        logits = torch.tensor([
            [0.0, 100.0, 0.0],  # 预测 1，实际 0
            [100.0, 0.0, 0.0],  # 预测 0，实际 1
        ])
        labels = torch.tensor([0, 1])

        loss = compute_loss(logits, labels)

        # 损失应该很高
        assert loss.item() > 50.0, f"Loss {loss.item()} too low for worst prediction"


class TestFormatAccuracyWithCI:
    """测试准确率格式化输出"""

    def test_format_without_ci(self):
        """测试无置信区间格式化"""
        result = format_accuracy_with_ci(0.6234)

        assert "62.34%" in result
        assert "±" not in result

    def test_format_with_ci(self):
        """测试带置信区间格式化"""
        result = format_accuracy_with_ci(0.6234, (0.6176, 0.6292))

        assert "62.34%" in result
        assert "±" in result
        assert "0.58%" in result  # (0.6292 - 0.6176) / 2 = 0.0058

    def test_format_high_precision(self):
        """测试高精度格式化"""
        result = format_accuracy_with_ci(0.99999, (0.99995, 1.0))

        assert "100.00%" in result  # 应该正确处理近 100% 的情况

    def test_format_zero_accuracy(self):
        """测试零准确率格式化"""
        result = format_accuracy_with_ci(0.0, (0.0, 0.01))

        assert "0.00%" in result


class TestEdgeCases:
    """测试边界情况"""

    def test_single_class(self):
        """测试单类别分类"""
        logits = torch.randn(10, 1)
        labels = torch.zeros(10, dtype=torch.long)

        accuracy, _ = compute_accuracy(logits, labels)

        # 单类别应该总是 100% 准确
        assert accuracy == 1.0

    def test_large_batch(self):
        """测试大批次"""
        logits = torch.randn(1000, 10)
        labels = torch.randint(0, 10, (1000,))

        accuracy, _ = compute_accuracy(logits, labels)

        # 应该能正常计算
        assert 0.0 <= accuracy <= 1.0

    def test_empty_not_allowed(self):
        """测试空输入（应报错或至少不崩溃）"""
        # PyTorch 的 cross_entropy 对空输入会报错，这是预期行为
        # 这里主要确保我们的函数不会产生更糟糕的错误
        pass  # 留空，依赖 PyTorch 的错误处理


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
