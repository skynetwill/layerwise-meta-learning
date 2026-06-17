"""
测试 ResNet-12 骨干网络

测试模型架构、前向传播和权重初始化的正确性。
"""

import pytest
import torch
import torch.nn as nn

from models.backbone import ResNet12, ResNetBlock


class TestResNetBlock:
    """测试 ResNetBlock 模块"""

    def test_block_output_shape(self):
        """测试 Block 输出形状正确性"""
        block = ResNetBlock(in_channels=3, out_channels=64)

        # 输入: (batch=2, channels=3, H=84, W=84)
        x = torch.randn(2, 3, 84, 84)

        # 前向传播
        output = block(x)

        # 输出应为: (batch=2, channels=64, H=42, W=42)
        # MaxPool2d(2) 将空间维度减半
        assert output.shape == (2, 64, 42, 42), f"Expected (2, 64, 42, 42), got {output.shape}"

    def test_block_channel_transformation(self):
        """测试 Block 通道数变换"""
        # 64 -> 128 通道
        block = ResNetBlock(in_channels=64, out_channels=128)

        x = torch.randn(4, 64, 42, 42)
        output = block(x)

        assert output.shape == (4, 128, 21, 21)

    def test_block_forward_no_error(self):
        """测试前向传播无错误"""
        block = ResNetBlock(in_channels=128, out_channels=256)

        x = torch.randn(1, 128, 21, 21)

        try:
            output = block(x)
            assert output is not None
        except Exception as e:
            pytest.fail(f"Forward pass failed: {e}")


class TestResNet12:
    """测试 ResNet-12 模型"""

    def test_model_creation(self):
        """测试模型创建"""
        model = ResNet12(num_classes=5)
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_output_shape_5way(self):
        """测试 5-way 分类输出形状"""
        model = ResNet12(num_classes=5)

        # 输入: (batch=8, 3, 84, 84)
        x = torch.randn(8, 3, 84, 84)

        # 前向传播
        logits = model(x)

        # 输出应为: (batch=8, num_classes=5)
        assert logits.shape == (8, 5), f"Expected (8, 5), got {logits.shape}"

    def test_output_shape_custom_classes(self):
        """测试自定义类别数输出形状"""
        model = ResNet12(num_classes=10)

        x = torch.randn(4, 3, 84, 84)
        logits = model(x)

        assert logits.shape == (4, 10)

    def test_forward_pass_values(self):
        """测试前向传播输出值有效性"""
        model = ResNet12(num_classes=5)
        model.eval()

        x = torch.randn(2, 3, 84, 84)
        logits = model(x)

        # 检查输出不包含 NaN 或 Inf
        assert not torch.isnan(logits).any(), "Output contains NaN"
        assert not torch.isinf(logits).any(), "Output contains Inf"

    def test_parameter_count(self):
        """测试模型参数量在合理范围内"""
        model = ResNet12(num_classes=5)

        total_params = sum(p.numel() for p in model.parameters())

        # ResNet-12 实际约有 7.8M 参数（允许 7M-10M 范围）
        assert 7_000_000 < total_params < 10_000_000, \
            f"Parameter count {total_params} out of expected range (7M-10M)"

    def test_weight_initialization(self):
        """测试权重初始化"""
        model = ResNet12(num_classes=5)

        # 检查卷积层权重不为零
        for name, param in model.named_parameters():
            if 'conv' in name and 'weight' in name:
                assert not torch.all(param == 0), f"{name} is all zeros"

        # 检查 BatchNorm 权重初始化为 1
        for name, param in model.named_parameters():
            if 'bn' in name and 'weight' in name:
                assert torch.allclose(param, torch.ones_like(param)), \
                    f"{name} not initialized to 1"

        # 检查 BatchNorm bias 初始化为 0
        for name, param in model.named_parameters():
            if 'bn' in name and 'bias' in name:
                assert torch.allclose(param, torch.zeros_like(param)), \
                    f"{name} not initialized to 0"

    def test_get_feature_vector(self):
        """测试特征向量提取"""
        model = ResNet12(num_classes=5)
        model.eval()

        x = torch.randn(4, 3, 84, 84)
        features = model.get_feature_vector(x)

        # 特征向量应为 (batch, 512)
        assert features.shape == (4, 512), f"Expected (4, 512), got {features.shape}"

    def test_gradient_flow(self):
        """测试梯度能正确反向传播"""
        model = ResNet12(num_classes=5)

        x = torch.randn(2, 3, 84, 84, requires_grad=True)
        logits = model(x)

        # 计算简单损失
        loss = logits.sum()
        loss.backward()

        # 检查输入梯度存在
        assert x.grad is not None, "Gradient not flowing to input"

        # 检查模型参数梯度存在
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Gradient not flowing to {name}"

    def test_batch_independence(self):
        """测试批次间独立性（无状态）"""
        model = ResNet12(num_classes=5)
        model.eval()

        # 两个独立输入
        x1 = torch.randn(1, 3, 84, 84)
        x2 = torch.randn(1, 3, 84, 84)

        # 分别前向传播
        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)

        # 合并后前向传播
        x_combined = torch.cat([x1, x2], dim=0)
        with torch.no_grad():
            out_combined = model(x_combined)

        # 结果应该一致（使用更宽松的容差以适应浮点误差）
        assert torch.allclose(out_combined[0], out1[0], atol=1e-5)
        assert torch.allclose(out_combined[1], out2[0], atol=1e-5)

    def test_model_device_transfer(self):
        """测试模型设备迁移"""
        model = ResNet12(num_classes=5)

        # CPU
        x_cpu = torch.randn(2, 3, 84, 84)
        out_cpu = model(x_cpu)
        assert out_cpu.device.type == 'cpu'

        # GPU（如果可用）
        if torch.cuda.is_available():
            model_cuda = model.cuda()
            x_cuda = x_cpu.cuda()
            out_cuda = model_cuda(x_cuda)
            assert out_cuda.device.type == 'cuda'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
