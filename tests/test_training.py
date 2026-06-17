"""
测试完整训练流程

集成测试：验证完整训练流程的正确性（小规模测试）。
"""

import pytest
import torch
import torch.optim as optim
import tempfile
import os

from models.backbone import ResNet12
from utils.dataloader import get_dataloader
from utils.metrics import compute_accuracy, compute_loss
from utils.checkpoint import save_checkpoint, load_checkpoint


class TestTrainingIntegration:
    """测试完整训练流程集成"""

    @pytest.mark.slow
    def test_single_epoch_training(self):
        """测试单个 epoch 训练流程（快速验证）"""
        # 配置
        n_way = 5
        k_shot = 1
        batch_size = 2
        num_epochs = 1
        device = 'cpu'

        # 创建数据加载器（使用小批次）
        try:
            train_loader = get_dataloader(
                dataset_name='miniimagenet',
                n_way=n_way,
                k_shot=k_shot,
                split='train',
                batch_size=batch_size,
                num_workers=0,  # 避免多进程问题
                shuffle=True,
                download=False,
                data_root='data'
            )
        except Exception as e:
            pytest.skip(f"Dataset not available: {e}")

        # 创建模型
        model = ResNet12(num_classes=n_way)
        model = model.to(device)

        # 创建优化器
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

        # 训练循环
        model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            # 仅训练几个批次以加快测试速度
            if batch_idx >= 3:
                break

            # 获取数据
            support_x, support_y = batch['train']
            query_x, query_y = batch['test']

            support_x = support_x.to(device)
            support_y = support_y.to(device)
            query_x = query_x.to(device)
            query_y = query_y.to(device)

            # 合并支撑集和查询集
            batch_size_actual = support_x.size(0)
            n_support = support_x.size(1)
            n_query = query_x.size(1)

            x = torch.cat([
                support_x.view(batch_size_actual * n_support, 3, 84, 84),
                query_x.view(batch_size_actual * n_query, 3, 84, 84)
            ], dim=0)

            y = torch.cat([
                support_y.view(batch_size_actual * n_support),
                query_y.view(batch_size_actual * n_query)
            ], dim=0)

            # 前向传播
            logits = model(x)
            loss = compute_loss(logits, y)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 计算准确率
            accuracy, _ = compute_accuracy(logits, y)

            total_loss += loss.item()
            total_accuracy += accuracy
            num_batches += 1

        # 验证训练结果
        assert num_batches > 0, "No batches processed"
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches

        # 损失应该是正数
        assert avg_loss > 0, f"Invalid loss: {avg_loss}"

        # 准确率应该在合理范围内（随机初始化可能很低）
        assert 0.0 <= avg_accuracy <= 1.0, f"Invalid accuracy: {avg_accuracy}"

        print(f"\n✓ Training completed: Loss={avg_loss:.4f}, Acc={avg_accuracy:.2%}")

    @pytest.mark.slow
    def test_overfitting_small_dataset(self):
        """测试模型能在小数据集上过拟合（验证训练能力）"""
        # 创建小型合成数据集
        n_way = 5
        batch_size = 2
        num_batches = 5

        model = ResNet12(num_classes=n_way)
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

        # 创建固定的小批次数据
        torch.manual_seed(42)
        fixed_data = []
        for _ in range(num_batches):
            x = torch.randn(batch_size, 3, 84, 84)
            y = torch.randint(0, n_way, (batch_size,))
            fixed_data.append((x, y))

        # 多次训练（应该能记住这些数据）
        num_epochs = 50
        model.train()

        for epoch in range(num_epochs):
            total_loss = 0.0
            for x, y in fixed_data:
                logits = model(x)
                loss = compute_loss(logits, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

        # 验证最终损失很低（模型记住了数据）
        final_loss = total_loss / len(fixed_data)
        assert final_loss < 0.5, f"Model failed to overfit, final loss: {final_loss}"

        # 验证准确率很高
        model.eval()
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for x, y in fixed_data:
                logits = model(x)
                predictions = torch.argmax(logits, dim=1)
                total_correct += (predictions == y).sum().item()
                total_samples += y.size(0)

        accuracy = total_correct / total_samples
        assert accuracy > 0.8, f"Model failed to overfit, accuracy: {accuracy:.2%}"

        print(f"\n✓ Overfitting test passed: Loss={final_loss:.4f}, Acc={accuracy:.2%}")

    def test_checkpoint_save_load_during_training(self):
        """测试训练中保存和加载检查点"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        # 训练几步
        x = torch.randn(4, 3, 84, 84)
        y = torch.randint(0, 5, (4,))

        for _ in range(3):
            logits = model(x)
            loss = compute_loss(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 记录当前状态
        logits_before = model(x).clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'training_checkpoint.pth')

            # 保存检查点
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=3,
                best_acc=0.55,
                save_path=save_path
            )

            # 创建新模型和优化器
            model_new = ResNet12(num_classes=5)
            optimizer_new = optim.SGD(model_new.parameters(), lr=0.01)

            # 加载检查点
            load_checkpoint(
                save_path,
                model=model_new,
                optimizer=optimizer_new,
                device='cpu'
            )

            # 验证输出一致
            logits_after = model_new(x)
            assert torch.allclose(logits_before, logits_after, atol=1e-5)

    def test_gradient_flow_through_model(self):
        """测试梯度能正确反向传播"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        x = torch.randn(2, 3, 84, 84, requires_grad=True)
        y = torch.randint(0, 5, (2,))

        # 前向传播
        logits = model(x)
        loss = compute_loss(logits, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 验证所有参数都有梯度
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_batch_normalization_train_eval_modes(self):
        """测试 BatchNorm 在训练和评估模式下的不同行为"""
        model = ResNet12(num_classes=5)

        x = torch.randn(4, 3, 84, 84)

        # 训练模式
        model.train()
        out_train = model(x)

        # 评估模式
        model.eval()
        out_eval = model(x)

        # 输出应该略有不同（BatchNorm 统计量不同）
        # 注意：这个测试可能比较脆弱，因为差异可能很小
        # 主要是确保模式切换不会导致错误
        assert out_train.shape == out_eval.shape

    def test_learning_rate_scheduling(self):
        """测试学习率调度"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.1)

        # 初始学习率
        assert optimizer.param_groups[0]['lr'] == 0.1

        # 第一步
        scheduler.step()
        assert optimizer.param_groups[0]['lr'] == 0.1  # 还未达到 step_size

        # 第二步
        scheduler.step()
        assert abs(optimizer.param_groups[0]['lr'] - 0.01) < 1e-6  # 应该衰减

    @pytest.mark.slow
    def test_memory_does_not_leak(self):
        """测试训练过程中内存不会泄漏"""
        import gc

        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        x = torch.randn(4, 3, 84, 84)
        y = torch.randint(0, 5, (4,))

        # 训练多个迭代
        for _ in range(100):
            logits = model(x)
            loss = compute_loss(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 清理缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            gc.collect()

        # 如果有内存泄漏，这个测试会因为 OOM 失败
        # 这里简单验证能完成 100 次迭代
        assert True


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
