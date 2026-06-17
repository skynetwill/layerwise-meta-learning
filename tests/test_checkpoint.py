"""
测试检查点保存和加载功能

测试模型检查点的保存、加载和恢复训练的正确性。
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
import tempfile
import os
from pathlib import Path

from models.backbone import ResNet12
from utils.checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint


class TestSaveCheckpoint:
    """测试检查点保存"""

    def test_basic_save(self):
        """测试基本保存功能"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            # 保存检查点
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=10,
                best_acc=0.65,
                save_path=save_path
            )

            # 验证文件存在
            assert os.path.exists(save_path), "Checkpoint file not created"

    def test_save_with_config(self):
        """测试保存带配置的检查点"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        config = {
            'lr': 0.1,
            'weight_decay': 5e-4,
            'n_way': 5,
            'k_shot': 1
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=5,
                best_acc=0.55,
                save_path=save_path,
                config=config
            )

            # 加载并验证配置
            checkpoint = torch.load(save_path)
            assert 'config' in checkpoint
            assert checkpoint['config'] == config

    def test_save_with_scheduler(self):
        """测试保存带调度器的检查点"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=3,
                best_acc=0.50,
                save_path=save_path,
                scheduler=scheduler
            )

            # 验证调度器状态被保存
            checkpoint = torch.load(save_path)
            assert 'scheduler_state_dict' in checkpoint

    def test_save_creates_directory(self):
        """测试保存时自动创建目录"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 不存在的子目录
            save_path = os.path.join(tmpdir, 'subdir', 'checkpoint.pth')

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                best_acc=0.45,
                save_path=save_path
            )

            # 目录应该被自动创建
            assert os.path.exists(save_path)

    def test_save_random_states(self):
        """测试保存随机数种子状态"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        # 设置种子
        torch.manual_seed(42)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                best_acc=0.50,
                save_path=save_path
            )

            # 验证随机状态被保存
            checkpoint = torch.load(save_path)
            assert 'random_states' in checkpoint
            assert 'torch_rng_state' in checkpoint['random_states']


class TestLoadCheckpoint:
    """测试检查点加载"""

    def test_basic_load(self):
        """测试基本加载功能"""
        # 创建并保存模型
        model_save = ResNet12(num_classes=5)
        optimizer_save = optim.SGD(model_save.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            save_checkpoint(
                model=model_save,
                optimizer=optimizer_save,
                epoch=15,
                best_acc=0.70,
                save_path=save_path
            )

            # 创建新模型并加载
            model_load = ResNet12(num_classes=5)
            optimizer_load = optim.SGD(model_load.parameters(), lr=0.1)

            metadata = load_checkpoint(
                checkpoint_path=save_path,
                model=model_load,
                optimizer=optimizer_load,
                device='cpu'
            )

            # 验证元数据
            assert metadata['epoch'] == 15
            assert metadata['best_acc'] == 0.70

    def test_weights_consistency(self):
        """测试权重加载一致性"""
        # 保存模型
        model_save = ResNet12(num_classes=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            # 记录原始权重
            original_weight = model_save.fc.weight.data.clone()

            optimizer = optim.SGD(model_save.parameters(), lr=0.1)
            save_checkpoint(
                model=model_save,
                optimizer=optimizer,
                epoch=1,
                best_acc=0.50,
                save_path=save_path
            )

            # 加载到新模型
            model_load = ResNet12(num_classes=5)
            load_checkpoint(save_path, model=model_load, device='cpu')

            # 验证权重一致
            loaded_weight = model_load.fc.weight.data

            assert torch.allclose(original_weight, loaded_weight, atol=1e-6), \
                "Loaded weights don't match original"

    def test_optimizer_state_consistency(self):
        """测试优化器状态一致性"""
        model = ResNet12(num_classes=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            # 创建优化器并执行一步
            optimizer_save = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

            # 模拟一次更新
            x = torch.randn(2, 3, 84, 84)
            y = torch.randint(0, 5, (2,))
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            optimizer_save.zero_grad()
            loss.backward()
            optimizer_save.step()

            # 保存
            save_checkpoint(
                model=model,
                optimizer=optimizer_save,
                epoch=1,
                best_acc=0.50,
                save_path=save_path
            )

            # 加载到新优化器
            optimizer_load = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
            load_checkpoint(
                save_path,
                model=model,
                optimizer=optimizer_load,
                device='cpu'
            )

            # 验证优化器状态一致（检查动量缓冲）
            for param_save, param_load in zip(optimizer_save.param_groups, optimizer_load.param_groups):
                assert param_save['lr'] == param_load['lr']
                assert param_save['momentum'] == param_load['momentum']

    def test_load_without_optimizer(self):
        """测试不加载优化器（仅加载模型权重）"""
        model_save = ResNet12(num_classes=5)
        optimizer = optim.SGD(model_save.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            save_checkpoint(
                model=model_save,
                optimizer=optimizer,
                epoch=10,
                best_acc=0.60,
                save_path=save_path
            )

            # 仅加载模型，不传入优化器
            model_load = ResNet12(num_classes=5)
            metadata = load_checkpoint(
                save_path,
                model=model_load,
                optimizer=None,  # 不加载优化器
                device='cpu'
            )

            assert metadata['epoch'] == 10
            # 不应该报错

    def test_file_not_found_error(self):
        """测试文件不存在时报错"""
        model = ResNet12(num_classes=5)

        with pytest.raises(FileNotFoundError):
            load_checkpoint(
                'nonexistent_checkpoint.pth',
                model=model,
                device='cpu'
            )

    def test_random_state_restoration(self):
        """测试随机状态恢复"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        # 设置初始种子
        torch.manual_seed(42)
        state_before = torch.get_rng_state()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'test_checkpoint.pth')

            # 保存
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                best_acc=0.50,
                save_path=save_path
            )

            # 修改种子
            torch.manual_seed(999)

            # 加载（应恢复种子状态）
            load_checkpoint(
                save_path,
                model=model,
                optimizer=optimizer,
                device='cpu'
            )

            state_after = torch.get_rng_state()

            # 验证种子状态被恢复
            assert torch.equal(state_before, state_after)


class TestGetLatestCheckpoint:
    """测试获取最新检查点"""

    def test_get_latest_from_multiple(self):
        """测试从多个检查点中获取最新"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 创建多个检查点（时间间隔）
            import time

            paths = []
            for i in range(3):
                save_path = os.path.join(tmpdir, f'checkpoint_{i}.pth')
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=i,
                    best_acc=0.50 + i * 0.1,
                    save_path=save_path
                )
                paths.append(save_path)
                time.sleep(0.01)  # 确保时间戳不同

            # 获取最新
            latest = get_latest_checkpoint(tmpdir)

            # 应该是最后创建的
            assert latest == paths[-1]

    def test_empty_directory(self):
        """测试空目录返回 None"""
        with tempfile.TemporaryDirectory() as tmpdir:
            latest = get_latest_checkpoint(tmpdir)
            assert latest is None

    def test_nonexistent_directory(self):
        """测试不存在的目录返回 None"""
        latest = get_latest_checkpoint('/nonexistent/directory')
        assert latest is None


class TestCheckpointIntegration:
    """测试检查点集成场景"""

    def test_resume_training_scenario(self):
        """测试恢复训练完整场景"""
        model = ResNet12(num_classes=5)
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'checkpoint.pth')

            # 记录当前模型输出（在训练前）
            x = torch.randn(2, 3, 84, 84)
            y = torch.randint(0, 5, (2,))

            model.eval()
            with torch.no_grad():
                logits_before_training = model(x).clone()

            # 训练一步
            model.train()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 保存训练后的状态
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=5,
                best_acc=0.65,
                save_path=save_path
            )

            # 创建新模型和优化器（模拟新会话）
            model_new = ResNet12(num_classes=5)
            optimizer_new = optim.SGD(model_new.parameters(), lr=0.1)

            # 加载检查点
            metadata = load_checkpoint(
                save_path,
                model=model_new,
                optimizer=optimizer_new,
                device='cpu'
            )

            # 验证从正确的 epoch 恢复
            assert metadata['epoch'] == 5
            assert metadata['best_acc'] == 0.65

            # 验证训练后的模型输出一致
            model_new.eval()
            with torch.no_grad():
                logits_after = model_new(x)

            model.eval()
            with torch.no_grad():
                logits_original = model(x)

            assert torch.allclose(logits_original, logits_after, atol=1e-5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
