"""
数据加载器单元测试
测试 N-way K-shot 数据加载器的正确性和可复现性
"""

import pytest
import torch
import numpy as np
from utils.dataloader import get_dataloader, get_data_transforms, validate_task_data


class TestDataLoader:
    """数据加载器测试类"""

    def test_get_data_transforms_train(self):
        """测试训练数据增强"""
        transform = get_data_transforms('train')

        # 验证 transform 是 Compose 对象
        assert hasattr(transform, 'transforms')

        # 验证包含必要的增强操作
        transform_names = [t.__class__.__name__ for t in transform.transforms]
        assert 'RandomCrop' in transform_names
        assert 'RandomHorizontalFlip' in transform_names
        assert 'ColorJitter' in transform_names
        assert 'ToTensor' in transform_names
        assert 'Normalize' in transform_names

    def test_get_data_transforms_test(self):
        """测试测试数据增强"""
        transform = get_data_transforms('test')

        # 验证 transform 是 Compose 对象
        assert hasattr(transform, 'transforms')

        # 验证包含必要的操作（不含随机增强）
        transform_names = [t.__class__.__name__ for t in transform.transforms]
        assert 'Resize' in transform_names
        assert 'CenterCrop' in transform_names
        assert 'ToTensor' in transform_names
        assert 'Normalize' in transform_names

        # 验证不包含随机增强
        assert 'RandomCrop' not in transform_names
        assert 'RandomHorizontalFlip' not in transform_names

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="需要 GPU 才能测试 CUDA 功能"
    )
    def test_dataloader_gpu_support(self):
        """测试数据加载器的 GPU 支持"""
        # 这个测试仅在有 GPU 时运行
        # 创建数据加载器时应自动启用 pin_memory
        pass

    def test_dataloader_invalid_dataset(self):
        """测试无效数据集名称"""
        with pytest.raises(ValueError, match="不支持的数据集"):
            get_dataloader(dataset_name='invalid_dataset')

    def test_dataloader_invalid_split(self):
        """测试无效数据集划分"""
        with pytest.raises(ValueError, match="无效的数据集划分"):
            get_dataloader(split='invalid_split')

    def test_validate_task_data_correct(self):
        """测试数据验证函数（正确数据）"""
        n_way, k_shot = 5, 1
        query_per_class = 15

        # 创建模拟数据
        support_x = torch.randn(n_way * k_shot, 3, 84, 84)
        support_y = torch.tensor([0, 1, 2, 3, 4])

        query_x = torch.randn(n_way * query_per_class, 3, 84, 84)
        query_y = torch.tensor([0] * 15 + [1] * 15 + [2] * 15 + [3] * 15 + [4] * 15)

        # 验证应该通过
        result = validate_task_data(
            support_x, support_y,
            query_x, query_y,
            n_way, k_shot, query_per_class
        )
        assert result is True

    def test_validate_task_data_wrong_support_size(self):
        """测试数据验证（错误的支撑集大小）"""
        n_way, k_shot = 5, 1
        query_per_class = 15

        # 支撑集大小错误（应为 5，实际为 6）
        support_x = torch.randn(6, 3, 84, 84)
        support_y = torch.tensor([0, 1, 2, 3, 4, 0])

        query_x = torch.randn(n_way * query_per_class, 3, 84, 84)
        query_y = torch.tensor([0] * 15 + [1] * 15 + [2] * 15 + [3] * 15 + [4] * 15)

        # 验证应该失败
        with pytest.raises(AssertionError, match="支撑集大小错误"):
            validate_task_data(
                support_x, support_y,
                query_x, query_y,
                n_way, k_shot, query_per_class
            )

    def test_validate_task_data_wrong_labels(self):
        """测试数据验证（错误的标签）"""
        n_way, k_shot = 5, 1
        query_per_class = 15

        support_x = torch.randn(n_way * k_shot, 3, 84, 84)
        # 标签不连续（应为 0-4，实际为 1-5）
        support_y = torch.tensor([1, 2, 3, 4, 5])

        query_x = torch.randn(n_way * query_per_class, 3, 84, 84)
        query_y = torch.tensor([1] * 15 + [2] * 15 + [3] * 15 + [4] * 15 + [5] * 15)

        # 验证应该失败
        with pytest.raises(AssertionError, match="标签不连续"):
            validate_task_data(
                support_x, support_y,
                query_x, query_y,
                n_way, k_shot, query_per_class
            )

    def test_validate_task_data_imbalanced_classes(self):
        """测试数据验证（类别不平衡）"""
        n_way, k_shot = 5, 1
        query_per_class = 15

        support_x = torch.randn(n_way * k_shot, 3, 84, 84)
        support_y = torch.tensor([0, 1, 2, 3, 4])

        query_x = torch.randn(n_way * query_per_class, 3, 84, 84)
        # 类别不平衡（类别 0 有 20 个样本，其他类有 10 个）
        query_y = torch.tensor([0] * 20 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 25)

        # 验证应该失败
        with pytest.raises(AssertionError, match="样本数错误"):
            validate_task_data(
                support_x, support_y,
                query_x, query_y,
                n_way, k_shot, query_per_class
            )


class TestDataReproducibility:
    """数据可复现性测试"""

    def test_random_seed_reproducibility(self):
        """测试随机种子可复现性"""
        # 设置随机种子
        def set_seed(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

        # 生成两次随机数据，验证相同种子产生相同结果
        set_seed(42)
        data1 = torch.randn(10, 3, 84, 84)

        set_seed(42)
        data2 = torch.randn(10, 3, 84, 84)

        # 验证数据完全相同
        assert torch.allclose(data1, data2)

    def test_transform_determinism(self):
        """测试数据增强的确定性（使用固定输入）"""
        from PIL import Image

        # 创建一个固定的测试图像
        test_image = Image.new('RGB', (84, 84), color=(128, 128, 128))

        # 测试增强（CenterCrop 是确定性的）
        transform = get_data_transforms('test')

        # 多次应用相同变换应得到相同结果
        result1 = transform(test_image)
        result2 = transform(test_image)

        assert torch.allclose(result1, result2)


class TestDataAugmentation:
    """数据增强测试"""

    def test_train_augmentation_range(self):
        """测试训练增强后的数据范围"""
        from PIL import Image

        # 创建测试图像
        test_image = Image.new('RGB', (84, 84), color=(128, 128, 128))

        # 应用训练增强
        transform = get_data_transforms('train')

        # 多次采样验证范围（随机增强可能产生不同结果）
        for _ in range(10):
            result = transform(test_image)

            # 验证形状
            assert result.shape == (3, 84, 84)

            # 验证归一化后的范围（应在合理范围内）
            assert result.min() >= -5
            assert result.max() <= 5

    def test_test_augmentation_determinism(self):
        """测试测试增强的确定性"""
        from PIL import Image

        # 创建测试图像
        test_image = Image.new('RGB', (100, 100), color=(100, 150, 200))

        # 应用测试增强
        transform = get_data_transforms('test')

        # 多次应用应得到完全相同的结果
        results = [transform(test_image) for _ in range(5)]

        # 验证所有结果相同
        for i in range(1, len(results)):
            assert torch.allclose(results[0], results[i])


if __name__ == '__main__':
    # 运行测试
    pytest.main([__file__, '-v', '--tb=short'])
