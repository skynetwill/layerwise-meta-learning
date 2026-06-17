# 数据模型

## 概述
本项目主要处理图像分类数据，数据组织遵循 Few-Shot Learning 的 Episodic Training 范式。核心数据结构包括任务（Task）、支撑集（Support Set）和查询集（Query Set）。

---

## 数据集

### miniImageNet

**描述:** 少样本学习的经典基准数据集，从 ImageNet-1K 中精选的子集。

**统计信息:**
| 属性 | 值 |
|------|-----|
| 总类别数 | 100 |
| 每类图像数 | 600 |
| 训练类别 | 64 |
| 验证类别 | 16 |
| 测试类别 | 20 |
| 图像尺寸 | 84×84×3 |

**数据划分:**
- **训练集（train）:** 64 类，每类 600 张，共 38,400 张
- **验证集（val）:** 16 类，每类 600 张，共 9,600 张
- **测试集（test）:** 20 类，每类 600 张，共 12,000 张

**存储路径:**
```
data/miniimagenet/
├── train/
│   ├── class_001/
│   │   ├── image_0001.jpg
│   │   └── ...
│   └── ...
├── val/
└── test/
```

---

### CIFAR-FS

**描述:** 从 CIFAR-100 衍生的 Few-Shot 数据集。

**统计信息:**
| 属性 | 值 |
|------|-----|
| 总类别数 | 100 |
| 每类图像数 | 600 |
| 训练类别 | 64 |
| 验证类别 | 16 |
| 测试类别 | 20 |
| 图像尺寸 | 32×32×3 |

**数据划分:**
与 miniImageNet 相同的类别划分策略。

---

## 任务构造（Episodic Sampling）

### Task 结构

**N-way K-shot 任务:**
```python
{
    'train': (support_x, support_y),  # 支撑集
    'test': (query_x, query_y)         # 查询集
}
```

**张量形状:**
| 字段 | 形状 | 说明 |
|------|------|------|
| support_x | (N×K, C, H, W) | 支撑集图像 |
| support_y | (N×K,) | 支撑集标签（0到N-1） |
| query_x | (N×Q, C, H, W) | 查询集图像 |
| query_y | (N×Q,) | 查询集标签（0到N-1） |

**参数说明:**
- N: way 数（类别数）
- K: shot 数（每类支撑样本数）
- Q: 查询样本数（每类，通常为15）
- C: 通道数（RGB为3）
- H, W: 图像高度和宽度

**示例（5-way 1-shot）:**
```python
# 从 5 个随机类别中采样
# 支撑集: 每类 1 张，共 5 张
# 查询集: 每类 15 张，共 75 张

task = {
    'train': (
        torch.randn(5, 3, 84, 84),  # support_x
        torch.tensor([0, 1, 2, 3, 4])  # support_y
    ),
    'test': (
        torch.randn(75, 3, 84, 84),  # query_x
        torch.tensor([0]*15 + [1]*15 + ... + [4]*15)  # query_y
    )
}
```

---

## 数据增强

### 训练阶段增强
```python
transform = transforms.Compose([
    transforms.RandomCrop(84, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

| 操作 | 参数 | 说明 |
|------|------|------|
| RandomCrop | size=84, padding=8 | 随机裁剪（带填充） |
| RandomHorizontalFlip | p=0.5 | 随机水平翻转 |
| ColorJitter | brightness/contrast/saturation=0.4 | 颜色抖动 |
| Normalize | ImageNet 均值/标准差 | 归一化 |

### 测试阶段增强
```python
transform = transforms.Compose([
    transforms.Resize(92),
    transforms.CenterCrop(84),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

---

## 模型输入/输出

### 骨干网络（ResNet-12）

**输入:**
| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| x | Tensor | (B, 3, 84, 84) | 输入图像 |
| layer_lrs | Tensor (可选) | (4,) | 层级学习率 |
| layer_wds | Tensor (可选) | (4,) | 层级权重衰减 |

**输出:**
| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| logits | Tensor | (B, N) | 分类 logits |
| features | Tensor | (B, 512) | 提取的特征 |

### 元控制器（MetaOptimizer）

**参数（nn.Parameter）:**
| 参数名 | 形状 | 初始值 | 说明 |
|--------|------|---------|------|
| layer_lrs | (L,) | 0.1 | 层级学习率（未约束） |
| layer_wds | (L,) | log(5e-4) | 层级权重衰减（对数空间） |

**输出:**
| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| lrs | Tensor | (L,) | 约束后的学习率（0-1） |
| wds | Tensor | (L,) | 约束后的权重衰减（正数） |

---

## 检查点格式

### 模型检查点
**文件名:** `resnet12_miniimagenet_1shot_epoch050.pth`

**内容:**
```python
{
    'epoch': int,                    # 当前 epoch
    'model_state_dict': OrderedDict, # 模型权重
    'meta_optimizer_state_dict': OrderedDict,  # 元控制器权重
    'optimizer_state_dict': OrderedDict,       # 外层优化器状态
    'config': dict,                  # 训练配置
    'best_accuracy': float,          # 最佳准确率
    'random_state': dict             # 随机种子状态
}
```

**加载示例:**
```python
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
meta_optimizer.load_state_dict(checkpoint['meta_optimizer_state_dict'])
```

---

## 日志格式

### TensorBoard 标量
| 标签 | 类型 | 说明 |
|------|------|------|
| train/support_loss | float | 支撑集损失 |
| train/query_loss | float | 查询集损失 |
| train/query_accuracy | float | 查询集准确率 |
| val/accuracy_1shot | float | 验证集 1-shot 准确率 |
| val/accuracy_5shot | float | 验证集 5-shot 准确率 |
| hyperparams/layer_lr_0 | float | 第0层学习率 |
| hyperparams/layer_lr_1 | float | 第1层学习率 |
| hyperparams/layer_wd_0 | float | 第0层权重衰减 |

### JSON 日志
**文件名:** `logs/meta_training.json`

```json
{
    "epoch": 1,
    "timestamp": "2026-03-01T12:00:00",
    "train": {
        "support_loss": 1.234,
        "query_loss": 1.456,
        "query_accuracy": 0.623
    },
    "val": {
        "accuracy_1shot": 0.612,
        "accuracy_5shot": 0.781,
        "confidence_interval": [0.605, 0.619]
    },
    "hyperparams": {
        "layer_lrs": [0.098, 0.075, 0.052, 0.031],
        "layer_wds": [0.0005, 0.0004, 0.0003, 0.0002]
    },
    "system": {
        "gpu_memory_mb": 4096,
        "epoch_time_sec": 245.6
    }
}
```

---

## 数据验证

### 数据完整性检查
```python
def validate_dataset(dataset_path: str) -> Dict[str, Any]:
    """
    验证数据集完整性
    返回:
        {
            'valid': bool,
            'num_classes': int,
            'num_images_per_class': List[int],
            'issues': List[str]
        }
    """
```

### 任务一致性检查
```python
def validate_task(task: Dict) -> bool:
    """
    检查任务格式是否正确
    - 支撑集和查询集是否包含相同类别
    - 标签是否连续（0到N-1）
    - 张量形状是否匹配
    """
```

---

## 数据隐私与安全

- **数据来源:** miniImageNet 和 CIFAR-FS 均为公开学术数据集
- **使用许可:** 仅限学术研究使用
- **隐私保护:** 不包含个人隐私信息（PII）
- **数据安全:** 本地存储，不上传到外部服务器
