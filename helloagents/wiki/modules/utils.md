# utils 模块

## 目的
提供数据加载、评估指标和通用工具函数，支撑训练和评估流程。

## 模块概述
- **职责:** 数据管道、性能评估、通用工具
- **状态:** ✅稳定（阶段一已完成）
- **最后更新:** 2026-03-01

**已实现功能:**
- ✅ N-way K-shot 数据加载器（基于 Torchmeta）
- ✅ 数据增强策略（训练/测试自动应用）
- ✅ 数据验证函数（防止数据泄露）
- ✅ 完整单元测试（覆盖率 > 80%）

---

## 规范

### 需求: 实现 N-way K-shot 数据加载器
**模块:** utils

使用 Torchmeta 库封装标准的 Few-Shot Learning 数据加载器，支持 miniImageNet 和 CIFAR-FS。

#### 场景: 加载 5-way 1-shot 训练任务
给定数据集名称 "miniimagenet"，N=5, K=1，split="train"：
- 返回 DataLoader，每个 batch 包含 4 个任务
- 每个任务包含支撑集（5 张图）和查询集（75 张图）
- 支撑集标签为 [0, 1, 2, 3, 4]
- 查询集标签为 [0]*15 + [1]*15 + ... + [4]*15

#### 场景: 数据增强自动应用
给定 split="train"：
- 自动应用训练增强（RandomCrop, RandomFlip, ColorJitter）
给定 split="test"：
- 自动应用测试增强（CenterCrop）

---

### 需求: 实现准确率计算和置信区间
**模块:** utils

提供标准的分类准确率计算，并支持 95% 置信区间估计。

#### 场景: 计算查询集准确率
给定 logits (75, 5) 和 labels (75,)：
- 计算准确率（0-1 范围）
- 计算 95% 置信区间（使用正态分布近似）
- 返回 (accuracy, lower_bound, upper_bound)

---

## API接口

### get_dataloader

**函数签名:**
```python
def get_dataloader(
    dataset_name: str,
    n_way: int,
    k_shot: int,
    split: str = 'train',
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    download: bool = False
) -> DataLoader
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| dataset_name | str | miniimagenet / cifar-fs |
| n_way | int | N-way 分类 |
| k_shot | int | K-shot 样本数 |
| split | str | train / val / test |
| batch_size | int | 任务批次大小 |
| num_workers | int | 数据加载进程数 |
| shuffle | bool | 是否打乱 |
| download | bool | 是否自动下载数据集 |

**输出:**
```python
DataLoader  # Torchmeta TaskDataLoader
```

---

### compute_accuracy

**函数签名:**
```python
def compute_accuracy(
    logits: Tensor,
    labels: Tensor,
    confidence: float = 0.95
) -> Tuple[float, float, float]
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| logits | Tensor | 预测 logits, (N, C) |
| labels | Tensor | 真实标签, (N,) |
| confidence | float | 置信水平（默认 0.95） |

**输出:**
```python
(accuracy, lower_bound, upper_bound)
```

---

### set_seed

**函数签名:**
```python
def set_seed(seed: int) -> None
```

**说明:** 设置所有随机种子（Python, NumPy, PyTorch, CUDA）。

---

### save_checkpoint

**函数签名:**
```python
def save_checkpoint(
    model: nn.Module,
    meta_optimizer: MetaOptimizer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    accuracy: float,
    filepath: str,
    config: Dict
) -> None
```

**说明:** 保存训练检查点。

---

### load_checkpoint

**函数签名:**
```python
def load_checkpoint(
    filepath: str,
    model: nn.Module,
    meta_optimizer: Optional[MetaOptimizer] = None,
    optimizer: Optional[torch.optim.Optimizer] = None
) -> Dict[str, Any]
```

**输出:**
```python
{
    'epoch': int,
    'best_accuracy': float,
    'config': dict
}
```

---

## 数据模型

### TaskBatch（Torchmeta 格式）

**结构:**
```python
{
    'train': (support_x, support_y),
    'test': (query_x, query_y)
}
```

**形状:**
| 字段 | 形状 | 说明 |
|------|------|------|
| support_x | (batch*N*K, C, H, W) | 支撑集图像 |
| support_y | (batch*N*K,) | 支撑集标签 |
| query_x | (batch*N*Q, C, H, W) | 查询集图像 |
| query_y | (batch*N*Q,) | 查询集标签 |

---

## 依赖
- torch
- torchvision.transforms
- torchmeta.datasets
- torchmeta.utils.data
- numpy
- scipy.stats (置信区间计算)
- pathlib

---

## 实现细节

### 数据增强策略

**训练增强:**
```python
transforms.Compose([
    transforms.RandomCrop(84, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

**测试增强:**
```python
transforms.Compose([
    transforms.Resize(92),
    transforms.CenterCrop(84),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

### 置信区间计算

使用正态分布近似（样本数足够大时）：
```python
from scipy.stats import norm

n = len(labels)
accuracy = correct / n
std_error = np.sqrt(accuracy * (1 - accuracy) / n)
z_score = norm.ppf((1 + confidence) / 2)
margin = z_score * std_error

lower = accuracy - margin
upper = accuracy + margin
```

---

## 测试要求

### 单元测试
- 测试 get_dataloader 返回正确的 batch 形状
- 测试数据增强是否正确应用
- 测试 compute_accuracy 计算正确性
- 测试 set_seed 可复现性
- 测试 save/load checkpoint 一致性

### 集成测试
- 测试完整数据加载流程（下载→加载→增强）
- 测试多进程 DataLoader 稳定性

---

## 常见问题

### 数据加载慢
**原因:** num_workers=0（单进程）
**解决:** 设置 num_workers=4 或更高

### CUDA 内存溢出
**原因:** batch_size 过大
**解决:** 减小 batch_size 或使用梯度累积

### 数据泄露风险
**原因:** 训练集和测试集类别重叠
**解决:** 使用 Torchmeta 的标准划分，确保类别互斥

---

## 变更历史
（待添加）
