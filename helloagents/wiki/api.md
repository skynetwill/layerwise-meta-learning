# API 手册

## 概述
本项目的"API"主要指Python模块对外暴露的接口，包括模型类、数据加载器、训练函数等。不涉及 Web API 或 REST 接口。

## 认证方式
不适用（本地研究项目）

---

## 核心 API

### models 模块

#### ResNet12
**路径:** `models/backbone.py`

**描述:** 模块化的 ResNet-12 骨干网络，支持层级超参数注入。

**类签名:**
```python
class ResNet12(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        block_channels: List[int] = [64, 128, 256, 512]
    )
```

**参数:**
| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| in_channels | int | 否 | 输入图像通道数（默认3） |
| num_classes | int | 否 | 分类类别数（默认5-way） |
| block_channels | List[int] | 否 | 各Block通道数配置 |

**方法:**
```python
def forward(
    self,
    x: Tensor,
    layer_lrs: Optional[Tensor] = None,
    layer_wds: Optional[Tensor] = None
) -> Tensor
```

**返回:**
```python
{
    "logits": Tensor,  # shape: (batch, num_classes)
    "features": Tensor  # shape: (batch, 512)
}
```

#### MetaOptimizer
**路径:** `models/meta_optimizer.py`

**描述:** 元控制器，维护和更新层级超参数。

**类签名:**
```python
class MetaOptimizer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        lr_init: float = 0.1,
        wd_init: float = 5e-4,
        constraint: str = 'sigmoid'
    )
```

**参数:**
| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| num_layers | int | 是 | 网络层数（ResNet-12为4） |
| lr_init | float | 否 | 学习率初始值 |
| wd_init | float | 否 | 权重衰减初始值 |
| constraint | str | 否 | 约束函数（sigmoid/softplus） |

**方法:**
```python
def get_hyperparams(self) -> Dict[str, Tensor]:
    """
    返回:
        {
            'lrs': Tensor,  # shape: (num_layers,)
            'wds': Tensor   # shape: (num_layers,)
        }
    """
```

---

### utils 模块

#### get_dataloader
**路径:** `utils/dataloader.py`

**描述:** 创建 N-way K-shot 数据加载器。

**函数签名:**
```python
def get_dataloader(
    dataset_name: str,
    n_way: int,
    k_shot: int,
    split: str = 'train',
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True
) -> DataLoader
```

**参数:**
| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| dataset_name | str | 是 | 数据集名称（miniimagenet/cifar-fs） |
| n_way | int | 是 | N-way分类（通常5） |
| k_shot | int | 是 | K-shot样本数（1或5） |
| split | str | 否 | 数据集划分（train/val/test） |
| batch_size | int | 否 | 任务批次大小 |
| num_workers | int | 否 | 数据加载进程数 |
| shuffle | bool | 否 | 是否打乱任务顺序 |

**返回:**
```python
DataLoader  # Torchmeta TaskDataLoader
```

**错误码:**
| 错误码 | 说明 |
|--------|------|
| ValueError | 不支持的数据集名称 |
| FileNotFoundError | 数据集文件缺失 |

**使用示例:**
```python
train_loader = get_dataloader(
    dataset_name='miniimagenet',
    n_way=5,
    k_shot=1,
    split='train',
    batch_size=4
)

for batch in train_loader:
    support_x, support_y = batch['train']
    query_x, query_y = batch['test']
    # ... 训练逻辑
```

---

#### compute_accuracy
**路径:** `utils/metrics.py`

**描述:** 计算分类准确率和置信区间。

**函数签名:**
```python
def compute_accuracy(
    logits: Tensor,
    labels: Tensor,
    confidence: float = 0.95
) -> Tuple[float, float, float]
```

**参数:**
| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| logits | Tensor | 是 | 预测 logits, shape: (N, C) |
| labels | Tensor | 是 | 真实标签, shape: (N,) |
| confidence | float | 否 | 置信区间水平（默认95%） |

**返回:**
```python
(
    accuracy: float,      # 准确率（0-1）
    lower_bound: float,   # 置信区间下界
    upper_bound: float    # 置信区间上界
)
```

---

### training 模块

#### train_meta_epoch
**路径:** `train_meta.py`

**描述:** 执行一个 epoch 的元学习训练。

**函数签名:**
```python
def train_meta_epoch(
    model: nn.Module,
    meta_optimizer: MetaOptimizer,
    dataloader: DataLoader,
    inner_steps: int = 5,
    device: str = 'cuda'
) -> Dict[str, float]
```

**参数:**
| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| model | nn.Module | 是 | 骨干网络 |
| meta_optimizer | MetaOptimizer | 是 | 元控制器 |
| dataloader | DataLoader | 是 | 训练数据加载器 |
| inner_steps | int | 否 | 内层优化步数 |
| device | str | 否 | 设备（cuda/cpu） |

**返回:**
```python
{
    "train_loss": float,      # 平均训练损失
    "query_loss": float,      # 平均查询损失
    "query_accuracy": float,  # 查询准确率
    "layer_lrs": List[float], # 各层学习率
    "layer_wds": List[float]  # 各层权重衰减
}
```

---

## 配置 API

### YAML 配置文件格式
**路径:** `configs/meta_learning.yaml`

```yaml
# 数据配置
data:
  dataset: miniimagenet
  n_way: 5
  k_shot: 1
  batch_size: 4
  num_workers: 4

# 模型配置
model:
  backbone: resnet12
  block_channels: [64, 128, 256, 512]

# 元学习配置
meta:
  inner_steps: 5
  outer_lr: 0.001
  lr_init: 0.1
  wd_init: 0.0005

# 训练配置
training:
  num_epochs: 100
  save_interval: 10
  eval_interval: 5
  seed: 42

# 优化配置
optimization:
  first_order: true  # 使用一阶近似
  gradient_clip: 1.0
  accumulation_steps: 1
```

---

## 常见错误码

| 错误类型 | 说明 | 解决方案 |
|---------|------|---------|
| RuntimeError: Trying to backward through the graph a second time | 计算图重复反向传播 | 使用 `track_higher_grads=False` |
| CUDA out of memory | GPU 显存不足 | 减小 batch_size 或启用梯度累积 |
| ValueError: Invalid dataset name | 不支持的数据集 | 检查 dataset_name 拼写 |
| FileNotFoundError: Dataset not found | 数据集文件缺失 | 运行数据集下载脚本 |

---

## 版本兼容性

| 依赖 | 最低版本 | 推荐版本 | 备注 |
|------|---------|---------|------|
| Python | 3.8 | 3.10 | - |
| PyTorch | 2.0 | 2.1+ | 需要 CUDA 11.7+ |
| Torchmeta | 1.8.0 | 最新 | - |
| higher | 0.2.1 | 最新 | Facebook Research |
| matplotlib | 3.5 | 最新 | 可视化 |
| seaborn | 0.12 | 最新 | 高级可视化 |
