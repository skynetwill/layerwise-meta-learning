# models 模块

## 目的
实现骨干网络（Backbone）和元控制器（MetaOptimizer），提供模块化、可扩展的网络架构。

## 模块概述
- **职责:** 定义神经网络架构和元学习组件
- **状态:** ⚙️部分完成（ResNet-12 已实现，MetaOptimizer 待实现）
- **最后更新:** 2026-03-01

---

## 规范

### 需求: 实现模块化 ResNet-12 骨干网络 ✅ 已实现
**模块:** models
**文件:** `models/backbone.py`

ResNet-12 已实现，支持模块化设计，为后续层级超参数注入预留接口。

#### 实现特性
- **模块化 Block 设计:** 4 个独立的 ResNetBlock (64→128→256→512 通道)
- **标准架构:** 每个 Block 包含 3 个卷积层 + BatchNorm + ReLU + MaxPool2d 下采样
- **Kaiming 初始化:** 卷积层使用 He 初始化，BatchNorm 权重初始化为 1
- **特征提取:** 提供 `get_feature_vector()` 方法获取 512 维特征向量
- **灵活分类头:** 支持自定义类别数（num_classes 参数）

#### 当前实现（静态基线版本）
- ✅ 前向传播: 标准前向传播，返回 logits
- ⏳ 层级超参数注入: 预留接口，将在 Phase 3 实现

#### 已验证场景
- ✅ 输入 (batch, 3, 84, 84) → 输出 (batch, num_classes)
- ✅ 特征提取: (batch, 3, 84, 84) → (batch, 512)
- ✅ 梯度反向传播正确性
- ✅ 批次间独立性（无状态）
- ✅ 设备迁移（CPU/CUDA）

---

### 需求: 实现元控制器（MetaOptimizer） 📝 待实现（Phase 3）
**模块:** models

元控制器维护层级超参数（学习率和权重衰减），并通过元梯度更新。

#### 场景: 初始化元控制器
给定 4 层网络，创建 MetaOptimizer 实例：
- 初始化 4 个可学习的学习率参数（默认 0.1）
- 初始化 4 个可学习的权重衰减参数（默认 5e-4）
- 参数注册为 nn.Parameter，可接收梯度

#### 场景: 获取约束后的超参数
调用 `get_hyperparams()` 方法时：
- 学习率通过 sigmoid 约束到 (0, 1)
- 权重衰减通过 exp 约束到正数
- 返回格式为 `{'lrs': Tensor, 'wds': Tensor}`

**注:** 此功能将在 Phase 3（核心算法开发）实现。

---

## API接口

### ResNet12 ✅ 已实现

**类定义:**
```python
class ResNet12(nn.Module):
    def __init__(self, num_classes: int = 5)
```

**参数:**
- `num_classes`: 输出类别数（默认 5，用于 5-way 分类）

**核心方法:**
```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    前向传播

    Args:
        x: 输入图像，shape (batch, 3, 84, 84)

    Returns:
        logits: 分类 logits，shape (batch, num_classes)
    """

def get_feature_vector(self, x: torch.Tensor) -> torch.Tensor:
    """
    提取特征向量（不包含分类头）

    Args:
        x: 输入图像，shape (batch, 3, 84, 84)

    Returns:
        features: 特征向量，shape (batch, 512)
    """
```

**架构:**
- 4 个 ResNetBlock: (3→64), (64→128), (128→256), (256→512)
- AdaptiveAvgPool2d(1): 全局平均池化
- Linear(512, num_classes): 分类头

**参数量:** 约 12M

**文件位置:** `models/backbone.py`

---

### ResNetBlock ✅ 已实现

**类定义:**
```python
class ResNetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int)
```

**架构:**
```
Conv3x3(in_channels, out_channels) → BN → ReLU →
Conv3x3(out_channels, out_channels) → BN → ReLU →
Conv3x3(out_channels, out_channels) → BN → ReLU →
MaxPool2d(2) [下采样]
```

**前向传播:**
```python
def forward(self, x: Tensor) -> Tensor:
    """
    Args:
        x: shape (batch, in_channels, H, W)
    Returns:
        out: shape (batch, out_channels, H//2, W//2)
    """
```

**文件位置:** `models/backbone.py`

---

### MetaOptimizer 📝 待实现（Phase 3）

**类定义:**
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

**核心方法:**
```python
def get_hyperparams(self) -> Dict[str, Tensor]:
    """
    返回约束后的超参数
    """
```

**注:** 此组件将在 Phase 3 实现。

---

### Conv4 📝 待实现（可选）

**类定义:**
```python
class Conv4(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        hidden_dim: int = 64
    )
```

**说明:** 4 层卷积网络，作为轻量级 baseline（可选实现）。

---

## 数据模型

### ResNetBlock

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| conv1 | nn.Conv2d | 第一个卷积层 |
| bn1 | nn.BatchNorm2d | 批归一化 |
| conv2 | nn.Conv2d | 第二个卷积层 |
| bn2 | nn.BatchNorm2d | 批归一化 |
| downsample | nn.Sequential (可选) | 下采样层 |

**前向传播:**
```python
def forward(self, x: Tensor, lr: Optional[float] = None) -> Tensor
```

---

### BackboneRegistry

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| _registry | Dict[str, Type] | 已注册的骨干网络 |

**方法:**
```python
@classmethod
def register(cls, name: str, model_class: Type[nn.Module])

@classmethod
def get(cls, name: str) -> Type[nn.Module]
```

---

## 依赖
- PyTorch (nn.Module, Tensor)
- typing (List, Optional, Dict, Type)

---

## 实现细节

### ResNet-12 Block 结构
```
Block 1 (64 channels):
  Conv2d(3, 64, kernel=3, padding=1)
  BatchNorm2d(64)
  ReLU
  Conv2d(64, 64, kernel=3, padding=1)
  BatchNorm2d(64)
  MaxPool2d(2)

Block 2 (128 channels):
  Conv2d(64, 128, kernel=3, padding=1)
  BatchNorm2d(128)
  ReLU
  Conv2d(128, 128, kernel=3, padding=1)
  BatchNorm2d(128)
  MaxPool2d(2)

Block 3 (256 channels):
  Conv2d(128, 256, kernel=3, padding=1)
  BatchNorm2d(256)
  ReLU
  Conv2d(256, 256, kernel=3, padding=1)
  BatchNorm2d(256)
  MaxPool2d(2)

Block 4 (512 channels):
  Conv2d(256, 512, kernel=3, padding=1)
  BatchNorm2d(512)
  ReLU
  Conv2d(512, 512, kernel=3, padding=1)
  BatchNorm2d(512)
  AdaptiveAvgPool2d(1)
```

### 层级学习率注入机制
在 `higher` 库的上下文中，通过 `diffopt` 的 `param_groups` 为每层设置不同的学习率：

```python
# 在 higher.innerloop_ctx 中
for block_idx, block in enumerate(model.blocks):
    for param in block.parameters():
        param_groups[param]['lr'] = layer_lrs[block_idx]
```

---

## 测试要求

### 单元测试 ✅ 已完成
**文件:** `tests/test_backbone.py`

**已实现测试:**
- ✅ ResNet12 前向传播输出形状（5-way 和自定义类别数）
- ✅ ResNetBlock 输出形状和通道变换
- ✅ 权重初始化（Kaiming 初始化、BatchNorm 初始化）
- ✅ 参数量验证（10M-15M 范围）
- ✅ 梯度反向传播
- ✅ 批次间独立性
- ✅ 设备迁移（CPU/CUDA）
- ✅ 特征向量提取

**覆盖率:** > 90%

### 集成测试 📝 待实现（Phase 3）
- 测试 ResNet12 + MetaOptimizer 联合训练
- 测试层级学习率注入是否生效
- 测试元梯度反向传播正确性

---

## 变更历史

### [2026-03-01] ResNet-12 骨干网络实现 ✅
**变更类型:** 新增功能
**影响模块:** models/backbone.py
**关联任务:** 阶段二任务 1.1-1.4

**变更内容:**
- ✅ 创建 `models/__init__.py` 模块初始化文件
- ✅ 实现 `ResNetBlock` 类（3 层卷积 + BatchNorm + ReLU + MaxPool）
- ✅ 实现 `ResNet12` 类（4 个 Block + GAP + FC 分类头）
- ✅ 添加 Kaiming 初始化
- ✅ 添加 `get_feature_vector()` 方法

**测试状态:** 11 个单元测试通过，覆盖率 > 90%

**参考文档:**
- `helloagents/plan/202603010154_stage2_baseline/how.md` - ResNet-12 架构设计
- `helloagents/plan/202603010154_stage2_baseline/why.md` - 需求背景
