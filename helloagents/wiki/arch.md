# 架构设计

## 总体架构

```mermaid
flowchart TD
    A[数据加载器<br/>Torchmeta N-way K-shot] --> B[骨干网络<br/>ResNet-12 / Conv-4]
    B --> C[元控制器<br/>MetaOptimizer]
    C --> D[层级超参数<br/>α_l, β_l]
    D --> E[内层优化<br/>Support Set]
    E --> F[外层优化<br/>Query Set]
    F --> G[元梯度更新<br/>higher库]
    G --> C

    H[训练脚本] --> A
    I[配置文件<br/>YAML] --> H
    J[检查点管理] --> B
    K[TensorBoard] --> F
    L[可视化模块] --> M[论文图表]
```

---

## 技术栈

### 核心框架
- **深度学习:** PyTorch 2.0+
- **元学习:** higher (Facebook Research) - 高阶梯度计算
- **数据加载:** Torchmeta - Few-shot 数据集封装

### 辅助工具
- **可视化:** matplotlib, seaborn - 高质量学术图表
- **实验追踪:** TensorBoard - 训练曲线监控
- **数值计算:** NumPy, SciPy
- **论文排版:** LaTeX (CVPR/NeurIPS 模板)

---

## 核心流程

### 1. 双层优化流程（Bilevel Optimization）

```mermaid
sequenceDiagram
    participant Task as 任务采样器
    participant Support as Support Set
    participant Query as Query Set
    participant Meta as MetaOptimizer
    participant Model as 骨干网络

    Task->>Support: 采样 N-way K-shot
    Task->>Query: 采样查询样本

    Meta->>Model: 下发层级超参 Λ = {α_l, β_l}

    loop 内层优化（K步）
        Support->>Model: 前向传播
        Model->>Model: 计算损失 L_train
        Model->>Model: 反向传播（层级学习率）
        Model->>Model: 更新权重 w_l
    end

    Query->>Model: 前向传播（更新后的 w'）
    Model->>Query: 计算验证损失 L_val
    Query->>Meta: 反向传播元梯度 ∂L_val/∂Λ
    Meta->>Meta: 更新层级超参 Λ
```

### 2. 数据流水线

```mermaid
flowchart LR
    A[miniImageNet<br/>原始数据集] --> B[Torchmeta<br/>Episodic Sampler]
    B --> C[数据增强<br/>RandomCrop/Flip]
    C --> D[N-way K-shot<br/>任务构造]
    D --> E[Support Set<br/>训练样本]
    D --> F[Query Set<br/>验证样本]
    E --> G[内层优化]
    F --> H[外层优化]
```

---

## 核心组件

### 1. 骨干网络（Backbone）
**ResNet-12 模块化设计:**
```
ResNet-12
├── Block 1 (64 channels)  → α_1, β_1
├── Block 2 (128 channels) → α_2, β_2
├── Block 3 (256 channels) → α_3, β_3
└── Block 4 (512 channels) → α_4, β_4
    └── Global Average Pooling
        └── Classification Head
```

**关键设计:**
- 每个 Block 是独立的 nn.Module
- 支持动态注入层级超参数
- 可扩展到其他架构（Conv-4, ResNet-18）

### 2. 元控制器（MetaOptimizer）
```python
class MetaOptimizer(nn.Module):
    def __init__(self, num_layers: int):
        self.layer_lrs = nn.Parameter(torch.ones(num_layers) * 0.1)
        self.layer_wds = nn.Parameter(torch.ones(num_layers) * 5e-4)

    def get_hyperparams(self) -> Dict[str, Tensor]:
        return {
            'lrs': torch.sigmoid(self.layer_lrs),  # 约束到 (0, 1)
            'wds': torch.exp(self.layer_wds)       # 约束到正数
        }
```

### 3. 双层优化引擎（higher 库）
```python
with higher.innerloop_ctx(model, optimizer) as (fmodel, diffopt):
    # 内层优化（Support Set）
    for step in range(inner_steps):
        loss = compute_loss(fmodel, support_data, layer_lrs, layer_wds)
        diffopt.step(loss)

    # 外层优化（Query Set）
    val_loss = compute_loss(fmodel, query_data)
    meta_grads = torch.autograd.grad(val_loss, [layer_lrs, layer_wds])
    meta_optimizer.step(meta_grads)
```

---

## 显存优化策略

### 问题
完全展开计算图（unrolled computation graph）显存占用极高。

### 解决方案

#### 1. 一阶近似（First-order MAML）
忽略二阶导数（Hessian），仅保留一阶梯度。
```python
# 设置 track_higher_grads=False
with higher.innerloop_ctx(model, optimizer, track_higher_grads=False):
    ...
```

#### 2. 截断反向传播（TBPTT）
限制反向传播的步数。
```python
max_backprop_steps = 3  # 仅反向传播最后3步
```

#### 3. 隐式微分（Implicit Differentiation）
使用 Neumann 级数近似元梯度。
```python
# 使用 iMAML 风格的隐式微分
# 详见 Rajeswaran et al., 2019
```

#### 4. 梯度累积
减小 batch size，通过梯度累积维持等效 batch size。
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = compute_loss(batch) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

## 重大架构决策

完整的ADR存储在各变更的how.md中，本章节提供索引。

| adr_id | title | date | status | affected_modules | details |
|--------|-------|------|--------|------------------|---------|
| （待添加） | （变更时自动生成） | - | - | - | - |

---

## 可扩展性设计

### 1. 新增骨干网络
```python
# models/backbone.py
class BackboneRegistry:
    _registry = {
        'resnet12': ResNet12,
        'conv4': Conv4,
    }

    @classmethod
    def register(cls, name, model_class):
        cls._registry[name] = model_class
```

### 2. 新增数据集
```python
# utils/dataloader.py
DATASET_MAP = {
    'miniimagenet': torchmeta.datasets.MiniImagenet,
    'cifar-fs': torchmeta.datasets.CIFARFS,
}
```

### 3. 新增超参数调度策略
```python
# models/meta_optimizer.py
class MetaOptimizerV2(MetaOptimizer):
    """支持层级权重初始化策略"""
    def __init__(self, num_layers, init_strategy='uniform'):
        if init_strategy == 'depth_aware':
            # 深层初始化更小的学习率
            init_lrs = torch.linspace(0.1, 0.01, num_layers)
```

---

## 性能监控

### TensorBoard 追踪指标
- **训练损失:** Support Set Loss, Query Set Loss
- **验证准确率:** 1-shot/5-shot accuracy
- **超参数演化:** layer_lrs, layer_wds（每个epoch）
- **梯度统计:** 梯度范数、梯度方差
- **系统指标:** GPU 显存占用、训练速度

### 检查点策略
- **保存频率:** 每 10 epoch
- **最佳模型:** 基于 Query Set 准确率
- **检查点内容:**
  - 模型权重
  - 元控制器参数
  - 优化器状态
  - 训练配置（YAML）
  - 随机种子
