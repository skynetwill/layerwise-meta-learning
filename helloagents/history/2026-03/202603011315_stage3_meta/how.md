# 技术方案 - Stage 3: 层级元梯度算法

**创建时间:** 2026-03-01 13:15
**复杂度:** 高（双层优化，二阶梯度，计算图管理）
**风险等级:** 中高（容易触发计算图错误和内存溢出）

---

## 架构设计

### 系统概览
```
┌─────────────────────────────────────────────────────────────┐
│                     元学习训练流程                            │
├─────────────────────────────────────────────────────────────┤
│  Epoch Loop                                                  │
│    ├─ Task Batch Loop (N tasks)                             │
│    │    ├─ Inner Loop (Support Set Adaptation)              │
│    │    │    ├─ Clone Model (θ → θ')                        │
│    │    │    └─ K-step Gradient Descent with Meta-LR        │
│    │    │         θ'_(t+1) = θ'_t - α_l * ∇L_support(θ'_t)  │
│    │    │                                                    │
│    │    └─ Outer Loop (Query Set Evaluation)                │
│    │         ├─ Compute Loss on Query Set: L_query(θ')      │
│    │         ├─ Compute Meta-Gradient: ∇_α L_query          │
│    │         └─ Accumulate Gradients                        │
│    │                                                         │
│    └─ Meta-Optimizer Step                                   │
│         └─ Update Meta-LRs: α ← α - β * ∇_α L_query         │
│                                                              │
│  Validation (every 10 epochs)                               │
│    └─ Evaluate on Meta-Val Set                              │
└─────────────────────────────────────────────────────────────┘
```

### 核心组件关系
```
┌────────────────┐
│  train_meta.py │  ← 训练脚本（双层优化主循环）
└───────┬────────┘
        │ uses
        ↓
┌──────────────────────────┐
│  LayerWiseMetaLearner    │  ← 元学习器（管理元学习率）
│  - layer_lrs (Parameter) │
│  - layer_wds (Parameter) │
│  - inner_loop_adapt()    │
│  - compute_meta_grad()   │
└───────┬──────────────────┘
        │ uses
        ↓
┌──────────────────────────┐
│  ResNet12 (backbone.py)  │  ← 骨干网络（特征提取）
│  - block1-4              │
│  - forward()             │
└──────────────────────────┘
```

---

## 核心模块设计

### 模块 1: `models/meta_gradient.py`

#### 类设计：LayerWiseMetaLearner

**职责:**
- 管理每层的元学习率（layer_lrs）和权重衰减（layer_wds）
- 执行内循环适应（在 support set 上快速优化）
- 计算外循环元梯度（通过 query set 损失优化元参数）

**核心属性:**
```python
class LayerWiseMetaLearner(nn.Module):
    def __init__(
        self,
        model: nn.Module,               # 骨干网络（ResNet12）
        num_layers: int = 4,            # 层数（对应 ResNet12 的 4 个 Block）
        init_lr: float = 0.01,          # 初始元学习率
        init_wd: float = 5e-4,          # 初始权重衰减
        lr_bounds: Tuple[float, float] = (1e-5, 0.5),  # 学习率边界
        wd_bounds: Tuple[float, float] = (0.0, 1e-2),  # 权重衰减边界
    ):
        super().__init__()

        self.model = model
        self.num_layers = num_layers

        # 元学习率（可学习参数）
        self.layer_lrs = nn.Parameter(
            torch.full((num_layers,), init_lr, dtype=torch.float32)
        )

        # 权重衰减（可学习参数）
        self.layer_wds = nn.Parameter(
            torch.full((num_layers,), init_wd, dtype=torch.float32)
        )

        # 边界约束
        self.lr_bounds = lr_bounds
        self.wd_bounds = wd_bounds
```

**核心方法:**

##### 1. `inner_loop_adapt()` - 内循环适应
```python
def inner_loop_adapt(
    self,
    support_images: torch.Tensor,      # (n_way * k_shot, 3, 84, 84)
    support_labels: torch.Tensor,      # (n_way * k_shot,)
    inner_steps: int = 5,              # 内循环步数
    first_order: bool = False,         # 是否使用一阶近似（FOMAML）
) -> nn.Module:
    """
    在 support set 上执行快速适应

    使用 higher 库隔离内循环计算图，避免手动管理梯度。

    Returns:
        adapted_model: 适应后的模型（临时副本，不修改原模型）
    """
    # 使用 higher 库创建临时上下文
    with higher.innerloop_ctx(
        self.model,
        torch.optim.SGD(self.model.parameters(), lr=1.0),  # 虚拟优化器
        track_higher_grads=(not first_order),              # 二阶梯度控制
    ) as (fmodel, diffopt):

        for step in range(inner_steps):
            # 前向传播
            logits = fmodel(support_images)
            loss = F.cross_entropy(logits, support_labels)

            # 计算梯度
            grads = torch.autograd.grad(
                loss,
                fmodel.parameters(),
                create_graph=(not first_order),  # 保留计算图用于元梯度
            )

            # 层级学习率应用
            adapted_grads = []
            layer_idx = 0
            for param, grad in zip(fmodel.parameters(), grads):
                # 确定当前参数属于哪一层
                # 假设参数按 block1 → block2 → block3 → block4 → fc 顺序排列
                layer_lr = self._get_layer_lr(layer_idx)
                layer_wd = self._get_layer_wd(layer_idx)

                # 应用学习率和权重衰减
                adapted_grad = grad + layer_wd * param  # L2 正则化
                adapted_grads.append(layer_lr * adapted_grad)

                layer_idx = self._update_layer_index(param, layer_idx)

            # 更新模型（使用 higher 的虚拟优化器）
            diffopt.step(adapted_grads)

        return fmodel  # 返回适应后的模型副本
```

##### 2. `compute_meta_gradient()` - 计算元梯度
```python
def compute_meta_gradient(
    self,
    adapted_model: nn.Module,          # 内循环适应后的模型
    query_images: torch.Tensor,        # 查询集图像
    query_labels: torch.Tensor,        # 查询集标签
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算元梯度：∇_α L_query(θ')

    其中 θ' 是通过内循环适应得到的模型参数。

    Returns:
        grad_lrs: 元学习率的梯度 (num_layers,)
        grad_wds: 权重衰减的梯度 (num_layers,)
    """
    # 前向传播（使用适应后的模型）
    logits = adapted_model(query_images)
    query_loss = F.cross_entropy(logits, query_labels)

    # 计算元梯度
    meta_grads = torch.autograd.grad(
        query_loss,
        [self.layer_lrs, self.layer_wds],
        retain_graph=True,  # 保留计算图用于后续任务
    )

    return meta_grads[0], meta_grads[1]  # (grad_lrs, grad_wds)
```

##### 3. `_get_layer_lr()` / `_get_layer_wd()` - 获取层级超参数
```python
def _get_layer_lr(self, layer_idx: int) -> torch.Tensor:
    """获取指定层的学习率（带边界约束）"""
    lr = self.layer_lrs[layer_idx]
    return torch.clamp(lr, self.lr_bounds[0], self.lr_bounds[1])

def _get_layer_wd(self, layer_idx: int) -> torch.Tensor:
    """获取指定层的权重衰减（带边界约束）"""
    wd = self.layer_wds[layer_idx]
    return torch.clamp(wd, self.wd_bounds[0], self.wd_bounds[1])
```

##### 4. `_update_layer_index()` - 参数到层级映射
```python
def _update_layer_index(
    self,
    param: nn.Parameter,
    current_idx: int
) -> int:
    """
    根据参数名称确定所属层级

    ResNet12 参数分组:
    - block1.*  → layer_idx = 0
    - block2.*  → layer_idx = 1
    - block3.*  → layer_idx = 2
    - block4.*  → layer_idx = 3
    - fc.*      → layer_idx = 3 (归入最后一层)
    """
    # 实现时需要根据参数名称动态判断
    # 这里简化为顺序遍历（实际实现需要更精确的映射）
    return current_idx  # 占位符，实际需要根据参数名称判断
```

---

### 模块 2: `train_meta.py`

#### 训练脚本架构

**核心流程:**
```python
def train_meta():
    # 1. 初始化
    model = ResNet12(num_classes=5)
    meta_learner = LayerWiseMetaLearner(model, num_layers=4)
    meta_optimizer = torch.optim.Adam(
        [meta_learner.layer_lrs, meta_learner.layer_wds],
        lr=args.outer_lr,  # 外循环学习率（如 0.001）
    )

    # 2. 数据加载
    train_loader = get_dataloader('train', n_way=5, k_shot=1, batch_size=4)
    val_loader = get_dataloader('val', n_way=5, k_shot=1, batch_size=4)

    # 3. 训练循环
    for epoch in range(args.epochs):
        epoch_query_loss = 0.0
        epoch_query_acc = 0.0

        for task_batch in train_loader:
            # 批次内累积梯度
            meta_optimizer.zero_grad()

            for task in task_batch:
                support_images, support_labels = task['support']
                query_images, query_labels = task['query']

                # 内循环：快速适应
                adapted_model = meta_learner.inner_loop_adapt(
                    support_images, support_labels,
                    inner_steps=args.inner_steps,
                    first_order=args.first_order,
                )

                # 外循环：计算元梯度
                grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
                    adapted_model, query_images, query_labels
                )

                # 累积梯度（任务级平均）
                meta_learner.layer_lrs.grad += grad_lrs / len(task_batch)
                meta_learner.layer_wds.grad += grad_wds / len(task_batch)

                # 记录查询集性能
                with torch.no_grad():
                    query_logits = adapted_model(query_images)
                    query_loss = F.cross_entropy(query_logits, query_labels)
                    query_acc = (query_logits.argmax(1) == query_labels).float().mean()
                    epoch_query_loss += query_loss.item()
                    epoch_query_acc += query_acc.item()

            # 梯度裁剪（防止元梯度爆炸）
            torch.nn.utils.clip_grad_norm_(
                [meta_learner.layer_lrs, meta_learner.layer_wds],
                max_norm=args.grad_clip,  # 如 10.0
            )

            # 更新元学习率
            meta_optimizer.step()

        # 4. 日志记录
        avg_query_loss = epoch_query_loss / len(train_loader)
        avg_query_acc = epoch_query_acc / len(train_loader)

        print(f"Epoch {epoch}: Query Loss={avg_query_loss:.4f}, Query Acc={avg_query_acc:.4f}")

        # TensorBoard 记录
        writer.add_scalar('Meta/QueryLoss', avg_query_loss, epoch)
        writer.add_scalar('Meta/QueryAccuracy', avg_query_acc, epoch)
        writer.add_scalars('Meta/LayerLRs', {
            f'block{i+1}': meta_learner.layer_lrs[i].item()
            for i in range(4)
        }, epoch)

        # 5. 验证（每 10 个 epoch）
        if (epoch + 1) % 10 == 0:
            val_acc = validate_meta(meta_learner, val_loader)
            print(f"Validation Accuracy: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_val_acc:
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'meta_lrs': meta_learner.layer_lrs.data,
                    'meta_wds': meta_learner.layer_wds.data,
                    'meta_optimizer': meta_optimizer.state_dict(),
                    'val_acc': val_acc,
                }, filepath='checkpoints/meta_best.pth')
```

**配置文件 `configs/meta.yaml`:**
```yaml
# 数据配置
dataset: 'miniimagenet'  # 或 'synthetic'
n_way: 5
k_shot: 1
query_size: 15  # 每类查询样本数
batch_size: 4   # 任务批次大小

# 模型配置
backbone: 'resnet12'
num_classes: 5

# 元学习配置
inner_steps: 5          # 内循环步数
inner_lr_init: 0.01     # 初始元学习率
inner_wd_init: 5e-4     # 初始权重衰减
lr_bounds: [1e-5, 0.5]  # 学习率边界
wd_bounds: [0.0, 1e-2]  # 权重衰减边界

# 外循环优化
outer_lr: 0.001         # 元优化器学习率
first_order: false      # 是否使用一阶近似（FOMAML）

# 训练配置
epochs: 100
grad_clip: 10.0         # 梯度裁剪阈值
num_workers: 4
seed: 42

# 日志配置
log_dir: 'logs/'
tensorboard: true
save_interval: 10       # 每 10 个 epoch 保存 checkpoint
```

---

### 模块 3: `tests/test_meta_learning.py`

#### 测试用例设计

**测试覆盖:**
1. **元梯度计算正确性** - 验证元梯度维度和数值范围
2. **内外循环独立性** - 确保内循环不污染原模型
3. **层级适应能力** - 验证不同层的学习率差异
4. **Few-Shot 泛化** - 验证适应后性能提升
5. **Checkpoint 保存/加载** - 验证元学习率状态持久化

**关键测试案例:**

##### 测试 1: 元梯度计算
```python
def test_meta_gradient_computation():
    """测试元梯度计算的正确性"""
    model = ResNet12(num_classes=5)
    meta_learner = LayerWiseMetaLearner(model, num_layers=4)

    # 构造虚拟数据
    support_images = torch.randn(25, 3, 84, 84)  # 5-way 5-shot
    support_labels = torch.arange(5).repeat_interleave(5)
    query_images = torch.randn(25, 3, 84, 84)
    query_labels = torch.arange(5).repeat_interleave(5)

    # 内循环适应
    adapted_model = meta_learner.inner_loop_adapt(
        support_images, support_labels, inner_steps=5
    )

    # 计算元梯度
    grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
        adapted_model, query_images, query_labels
    )

    # 断言：梯度维度正确
    assert grad_lrs.shape == (4,), "元学习率梯度维度错误"
    assert grad_wds.shape == (4,), "权重衰减梯度维度错误"

    # 断言：梯度有限且非零
    assert torch.isfinite(grad_lrs).all(), "元梯度包含 NaN 或 Inf"
    assert grad_lrs.abs().sum() > 0, "元梯度全为零（可能存在计算图断开）"
```

##### 测试 2: 内外循环独立性
```python
def test_inner_outer_loop_independence():
    """测试内循环不修改原模型"""
    model = ResNet12(num_classes=5)
    meta_learner = LayerWiseMetaLearner(model, num_layers=4)

    # 保存原模型参数
    original_params = [p.clone() for p in model.parameters()]

    # 执行内循环
    support_images = torch.randn(25, 3, 84, 84)
    support_labels = torch.arange(5).repeat_interleave(5)
    adapted_model = meta_learner.inner_loop_adapt(
        support_images, support_labels, inner_steps=5
    )

    # 断言：原模型参数未改变
    for orig, curr in zip(original_params, model.parameters()):
        assert torch.allclose(orig, curr, atol=1e-6), \
            "内循环修改了原模型参数（应使用临时副本）"
```

##### 测试 3: 层级适应能力
```python
def test_layer_wise_adaptation():
    """测试不同层的学习率差异"""
    model = ResNet12(num_classes=5)
    meta_learner = LayerWiseMetaLearner(
        model, num_layers=4,
        init_lr=0.01,  # 初始化为相同值
    )

    # 模拟训练（多个任务）
    for _ in range(10):
        support_images = torch.randn(25, 3, 84, 84)
        support_labels = torch.arange(5).repeat_interleave(5)
        query_images = torch.randn(25, 3, 84, 84)
        query_labels = torch.arange(5).repeat_interleave(5)

        adapted_model = meta_learner.inner_loop_adapt(
            support_images, support_labels, inner_steps=5
        )
        grad_lrs, grad_wds = meta_learner.compute_meta_gradient(
            adapted_model, query_images, query_labels
        )

        # 手动更新元学习率
        with torch.no_grad():
            meta_learner.layer_lrs -= 0.001 * grad_lrs

    # 断言：层级学习率应出现差异（至少有一层与初始值不同）
    lrs = meta_learner.layer_lrs.detach()
    assert not torch.allclose(lrs, torch.full_like(lrs, 0.01), atol=1e-3), \
        "层级学习率未产生差异（元学习可能失败）"
```

---

## 变更增量

### ADDED Requirements
**新增的需求/规格:**
- 层级元学习器模块（`LayerWiseMetaLearner`）- 所属模块: models
- 双层优化训练脚本（`train_meta.py`）- 所属模块: training
- 元学习单元测试（`tests/test_meta_learning.py`）- 所属模块: testing
- 元学习配置文件（`configs/meta.yaml`）- 所属模块: configuration

### MODIFIED Requirements
**修改的需求/规格:**
- ResNet12 模型 → 需要支持参数分组（按层级索引）([变更原因]: 元学习器需要逐层应用不同学习率)
- Checkpoint 管理 → 需要保存元学习率状态 ([变更原因]: 元学习训练恢复需要加载 layer_lrs 和 layer_wds)
- 数据加载器 → 需要返回 support/query 分离的数据 ([变更原因]: 双层优化需要区分内循环和外循环数据)

### REMOVED Requirements
**移除的需求/规格:**
- 无

---

## 数据结构设计

### 元学习器状态
```python
{
    'layer_lrs': torch.Tensor,  # (num_layers,) 每层的元学习率
    'layer_wds': torch.Tensor,  # (num_layers,) 每层的权重衰减
    'bounds': {
        'lr': (float, float),   # 学习率边界
        'wd': (float, float),   # 权重衰减边界
    },
}
```

### Checkpoint 格式
```python
{
    'epoch': int,
    'model_state_dict': OrderedDict,        # ResNet12 权重
    'meta_lrs': torch.Tensor,               # 元学习率
    'meta_wds': torch.Tensor,               # 权重衰减
    'meta_optimizer': OrderedDict,          # 元优化器状态
    'val_acc': float,                       # 验证准确率
    'config': dict,                         # 训练配置
}
```

---

## 性能优化策略

### 内存优化
1. **一阶近似（FOMAML）**
   - 在 `inner_loop_adapt()` 中设置 `first_order=True`
   - 跳过二阶梯度计算，节省约 50% GPU 内存
   - 性能损失 < 1%（经验值）

2. **梯度检查点**
   - 在内循环中使用 `torch.utils.checkpoint.checkpoint()`
   - 以计算时间换内存空间

3. **减少内循环步数**
   - 默认 5 步，可降至 3 步（快速原型验证）

### 计算效率
1. **任务并行处理**
   - 批次内任务可并行计算（当前设计已支持）

2. **混合精度训练**
   - 使用 `torch.cuda.amp.autocast()` 加速
   - 元学习率仍保持 FP32 精度

---

## 风险缓解措施

### 计算图错误
**问题:** `RuntimeError: Trying to backward through the graph a second time`
**解决方案:**
- 使用 `higher.innerloop_ctx` 隔离计算图
- 在 `compute_meta_gradient()` 中设置 `retain_graph=True`（仅当需要多次反向传播时）

### 数值不稳定
**问题:** 元学习率梯度爆炸或消失
**解决方案:**
- 梯度裁剪：`clip_grad_norm_(max_norm=10.0)`
- 学习率边界约束：`torch.clamp(lr, 1e-5, 0.5)`
- 初始化合理值：`init_lr=0.01`（接近静态基线）

### 内存溢出
**问题:** GPU OOM（内循环展开消耗大量内存）
**解决方案:**
- 启用一阶近似（`first_order=True`）
- 减少任务批次大小（`batch_size: 4 → 2`）
- 使用梯度累积（多个小批次模拟大批次）

---

## 依赖关系

### 新增依赖
- `higher` (已安装) - 双层优化库

### 修改文件
- `models/backbone.py` - 添加参数分组方法（如 `get_layer_params()`）
- `utils/checkpoint.py` - 扩展 checkpoint 格式支持元学习率

---

## 实施顺序

1. **阶段 1: 核心模块实现** (优先级: P0)
   - 实现 `LayerWiseMetaLearner` 类
   - 实现 `inner_loop_adapt()` 和 `compute_meta_gradient()`

2. **阶段 2: 训练脚本** (优先级: P0)
   - 实现 `train_meta.py` 主循环
   - 配置文件和命令行参数解析
   - TensorBoard 日志记录

3. **阶段 3: 单元测试** (优先级: P1)
   - 实现 `test_meta_learning.py` 核心测试
   - 覆盖率 > 80%

4. **阶段 4: 快速验证** (优先级: P1)
   - 在合成数据集上运行 2-epoch 测试
   - 验证计算图正确性和内存占用

5. **阶段 5: 完整训练** (优先级: P2)
   - 在真实数据集上训练 100 epoch
   - 性能对比（元学习 vs 静态基线）

---

## 预期输出

### 文件产出
```
models/
  └─ meta_gradient.py        [新增] 层级元学习器
train_meta.py                [新增] 元学习训练脚本
configs/
  └─ meta.yaml               [新增] 元学习配置
tests/
  └─ test_meta_learning.py   [新增] 元学习测试
```

### 性能指标
- **5-way 1-shot 准确率**: 64-66%（基线 60-62%）
- **元学习率收敛**: 梯度范数 < 0.01（50 epoch 后）
- **层级学习率差异**: Block1 LR ≈ 0.005, Block4 LR ≈ 0.05（预期）

### 日志示例
```
Epoch 0: Query Loss=2.145, Query Acc=0.234, Meta-LR Grad Norm=0.152
Epoch 10: Query Loss=1.523, Query Acc=0.452, Meta-LR Grad Norm=0.085
Epoch 50: Query Loss=0.987, Query Acc=0.643, Meta-LR Grad Norm=0.009
Validation Accuracy: 64.32% ± 1.12%
```

---

**评审检查清单:**
- [ ] 架构设计清晰且符合需求
- [ ] 核心算法逻辑正确（双层优化）
- [ ] 风险缓解措施充分（计算图、内存、数值稳定性）
- [ ] 测试覆盖完整（> 80%）
- [ ] 性能优化策略合理
- [ ] 实施顺序可行

---

**最后更新:** 2026-03-01 13:15
