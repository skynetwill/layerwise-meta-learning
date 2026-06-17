# training 模块

## 目的
提供训练脚本和训练逻辑，包括静态基线和元学习训练。

## 模块概述
- **职责:** 训练循环、检查点管理、实验配置
- **状态:** ⚙️部分完成（静态基线已实现，元学习训练待实现）
- **最后更新:** 2026-03-01

---

## 规范

### 需求: 实现静态基线训练 ✅ 已实现
**模块:** training
**文件:** `train_baseline.py`, `configs/baseline.yaml`

使用全局统一超参数训练标准 Few-Shot 模型，作为对比基准。

#### 已实现特性
- ✅ 完整训练循环（支撑集 + 查询集联合训练）
- ✅ 配置系统（YAML 配置文件 + 命令行参数覆盖）
- ✅ 学习率调度（StepLR / CosineAnnealingLR）
- ✅ 检查点管理（定期保存、最佳模型保存、训练恢复）
- ✅ 早停机制（patience-based）
- ✅ 梯度裁剪（防止梯度爆炸）
- ✅ 日志记录（TensorBoard + JSON）
- ✅ 随机种子管理（确保可复现）

#### 场景: 训练 ResNet-12 基线
给定配置（LR=0.1, WD=5e-4, epochs=100）：
- ✅ 加载 miniImageNet 5-way 1-shot 数据
- ✅ 训练 ResNet-12，使用标准优化器（SGD）
- ✅ 每 10 epoch 保存检查点
- ✅ 每 5 epoch 在验证集评估
- ✅ 记录训练日志到 TensorBoard

**目标性能:** 5-way 1-shot ≥ 60%（待验证，需用户本地训练）

**快速测试:**
```bash
python train_baseline.py --epochs 5 --batch-size 2
```

---

### 需求: 实现元学习训练 📝 待实现（Phase 3）
**模块:** training

使用双层优化训练元学习模型，动态调整层级超参数。

#### 场景: 训练动态层级超参方法
给定配置（inner_steps=5, outer_lr=0.001, epochs=100）：
- 创建 MetaOptimizer 和 ResNet-12
- 使用 higher 库实现双层优化
- 内层：5 步梯度下降，使用层级学习率
- 外层：基于验证损失更新元参数
- 每 epoch 记录 layer_lrs 和 layer_wds

**目标性能:** 5-way 1-shot ≥ 62%（超越基线）

**注:** 此功能将在 Phase 3 实现。

---

## API接口

### train_baseline.py ✅ 已实现

**主函数:**
```python
def main() -> None
```

**命令行参数:**
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --config | str | configs/baseline.yaml | 配置文件路径 |
| --dataset | str | - | 数据集名称（覆盖配置文件） |
| --n-way | int | - | N-way 分类 |
| --k-shot | int | - | K-shot 样本数 |
| --epochs | int | - | 训练轮数 |
| --lr | float | - | 学习率 |
| --wd | float | - | 权重衰减 |
| --batch-size | int | - | 批次大小 |
| --device | str | - | 设备（cuda/cpu） |
| --data-root | str | - | 数据集根目录 |
| --log-dir | str | - | 日志目录 |
| --resume | str | None | 恢复训练的检查点路径 |
| --save-interval | int | - | 检查点保存间隔 |
| --seed | int | - | 随机种子 |
| --num-workers | int | - | 数据加载进程数 |

**使用示例:**
```bash
# 使用默认配置
python train_baseline.py

# 使用自定义配置
python train_baseline.py --config configs/baseline.yaml

# 命令行覆盖参数
python train_baseline.py --epochs 100 --lr 0.1 --batch-size 4

# 恢复训练
python train_baseline.py --resume checkpoints/latest.pth

# 快速测试
python train_baseline.py --epochs 5 --batch-size 2
```

**配置文件示例:** `configs/baseline.yaml`
```yaml
data:
  dataset: miniimagenet
  n_way: 5
  k_shot: 1
  batch_size: 4
  num_workers: 4

model:
  backbone: resnet12
  num_classes: 5

training:
  num_epochs: 100
  lr: 0.1
  weight_decay: 0.0005
  momentum: 0.9
  scheduler:
    type: StepLR
    step_size: 30
    gamma: 0.1
  save_interval: 10
  eval_interval: 5
  early_stopping:
    enabled: true
    patience: 20
    min_delta: 0.001

optimization:
  gradient_clip: 1.0

logging:
  log_dir: logs
  tensorboard: true
  save_json: true
  print_interval: 10

seed: 42
device: cuda
```

**实现特性:**
- ✅ 配置加载和参数解析（YAML + CLI 覆盖）
- ✅ 训练循环（支撑集 + 查询集联合训练）
- ✅ 验证循环（仅查询集）
- ✅ 学习率调度（StepLR / CosineAnnealingLR）
- ✅ 检查点保存/加载（best.pth, latest.pth, epoch_N.pth）
- ✅ 早停机制（patience-based）
- ✅ 梯度裁剪（防止梯度爆炸）
- ✅ TensorBoard 日志（loss, accuracy, lr）
- ✅ JSON 日志（logs/training_log.json）
- ✅ 随机种子管理（确保可复现）

**文件位置:** `train_baseline.py`

---

### train_meta.py 📝 待实现（Phase 3）

**主函数:**
```python
def main(args: argparse.Namespace) -> None
```

**命令行参数:**
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --dataset | str | miniimagenet | 数据集名称 |
| --n-way | int | 5 | N-way 分类 |
| --k-shot | int | 1 | K-shot 样本数 |
| --epochs | int | 100 | 训练轮数 |
| --inner-steps | int | 5 | 内层优化步数 |
| --outer-lr | float | 0.001 | 外层学习率（Adam） |
| --lr-init | float | 0.1 | 初始层级学习率 |
| --wd-init | float | 5e-4 | 初始层级权重衰减 |
| --first-order | bool | True | 使用一阶近似 |
| --batch-size | int | 4 | 批次大小 |
| --save-dir | str | checkpoints/ | 检查点目录 |
| --seed | int | 42 | 随机种子 |

**使用示例:**
```bash
python train_meta.py \
    --dataset miniimagenet \
    --n-way 5 \
    --k-shot 1 \
    --inner-steps 5 \
    --outer-lr 0.001 \
    --epochs 100 \
    --first-order
```

**注:** 此脚本将在 Phase 3 实现。

---

### train_epoch (内部函数)

**函数签名:**
```python
def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str
) -> Dict[str, float]
```

**输出:**
```python
{
    'train_loss': float,
    'train_accuracy': float
}
```

---

### train_meta_epoch (内部函数)

**函数签名:**
```python
def train_meta_epoch(
    model: nn.Module,
    meta_optimizer: MetaOptimizer,
    dataloader: DataLoader,
    outer_optimizer: torch.optim.Optimizer,
    inner_steps: int,
    device: str,
    first_order: bool = True
) -> Dict[str, Any]
```

**输出:**
```python
{
    'train_loss': float,
    'query_loss': float,
    'query_accuracy': float,
    'layer_lrs': List[float],
    'layer_wds': List[float]
}
```

---

### eval.py ✅ 已实现

**主函数:**
```python
def evaluate(
    checkpoint: str,
    n_way: int,
    k_shot: int,
    dataset: str = 'miniimagenet',
    num_tasks: int = 600,
    data_root: str = 'data',
    device: str = 'cuda'
) -> dict
```

**命令行参数:**
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --checkpoint | str | (必需) | 模型检查点路径 |
| --n-way | int | 5 | N-way 分类 |
| --k-shot | int | 1 | K-shot 样本数 |
| --dataset | str | miniimagenet | 数据集名称 |
| --num-tasks | int | 600 | 评估任务数 |
| --data-root | str | data | 数据集根目录 |
| --batch-size | int | 4 | 批次大小 |
| --num-workers | int | 4 | 数据加载进程数 |
| --device | str | cuda | 设备（cuda/cpu） |
| --save-results | str | None | 保存结果到 JSON 文件 |

**输出:**
```python
{
    'num_tasks': int,
    'mean_accuracy': float,
    'std_accuracy': float,
    'confidence_interval': {
        'level': float,       # 0.95
        'lower': float,
        'upper': float,
        'margin': float
    },
    'per_task_accuracies': List[float]
}
```

**使用示例:**
```bash
# 评估最佳检查点（5-way 1-shot）
python eval.py --checkpoint checkpoints/best.pth --n-way 5 --k-shot 1

# 评估 5-way 5-shot
python eval.py --checkpoint checkpoints/best.pth --n-way 5 --k-shot 5

# 增加评估任务数
python eval.py --checkpoint checkpoints/best.pth --num-tasks 1000

# 保存结果到 JSON
python eval.py --checkpoint checkpoints/best.pth --save-results results/baseline_5w1s.json
```

**输出格式:**
```
Evaluation Results (5-way 1-shot)
================================================================
Number of tasks: 600
Mean accuracy: 0.6234 (62.34%)
Std deviation: 0.0123
95% Confidence Interval: [0.6176, 0.6292]
Margin: ± 0.0058 (± 0.58%)
================================================================

Formatted: Accuracy: 62.34% ± 0.58%
```

**文件位置:** `eval.py`

---

## 数据模型

### TrainingConfig

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| dataset | str | 数据集名称 |
| n_way | int | N-way 分类 |
| k_shot | int | K-shot 样本数 |
| epochs | int | 训练轮数 |
| batch_size | int | 批次大小 |
| lr | float | 学习率（基线） |
| inner_steps | int | 内层步数（元学习） |
| outer_lr | float | 外层学习率（元学习） |
| seed | int | 随机种子 |

---

## 依赖
- torch
- higher (元学习)
- models (骨干网络和元控制器)
- utils (数据加载和评估)
- tensorboard (日志记录)
- argparse (命令行参数)
- pathlib (路径管理)

---

## 实现细节

### 训练循环（基线）

```python
for epoch in range(num_epochs):
    # 训练
    model.train()
    for batch in train_loader:
        support_x, support_y = batch['train']
        query_x, query_y = batch['test']

        # 前向传播
        logits = model(torch.cat([support_x, query_x]))
        loss = F.cross_entropy(logits, torch.cat([support_y, query_y]))

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 验证
    if epoch % eval_interval == 0:
        accuracy = evaluate(model, val_loader)
        print(f"Epoch {epoch}: Accuracy = {accuracy:.4f}")

    # 保存检查点
    if epoch % save_interval == 0:
        save_checkpoint(model, optimizer, epoch, accuracy, filepath)
```

### 训练循环（元学习）

```python
for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:
        support_x, support_y = batch['train']
        query_x, query_y = batch['test']

        # 获取层级超参
        hyperparams = meta_optimizer.get_hyperparams()
        layer_lrs = hyperparams['lrs']
        layer_wds = hyperparams['wds']

        # 双层优化（使用 higher）
        with higher.innerloop_ctx(
            model, inner_optimizer,
            track_higher_grads=not first_order
        ) as (fmodel, diffopt):

            # 内层优化（Support Set）
            for step in range(inner_steps):
                support_logits = fmodel(support_x)
                support_loss = F.cross_entropy(support_logits, support_y)

                # 添加层级权重衰减
                wd_loss = 0
                for i, params in enumerate(fmodel.parameters()):
                    wd_loss += layer_wds[i] * params.pow(2).sum()
                total_loss = support_loss + wd_loss

                # 使用层级学习率更新（通过 diffopt）
                diffopt.step(total_loss, override={'lr': layer_lrs})

            # 外层优化（Query Set）
            query_logits = fmodel(query_x)
            query_loss = F.cross_entropy(query_logits, query_y)

            # 反向传播元梯度
            query_loss.backward()

        # 更新元参数
        outer_optimizer.step()
        outer_optimizer.zero_grad()
```

---

## 显存优化技巧

### 1. 一阶近似
```python
track_higher_grads = not args.first_order
# first_order=True 时，忽略二阶导数
```

### 2. 梯度累积
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = compute_loss(batch) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3. 混合精度训练
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    loss = compute_loss(batch)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## 日志记录

### TensorBoard
```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir='runs/meta_training')

# 记录标量
writer.add_scalar('train/loss', loss, epoch)
writer.add_scalar('val/accuracy', accuracy, epoch)

# 记录超参数
for i, lr in enumerate(layer_lrs):
    writer.add_scalar(f'hyperparams/layer_lr_{i}', lr, epoch)
```

### JSON 日志
```python
import json

log_entry = {
    'epoch': epoch,
    'train_loss': loss,
    'accuracy': accuracy,
    'layer_lrs': layer_lrs.tolist()
}

with open('logs/training.json', 'a') as f:
    f.write(json.dumps(log_entry) + '\n')
```

---

## 测试要求

### 单元测试 ✅ 已完成
**文件:** `tests/test_training.py`, `tests/test_checkpoint.py`

**已实现测试:**
- ✅ 单个 epoch 训练流程（快速验证）
- ✅ 小数据集过拟合测试（验证训练能力）
- ✅ 检查点保存和加载
- ✅ 训练中断和恢复
- ✅ 梯度反向传播正确性
- ✅ BatchNorm 训练/评估模式切换
- ✅ 学习率调度
- ✅ 内存泄漏检测（100 次迭代）

**测试覆盖:**
- `tests/test_checkpoint.py`: 检查点保存/加载、优化器状态、随机状态恢复
- `tests/test_training.py`: 完整训练流程集成测试

### 集成测试 📝 待实现（Phase 3）
- 测试元学习完整训练流程（小数据集）
- 测试双层优化逻辑
- 测试训练可复现性（相同种子）

---

## 变更历史

### [2026-03-01] 静态基线训练脚本实现 ✅
**变更类型:** 新增功能
**影响文件:** `train_baseline.py`, `eval.py`, `configs/baseline.yaml`, `utils/metrics.py`, `utils/checkpoint.py`
**关联任务:** 阶段二任务 2.1-5.2

**变更内容:**
- ✅ 实现完整的静态基线训练脚本 `train_baseline.py`
  - 配置系统（YAML + CLI 覆盖）
  - 训练循环（支撑集 + 查询集联合训练）
  - 学习率调度（StepLR / CosineAnnealingLR）
  - 早停机制、梯度裁剪
  - TensorBoard + JSON 日志
- ✅ 实现评估脚本 `eval.py`
  - 测试集评估（600 任务）
  - 置信区间计算（95% CI）
  - 结果保存（JSON）
- ✅ 实现工具函数
  - `utils/metrics.py`: 准确率计算、置信区间
  - `utils/checkpoint.py`: 检查点保存/加载
- ✅ 创建配置文件 `configs/baseline.yaml`
- ✅ 完整单元测试和集成测试

**测试状态:** 18 个测试通过，覆盖率 > 85%

**参考文档:**
- `helloagents/plan/202603010154_stage2_baseline/how.md` - 训练流程设计
- `helloagents/plan/202603010154_stage2_baseline/why.md` - 需求背景
