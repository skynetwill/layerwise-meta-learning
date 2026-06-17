# 技术设计: 阶段二 - 基干网络搭建与静态基线确立

## 技术方案

### 核心技术
- **PyTorch**: 网络架构和训练
- **TensorBoard**: 训练可视化
- **YAML**: 配置管理
- **JSON**: 日志存储

### 实现要点

#### 1. ResNet-12 架构设计
参考标准 Few-Shot Learning 实现（如 Torchmeta 官方示例）：

```python
class ResNet12(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.block1 = ResNetBlock(3, 64)      # 84x84 -> 42x42
        self.block2 = ResNetBlock(64, 128)    # 42x42 -> 21x21
        self.block3 = ResNetBlock(128, 256)   # 21x21 -> 10x10
        self.block4 = ResNetBlock(256, 512)   # 10x10 -> 5x5
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
```

**ResNetBlock 设计:**
- 3 个卷积层（3x3 kernel）
- BatchNorm + ReLU
- MaxPool2d(2) 下采样
- 残差连接（可选，简化版不使用）

#### 2. 训练流程设计
标准 Few-Shot 训练循环：

```python
for epoch in range(num_epochs):
    for batch in train_loader:
        support_x, support_y = batch['train']
        query_x, query_y = batch['test']

        # 合并支撑集和查询集
        x = torch.cat([support_x, query_y])
        y = torch.cat([support_y, query_y])

        # 前向传播
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

#### 3. 学习率调度策略
使用 StepLR：
- 初始学习率：0.1
- 每 30 epoch 衰减 0.1 倍
- 最终学习率：0.0001（epoch 90+）

备选方案：CosineAnnealingLR

#### 4. 检查点策略
- **定期保存:** 每 10 epoch 保存一次
- **最佳模型:** 验证准确率最高时保存
- **最新模型:** 每 epoch 覆盖保存（用于恢复训练）
- **命名格式:** `checkpoint_epoch_{epoch}_acc_{acc:.2f}.pth`

## 变更增量

> **说明:** 本章节采用 OpenSpec 风格的增量标记，清晰追踪规格变更。

### ADDED Requirements
**新增的需求/规格:**
- 实现 ResNet-12 骨干网络，支持模块化设计
- [所属模块: models]
- 实现静态基线训练脚本，目标性能 5-way 1-shot ≥ 60%
- [所属模块: 根目录训练脚本]
- 实现评估脚本，计算准确率和置信区间
- [所属模块: 根目录评估脚本]
- 实现检查点管理和训练日志系统
- [所属模块: utils]

### ADDED API
**新增的 API 接口:**
- `models.backbone.ResNet12` - ResNet-12 模型类
- `models.backbone.ResNetBlock` - ResNet Block 模块
- `utils.metrics.compute_accuracy` - 准确率计算函数
- `utils.checkpoint.save_checkpoint` - 检查点保存函数
- `utils.checkpoint.load_checkpoint` - 检查点加载函数

### ADDED Data
**新增的数据模型/字段:**
- 训练日志格式（JSON）：包含 epoch, train_loss, val_accuracy, lr
- 检查点格式（.pth）：包含 model_state_dict, optimizer_state_dict, epoch, best_acc

## 文件结构

```
项目根目录/
├── models/
│   ├── __init__.py
│   └── backbone.py                 # ResNet-12 / Conv-4
├── utils/
│   ├── __init__.py
│   ├── dataloader.py               # (已存在)
│   ├── metrics.py                  # 准确率计算
│   └── checkpoint.py               # 检查点管理
├── configs/
│   └── baseline.yaml               # 基线训练配置
├── train_baseline.py               # 基线训练脚本
├── eval.py                         # 评估脚本
├── checkpoints/                    # 模型检查点（.gitignore）
├── logs/                           # 训练日志（.gitignore）
└── runs/                           # TensorBoard 日志（.gitignore）
```

## ResNet-12 详细架构

### Block 结构
```
ResNetBlock (in_channels -> out_channels):
  Conv2d(in_channels, out_channels, 3x3, padding=1)
  BatchNorm2d(out_channels)
  ReLU
  Conv2d(out_channels, out_channels, 3x3, padding=1)
  BatchNorm2d(out_channels)
  ReLU
  Conv2d(out_channels, out_channels, 3x3, padding=1)
  BatchNorm2d(out_channels)
  ReLU
  MaxPool2d(2)  # 下采样
```

### 完整网络
```
Input: (batch, 3, 84, 84)
  ↓
Block1: (batch, 64, 42, 42)
  ↓
Block2: (batch, 128, 21, 21)
  ↓
Block3: (batch, 256, 10, 10)
  ↓
Block4: (batch, 512, 5, 5)
  ↓
AdaptiveAvgPool2d(1): (batch, 512, 1, 1)
  ↓
Flatten: (batch, 512)
  ↓
Linear(512, num_classes): (batch, num_classes)
```

**参数量:** 约 12M

## 配置文件设计（YAML）

```yaml
# configs/baseline.yaml

# 数据配置
data:
  dataset: miniimagenet
  n_way: 5
  k_shot: 1
  batch_size: 4
  num_workers: 4
  data_root: data

# 模型配置
model:
  backbone: resnet12
  num_classes: 5

# 训练配置
training:
  num_epochs: 100
  lr: 0.1
  weight_decay: 0.0005
  momentum: 0.9
  scheduler:
    type: StepLR
    step_size: 30
    gamma: 0.1

  # 检查点
  save_interval: 10      # 每 10 epoch 保存
  eval_interval: 5       # 每 5 epoch 评估

  # 早停
  early_stopping:
    patience: 20         # 20 epoch 无提升则停止
    min_delta: 0.01      # 最小提升幅度 0.1%

# 优化配置
optimization:
  gradient_clip: 1.0     # 梯度裁剪

# 日志配置
logging:
  log_dir: logs
  tensorboard: true
  save_json: true

# 随机种子
seed: 42
```

## 训练日志格式（JSON）

```json
{
  "epoch": 1,
  "timestamp": "2026-03-01T02:00:00",
  "train": {
    "loss": 1.234,
    "accuracy": 0.523,
    "lr": 0.1
  },
  "val": {
    "accuracy": 0.512,
    "loss": 1.456,
    "confidence_interval": [0.505, 0.519]
  },
  "time": {
    "epoch_time": 245.6,
    "total_time": 245.6
  },
  "system": {
    "gpu_memory_mb": 4096
  }
}
```

## 安全与性能

### 安全措施
- **检查点保护:** 保存前验证路径有效性
- **配置验证:** 加载配置时验证所有必需字段
- **错误处理:** 训练中断时自动保存检查点

### 性能优化
- **混合精度训练（可选）:** 使用 AMP 加速训练
- **数据预取:** pin_memory=True（GPU训练）
- **多进程加载:** num_workers=4

## 测试与部署

### 测试策略
**单元测试:**
1. 测试 ResNet-12 前向传播输出形状
2. 测试 ResNetBlock 输出维度
3. 测试检查点保存/加载一致性
4. 测试准确率计算正确性

**集成测试:**
1. 测试完整训练流程（小数据集，1 epoch）
2. 测试从检查点恢复训练
3. 测试早停机制

### 验收标准
- **功能性:**
  - 能成功完成 100 epoch 训练
  - 检查点能正确保存和加载
  - TensorBoard 能正常显示曲线

- **性能:**
  - 5-way 1-shot 验证集准确率 ≥ 60%
  - 5-way 5-shot 验证集准确率 ≥ 75%
  - 训练时间 < 24 小时（单 GPU）

- **质量:**
  - 代码注释完整
  - 无安全漏洞
  - 可复现（固定随机种子）

## 实施顺序

1. **Phase 1:** 实现 ResNet-12（models/backbone.py）
2. **Phase 2:** 实现工具函数（utils/metrics.py, utils/checkpoint.py）
3. **Phase 3:** 实现训练脚本（train_baseline.py）
4. **Phase 4:** 实现评估脚本（eval.py）
5. **Phase 5:** 配置文件和单元测试
6. **Phase 6:** 执行训练并验证性能
