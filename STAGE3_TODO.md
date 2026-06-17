# Stage 3 开发待办 - 层级元梯度算法

**创建时间:** 2026-03-01 03:20
**当前状态:** Stage 1-2 已完成，准备开始 Stage 3

---

## 已完成进度

### ✅ Stage 1: 数学建模与数据管道
- 完整的 Few-Shot Learning 数据加载器（PyTorch 原生实现）
- N-way K-shot 任务采样器
- 数据增强策略（训练/验证/测试）
- 合成数据集生成工具
- 真实数据集下载脚本

### ✅ Stage 2: 骨干网络与静态基线
- ResNet-12 骨干网络（7.83M 参数）
- 基线训练脚本 `train_baseline.py`
- 评估脚本 `eval.py`
- 指标计算（准确率 + 置信区间）
- Checkpoint 管理（保存/加载/恢复训练）
- TensorBoard 日志
- 完整测试套件（47/47 tests passed）

### ✅ 环境验证
- 所有依赖安装完成
- 合成数据集已生成（`data_synthetic/`）
- 2-epoch 训练测试成功（Loss: 11.16 → 2.14）
- 无 Unicode 编码问题

---

## Stage 3 待实现功能

### 核心目标
实现层级元梯度算法，为每一层学习自适应的学习率，提升 Few-Shot Learning 性能。

### 需要创建的文件

#### 1. `models/meta_gradient.py` - 层级元梯度模块
**功能:**
- `LayerWiseMetaLearner` 类：为每层维护独立的元学习率
- `compute_meta_gradient()` 方法：计算元梯度
- `update_meta_parameters()` 方法：更新元学习率
- 支持逐层梯度裁剪和正则化

**技术要点:**
- 使用 `nn.ParameterDict` 存储每层的元学习率
- 内循环：在 support set 上快速适应（使用元学习率）
- 外循环：在 query set 上计算元梯度，更新元学习率
- 梯度隔离：`torch.autograd.grad()` 而非 `.backward()`

#### 2. `train_meta.py` - 元学习训练脚本
**功能:**
- 双层优化循环（内循环 + 外循环）
- 任务级批处理
- 元验证（在验证集上评估泛化性能）
- Checkpoint 保存（包含元学习率状态）

**训练流程:**
```
for each epoch:
    for each task batch:
        # 内循环：快速适应
        clone model
        for k steps:
            compute loss on support set
            update model with meta learning rates

        # 外循环：元优化
        compute loss on query set
        compute meta gradients
        accumulate gradients

    # 批次结束：更新元学习率
    meta optimizer step
```

#### 3. `tests/test_meta_learning.py` - 元学习测试
**测试用例:**
- `test_meta_gradient_computation()` - 元梯度计算正确性
- `test_inner_outer_loop_independence()` - 内外循环独立性
- `test_layer_wise_adaptation()` - 逐层适应能力
- `test_few_shot_generalization()` - Few-Shot 泛化性能
- `test_meta_checkpoint()` - 元学习 checkpoint 保存/加载

---

## 继续开发的步骤

### 方法 1: 直接执行（推荐）
```bash
# 唤醒 Claude 后直接说：
"继续 Stage 3 开发，按照 STAGE3_TODO.md 的计划实现层级元梯度算法"
```

### 方法 2: 逐步执行
```bash
# 步骤 1: 创建元梯度模块
"创建 models/meta_gradient.py，实现 LayerWiseMetaLearner 类"

# 步骤 2: 创建训练脚本
"创建 train_meta.py，实现元学习训练流程"

# 步骤 3: 创建测试
"创建 tests/test_meta_learning.py，验证元学习功能"

# 步骤 4: 运行测试
"运行元学习测试，验证所有功能正确"

# 步骤 5: 快速训练
"在合成数据集上运行 2-epoch 元学习训练，验证流程"
```

---

## 技术参考

### 元梯度计算公式
```
Inner Loop (Fast Adaptation):
θ'_i = θ - α_i * ∇_θ L_support(θ)

Outer Loop (Meta Optimization):
∇_α L_query(θ') = ∂L_query/∂θ' * ∂θ'/∂α
```

### 关键配置参数
```yaml
meta_learning:
  inner_lr: 0.01          # 内循环初始学习率
  outer_lr: 0.001         # 外循环元学习率
  inner_steps: 5          # 内循环适应步数
  first_order: false      # 是否使用一阶近似（FOMAML）
```

### 依赖库
- PyTorch 2.10.0（已安装）
- higher（已安装）- 用于高阶梯度计算
- tensorboard（已安装）
- tqdm（已安装）

---

## 预期结果

### 性能基线（合成数据集）
- Baseline 静态训练：~20% accuracy（随机初始化）
- 元学习目标：>30% accuracy（通过任务适应）

### 验证指标
- 元梯度范数：应随训练逐渐减小
- 内循环损失：应快速下降
- 查询集性能：应优于基线模型

---

## 项目文件结构

```
机器学习桌面研究/
├── models/
│   ├── __init__.py
│   ├── backbone.py          [已完成] ResNet-12
│   └── meta_gradient.py     [待创建] 层级元梯度
├── utils/
│   ├── __init__.py
│   ├── dataloader.py        [已完成] 数据加载器
│   ├── metrics.py           [已完成] 评估指标
│   └── checkpoint.py        [已完成] Checkpoint 管理
├── tests/
│   ├── test_backbone.py     [已完成] 47 tests passed
│   └── test_meta_learning.py [待创建] 元学习测试
├── train_baseline.py        [已完成] 静态基线训练
├── train_meta.py            [待创建] 元学习训练
├── eval.py                  [已完成] 评估脚本
├── data_synthetic/          [已完成] 合成数据集
└── checkpoints/             [已完成] 训练检查点
```

---

## 注意事项

1. **编码问题已修复:** 所有 Unicode 字符已替换为 ASCII（[OK], [FAIL], [WARN]）
2. **数据集:** 当前使用合成数据集，训练结果仅供验证流程
3. **测试优先:** 创建文件后立即运行测试，确保功能正确
4. **渐进式开发:** 先实现核心功能，再优化性能

---

## 快速启动命令

```bash
# 继续开发
"继续 Stage 3 开发"

# 或者详细说明
"按照 STAGE3_TODO.md 实现层级元梯度算法，包括：
1. models/meta_gradient.py
2. train_meta.py
3. tests/test_meta_learning.py"
```

---

**最后更新:** 2026-03-01 03:20
**下次会话:** 直接说 "继续 Stage 3 开发" 即可
