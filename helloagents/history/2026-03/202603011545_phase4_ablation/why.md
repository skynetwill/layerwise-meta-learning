# 需求背景 - Phase 4: 消融实验与可视化

**创建时间:** 2026-03-01 15:45
**阶段:** Phase 4 - Ablation Studies & Visualization
**类型:** 实验验证与分析

---

## 业务价值

### 核心问题
Phase 3已实现层级元梯度算法，但需要通过科学实验验证以下核心假设：
1. **层级自适应是否优于全局超参数**：元学习是否真的比静态基线更优？
2. **学习率和权重衰减的独立贡献**：两者是否都必要，还是只需要其中一个？
3. **层级差异是否符合预期**：浅层（Block1-2）和深层（Block3-4）的学习率是否真的存在差异？

### 解决方案
通过系统的消融实验（Ablation Studies）和可视化分析，回答以上问题并为论文撰写（Phase 5）提供实验数据支撑。

**核心实验设计:**
1. **方法对比实验**: 元学习 vs 静态基线 vs 网格搜索
2. **消融实验**: 层级适应 vs 全局适应；仅LR vs 仅WD vs LR+WD
3. **可视化分析**: 学习率演化曲线、损失曲线对比、性能热图

### 预期收益
- **学术价值**: 提供充分的实验证据支撑论文核心观点
- **工程价值**: 确定最佳配置，为实际应用提供指导
- **可解释性**: 通过可视化揭示元学习的内在机制

---

## 技术需求

### 核心功能

#### 1. 消融实验框架
**目标**: 自动化运行多组对比实验，记录和对比性能指标

**实验矩阵**:
```
方法维度:
- Baseline Static（静态基线，全局LR=0.1, WD=5e-4）
- Meta Layer-wise（层级元学习，LR+WD）
- Meta Global（全局元学习，所有层共享LR+WD）
- Meta LR-only（层级元学习，仅优化LR，WD固定为5e-4）
- Meta WD-only（层级元学习，仅优化WD，LR固定为0.01）

数据集维度:
- Synthetic（合成数据集，快速验证）
- miniImageNet（真实数据集，最终性能）

Few-shot配置维度:
- 5-way 1-shot
- 5-way 5-shot
```

**性能指标**:
- 验证集准确率（均值 ± 95% CI）
- 查询集损失
- 训练时间
- 元梯度范数（仅元学习方法）

#### 2. 可视化系统
**目标**: 生成高质量的论文级可视化图表

**图表类型**:
1. **学习率演化曲线** (Line Plot)
   - X轴: Epoch
   - Y轴: Layer-wise Learning Rate
   - 4条曲线: Block1, Block2, Block3, Block4
   - 验证假设: 浅层LR < 深层LR

2. **性能对比柱状图** (Bar Chart)
   - X轴: 方法（Baseline, Meta Layer-wise, Meta Global, etc.）
   - Y轴: Accuracy (%)
   - 误差棒: 95% Confidence Interval
   - 分组: 5-way 1-shot, 5-way 5-shot

3. **训练损失曲线** (Line Plot)
   - X轴: Epoch
   - Y轴: Query Loss
   - 多条曲线: 各实验方法
   - 平滑处理: Moving Average

4. **超参数热图** (Heatmap)
   - X轴: Layer Index (Block1-4)
   - Y轴: Epoch
   - 颜色: Learning Rate值
   - 用于观察层级学习率的时间演化模式

5. **消融实验对比表** (Table)
   - 行: 实验配置（LR-only, WD-only, LR+WD, etc.）
   - 列: 准确率、损失、训练时间
   - 高亮最优值

#### 3. 实验管理工具
**目标**: 追踪实验配置、自动保存结果、便于复现

**功能需求**:
- 实验配置序列化（YAML/JSON）
- 结果自动保存（CSV/JSON）
- 实验日志记录（Tensorboard/wandb）
- Checkpoint管理（最佳模型保存）

---

## 核心场景

### 场景 1: 运行完整消融实验
**用户故事:**
作为研究者，我希望一键运行所有消融实验，自动生成对比结果。

**操作流程:**
1. 运行 `python run_ablation.py --dataset synthetic --quick`
2. 系统自动运行5组实验：
   - Baseline Static
   - Meta Layer-wise
   - Meta Global
   - Meta LR-only
   - Meta WD-only
3. 每组实验训练20 epoch，保存checkpoint和日志
4. 自动生成汇总表格（results/ablation_summary.csv）

**验收标准:**
- 所有5组实验成功运行
- 结果保存到 `results/ablation_YYYYMMDD_HHMMSS/`
- 汇总表格包含准确率、损失、训练时间

### 场景 2: 生成可视化图表
**用户故事:**
作为研究者，我希望从训练日志生成论文级别的可视化图表。

**操作流程:**
1. 运行 `python visualize.py --log-dir logs/meta_training --output-dir figures/`
2. 系统读取TensorBoard日志
3. 生成5种图表（学习率演化、性能对比、损失曲线、热图、对比表）
4. 保存为高分辨率图片（PNG 300 DPI）和矢量图（PDF）

**验收标准:**
- 图表清晰美观（使用seaborn/matplotlib样式）
- 包含图例、轴标签、标题
- 符合论文投稿要求（IEEE/CVPR格式）

### 场景 3: 快速实验验证
**用户故事:**
作为研究者，我希望在合成数据集上快速验证新配置。

**操作流程:**
1. 修改配置文件 `configs/ablation.yaml`
2. 运行 `python run_ablation.py --config configs/ablation.yaml --quick`
3. 系统在合成数据集上训练2 epoch（快速测试）
4. 输出初步结果

**验收标准:**
- 2 epoch训练完成时间 < 10分钟（CPU）
- 结果包含准确率、损失、元梯度范数

---

## 非功能需求

### 实验效率
- **并行执行**: 支持多进程并行运行实验（如果硬件允许）
- **中断恢复**: 实验中断后可从上次checkpoint恢复
- **资源管理**: 自动检测GPU可用性，合理分配资源

### 可复现性
- **随机种子固定**: 所有实验使用相同随机种子（seed=42）
- **配置记录**: 每个实验保存完整配置（YAML）
- **环境信息**: 记录Python版本、PyTorch版本、CUDA版本

### 可扩展性
- **新方法集成**: 易于添加新的对比方法（如AutoML）
- **新指标支持**: 易于添加新的评估指标（如收敛速度）
- **新可视化**: 模块化设计，易于添加新图表类型

---

## 依赖关系

### 前置条件（已完成）
- ✅ Phase 1-3: 数据加载器、骨干网络、元学习算法
- ✅ 合成数据集可用
- ✅ 元学习训练脚本正常工作

### 技术依赖
- matplotlib >= 3.5.0（可视化）
- seaborn >= 0.12.0（高质量图表）
- pandas >= 1.4.0（数据处理）
- scipy >= 1.8.0（统计分析）
- tensorboard >= 2.9.0（已安装）

### 数据依赖
- 合成数据集（data_synthetic/）
- miniImageNet数据集（可选，用于最终验证）
- Phase 3训练的checkpoint（checkpoints/meta_best.pth）

### 后续阶段
- Phase 5: 论文撰写（使用Phase 4生成的图表和实验数据）

---

## 风险与挑战

### 技术风险

1. **实验时间过长**
   **风险等级**: 中
   **描述**: 5组实验 × 100 epoch 可能耗时数天（如果使用CPU）
   **缓解措施**:
   - 先在合成数据集上快速验证（--quick模式）
   - 使用GPU加速（如果可用）
   - 并行运行独立实验

2. **结果差异不显著**
   **风险等级**: 低
   **描述**: 元学习可能没有显著优于静态基线
   **缓解措施**:
   - 增加训练epoch数（100 → 200）
   - 调整超参数搜索空间
   - 使用更复杂的数据集（miniImageNet）

3. **可视化质量不达标**
   **风险等级**: 低
   **描述**: 自动生成的图表可能不符合论文投稿要求
   **缓解措施**:
   - 使用seaborn预设主题（论文风格）
   - 支持手动调整图表参数（字体大小、颜色）
   - 生成高分辨率图片（300 DPI）

### 时间风险
- **完整实验耗时**: 在CPU上可能需要2-3天
- **缓解措施**: 先运行快速模式验证流程，再提交长时间训练任务

---

## 成功标准

### 功能完整性
- [x] `run_ablation.py` 实现并成功运行5组实验
- [x] `visualize.py` 生成5种图表
- [x] `configs/ablation.yaml` 配置文件
- [x] 实验结果自动保存和汇总

### 实验质量
- [x] 所有实验成功完成（无崩溃或异常）
- [x] 结果具有统计显著性（95% CI不重叠）
- [x] 元学习方法准确率 > 静态基线（至少+2个百分点）

### 可视化质量
- [x] 图表清晰美观（符合论文标准）
- [x] 支持PNG（位图）和PDF（矢量图）导出
- [x] 包含必要的标注（图例、轴标签、标题）

### 代码质量
- [x] 所有脚本添加Docstring
- [x] 支持命令行参数（argparse）
- [x] 异常处理完善

---

## 参考资料

### 学术论文
- **MAML** (Finn et al., 2017): 消融实验设计参考
- **Meta-SGD** (Li et al., 2017): 层级学习率可视化参考
- **Reptile** (Nichol et al., 2018): 简化元学习方法对比

### 可视化工具
- Seaborn官方文档: https://seaborn.pydata.org/
- Matplotlib论文风格: https://matplotlib.org/stable/gallery/style_sheets/style_sheets_reference.html
- TensorBoard日志解析: https://www.tensorflow.org/tensorboard

---

**优先级:** P1（重要阶段，为论文撰写提供实验数据）
**预估工作量:** 3-4天（包括实验运行时间）
