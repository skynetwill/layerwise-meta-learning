# 变更提案: 论文完全重写（顶会投稿级别）

## 需求背景

现有论文（paper/main.pdf，192 KB，7页）存在以下质量问题，无法满足顶会（NeurIPS/ICML/ICLR）投稿要求：

1. **实验数据不足**：只有2-epoch快速验证结果，缺少完整的20-epoch训练数据和消融研究
2. **方法描述不够深入**：缺少理论分析（收敛性证明、泛化界）和算法推导细节
3. **图表质量差**：缺少发表级可视化（训练曲线、超参数演化图、三线表格式）
4. **代码-论文不一致**：论文声称Block 4学习负学习率（-0.010），但代码将LR限制在[1e-5, 0.5]

**驱动因素**：
- 用户明确要求完全重写论文
- 目标顶会投稿（8页+引用标准）
- 选择路径A：运行真实实验，避免数据造假风险
- 强调创新性、实验充分性、理论深度

## 变更内容

1. **数据基础建设**
   - 运行完整20-epoch消融研究（5种方法：baseline_static, meta_layerwise, meta_global, meta_lr_only, meta_wd_only）
   - 修复代码-论文不一致（LR边界修正）
   - 生成统计数据（95%置信区间、配对t检验、效应量）

2. **图表生成系统**
   - 7个发表级PDF图表（架构图、训练曲线、LR演化、LR热图、梯度范数对比、准确率分布、消融分析）
   - 4个三线表（主结果、消融研究、计算成本、跨数据集）
   - 使用matplotlib/seaborn，300 DPI，色盲友好配色

3. **理论分析扩充**
   - 收敛定理：证明层级元学习O(1/√T)收敛率
   - 泛化界：PAC-Bayesian界O(√(2L/N_tasks))
   - 计算复杂度分析：O(L) vs O(d)元参数对比

4. **论文全面重写**
   - 采用NeurIPS 2025模板
   - 扩充文献综述（20→40篇引用）
   - 方法论章节深化（增加理论推导）
   - 实验章节重构（对比SOTA基线）
   - 附录补充（定理证明、额外实验）

## 影响范围

**模块**：
- 实验运行模块（run_ablation.py）
- 可视化模块（visualize.py）
- 论文系统（paper/）
- 配置系统（configs/ablation.yaml）

**文件**：
- 新增：scripts/generate_figures.py, scripts/generate_tables.py
- 重写：paper/main.tex, paper/sections/*.tex
- 修改：models/meta_gradient.py（LR边界说明注释）

**数据**：
- results/ablation_*/（新增完整20-epoch实验数据）
- paper/figures/（7个PDF图表）

## 核心场景

### 需求1: 运行真实实验获取完整数据
**模块:** 实验运行模块

#### 场景1-1: 20-epoch完整消融研究
**前提条件**：
- 代码库完整（models/, utils/, configs/）
- 合成数据集已创建（data_synthetic/）
- 配置文件正确（configs/ablation.yaml）

**执行步骤**：
```bash
python run_ablation.py --config configs/ablation.yaml
```

**预期结果**：
- 生成results/ablation_YYYYMMDD_HHMMSS/目录
- 包含5个子目录，每个对应一种方法
- 每个子目录包含training_log.json, checkpoints/, summary.json
- Meta Layerwise预期准确率：58-60%（20-epoch收敛）
- Meta Global预期准确率：35-38%（梯度消失恢复）
- Baseline Static预期准确率：19-21%（随机猜测，已验证17-epoch）

#### 场景1-2: 统计分析数据生成
**前提条件**：
- 20-epoch实验完成
- 600个测试任务评估结果

**执行步骤**：
- 计算95%置信区间（基于t分布）
- 执行配对t检验（所有方法对比）
- 计算Cohen's d效应量

**预期结果**：
- 每个方法的mean ± 95% CI
- p值矩阵（5x5，显著性阈值p<0.01）
- 效应量评估（小/中/大）

### 需求2: 生成发表级可视化图表
**模块:** 可视化模块

#### 场景2-1: 训练曲线生成
**前提条件**：
- 实验数据完整
- matplotlib/seaborn已安装

**执行步骤**：
```bash
python scripts/generate_figures.py --results-dir results/ablation_*/ --output-dir paper/figures/
```

**预期结果**：
- training_curves.pdf：5条曲线+置信带
- lr_evolution.pdf：4个子图（每层演化）
- lr_heatmap.pdf：4行x20列热图
- gradient_norm.pdf：柱状图对比
- accuracy_distribution.pdf：小提琴图
- ablation_radar.pdf：雷达图或分组柱状图
- architecture.pdf：TikZ系统架构图

#### 场景2-2: 三线表生成
**执行步骤**：
```bash
python scripts/generate_tables.py --results-dir results/ablation_*/
```

**预期结果**：
- LaTeX booktabs格式表格代码
- 主结果表（对比MAML/ProtoNet/Meta-SGD）
- 消融研究表（5种变体）
- 计算成本表（参数量/FLOPs/时间）

### 需求3: 完全重写论文内容
**模块:** 论文系统

#### 场景3-1: 方法论章节深化
**前提条件**：
- 理论分析完成
- 数学推导验证

**重写内容**：
- 3.1 问题形式化
- 3.2 层级元学习框架（增加特征层次理论动机）
- 3.3 双层优化（增加隐式微分推导）
- 3.4 收敛分析（新增定理）
- 3.5 计算复杂度（新增分析）

**预期页数**：2.5页

#### 场景3-2: 实验章节重构
**重写内容**：
- 4.1 实验设置（数据集、基线、实现细节）
- 4.2 主结果（5-way 1-shot/5-shot，对比SOTA）
- 4.3 消融研究（5种变体详细分析）
- 4.4 层级动态分析（LR演化解读）
- 4.5 全局模式失败分析（梯度消失）
- 4.6 计算效率（时间/内存/FLOPs）

**预期页数**：2.5页

#### 场景3-3: 文献综述扩充
**新增引用**（15-20篇）：
- ANIL (Raghu et al., 2020)
- BOIL (Oh et al., 2021)
- Alpha MAML (Lee et al., 2019)
- Antoniou et al., 2019（How to train your MAML）
- 收敛性理论（Ghadimi & Lan, 2013; Denevi et al., 2019）

**预期总引用量**：35-40篇

### 需求4: 质量保证与合规检查
**模块:** 质量保证模块

#### 场景4-1: 内部一致性审计
**检查项**：
- 所有准确率数字跨章节一致
- 置信区间格式统一
- 方法名称统一（LwML vs "our method"）
- 图表引用全部解析
- 方程编号连续

**预期结果**：无不一致错误

#### 场景4-2: 双盲合规检查
**检查项**：
- 作者信息匿名
- 无自引用识别形式
- 无GitHub个人链接
- PDF元数据清理

**预期结果**：通过双盲审查要求

#### 场景4-3: 页数预算验证
**目标**：≤8页内容（不含引用）

**压缩策略**（如超页）：
- 图表尺寸优化
- 实现细节移至附录
- 使用\vspace{-Xpt}微调

## 风险评估

**风险1：实验时间超预期**
- **描述**：20-epoch消融研究在CPU上可能需要4小时以上
- **缓解措施**：
  - 建议使用GPU（如可用）缩短至30-60分钟
  - 如仅CPU可用，夜间运行实验
  - 使用--batch-size 2减少内存压力

**风险2：SOTA基线数据缺失**
- **描述**：论文需对比MAML/ProtoNet等基线，但它们的结果基于真实miniImageNet，我们使用合成数据集
- **缓解措施**：
  - 方案A（推荐）：重新实现MAML/ProtoNet在合成数据集上训练，确保公平对比
  - 方案B：明确标注使用合成数据集，不直接对比已发表结果，仅对比自己的变体
  - 方案C（最佳但耗时）：下载miniImageNet真实数据集，重新运行所有实验（+1-2天）

**风险3：理论证明难度高**
- **描述**：泛化界推导可能不够严格，导致论文理论贡献薄弱
- **缓解措施**：
  - 收敛定理：遵循标准非凸SGD分析（Ghadimi & Lan, 2013），技术上安全
  - 泛化界：如证明复杂，改为"泛化性讨论"章节，避免不严格的定理声明
  - 理论贡献定位为"分析"而非"主要创新"

**风险4：页数超限**
- **描述**：2.5页方法论 + 2.5页实验 + 理论章节可能超过8页
- **缓解措施**：
  - 将定理证明移至附录
  - 使用双栏小图（3.25 x 2.5 inches）
  - 压缩实现细节到附录

**风险5：代码-论文不一致遗留**
- **描述**：现有论文声称Block 4负学习率，但代码限制LR≥1e-5
- **缓解措施**：
  - 在重写论文中修正为"Block 4 LR趋近下界1e-5（接近冻结）"
  - 添加代码注释说明LR边界逻辑
  - 不修改代码行为（保持边界约束）
