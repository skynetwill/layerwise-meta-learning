# 任务清单: 论文完全重写（顶会投稿级别）

目录: `helloagents/plan/202603032150_paper_rewrite/`

---

## 1. 数据基础建设

- [ ] 1.1 运行完整20-epoch消融研究，验证 why.md#需求1-运行真实实验获取完整数据-场景1-1-20-epoch完整消融研究
  - 命令：`python run_ablation.py --config configs/ablation.yaml`
  - 预期输出：`results/ablation_YYYYMMDD_HHMMSS/`目录，包含5个子目录
  - 验证点：每个方法的training_log.json存在且包含20个epoch数据

- [ ] 1.2 创建统计分析脚本 `scripts/statistical_analysis.py`，验证 why.md#需求1-运行真实实验获取完整数据-场景1-2-统计分析数据生成
  - 实现函数：`compute_confidence_interval()`, `paired_t_test()`, `cohens_d()`
  - 输出：`results/ablation_*/summary_statistics.json`
  - 验证点：包含mean, std, ci_95, p_values_matrix, effect_sizes字段

- [ ] 1.3 在 `models/meta_gradient.py` 添加LR边界说明注释，依赖任务1.1
  - 位置：lr_bounds定义附近（约line 179）
  - 内容：解释为何使用[1e-5, 0.5]边界，Block 4趋近下界的含义
  - 验证点：注释清晰说明代码-论文一致性

## 2. 可视化系统构建

- [ ] 2.1 创建主图表生成脚本 `scripts/generate_figures.py`，验证 why.md#需求2-生成发表级可视化图表-场景2-1-训练曲线生成
  - 配置matplotlib风格：Times New Roman字体，300 DPI
  - 实现色盲友好配色
  - 依赖任务1.2

- [ ] 2.2 生成Figure 1 - architecture.pdf（系统架构图），依赖任务2.1
  - 使用TikZ在LaTeX中绘制
  - 文件：`paper/figures/architecture.tex`（单独文件）
  - 验证点：清晰展示内外循环和元参数矩阵Λ

- [ ] 2.3 生成Figure 2 - training_curves.pdf（训练曲线），依赖任务2.1
  - 5条线 + 置信带
  - 验证点：曲线趋势符合预期（layerwise最高，global最低）

- [ ] 2.4 生成Figure 3 - lr_evolution.pdf（学习率演化），依赖任务2.1
  - 2x2子图，每个block一个
  - 验证点：显示异质性（Block 1下降，Block 2-3上升）

- [ ] 2.5 生成Figure 4 - lr_heatmap.pdf（学习率热图），依赖任务2.1
  - 4行x20列热图
  - 验证点：颜色映射清晰，标注数值

- [ ] 2.6 生成Figure 5 - gradient_norm.pdf（梯度范数对比），依赖任务2.1
  - 柱状图对比layerwise vs global
  - 验证点：显示global模式梯度小1000倍

- [ ] 2.7 生成Figure 6 - accuracy_distribution.pdf（准确率分布），依赖任务2.1
  - 小提琴图，600个测试任务
  - 验证点：layerwise分布更紧凑

- [ ] 2.8 生成Figure 7 - ablation_radar.pdf（消融分析），依赖任务2.1
  - 分组柱状图
  - 验证点：高亮最优方法

- [ ] 2.9 创建三线表生成脚本 `scripts/generate_tables.py`，验证 why.md#需求2-生成发表级可视化图表-场景2-2-三线表生成
  - 输出LaTeX booktabs格式代码
  - 依赖任务1.2

- [ ] 2.10 生成Table 1 - main_results.tex（主结果表），依赖任务2.9
  - 包含MAML, ProtoNet, Meta-SGD, LwML对比
  - 验证点：最优结果加粗和显著性标记

- [ ] 2.11 生成Table 2 - ablation.tex（消融研究表），依赖任务2.9
  - 5种变体 x 2种设置（1-shot, 5-shot）
  - 验证点：使用✓和✗符号，格式清晰

- [ ] 2.12 生成Table 3 - computational_cost.tex（计算成本表），依赖任务2.9
  - 对比元参数数量、FLOPs、训练时间
  - 验证点：突出LwML的O(L)优势

## 3. 理论分析构建

- [ ] 3.1 创建收敛定理证明文件 `paper/sections/appendix_convergence.tex`
  - 定理声明：O(1/√T)收敛率
  - 完整证明：基于Ghadimi & Lan (2013)
  - 验证点：假设清晰，证明逻辑严密

- [ ] 3.2 在 `paper/sections/methodology.tex` 添加收敛分析章节（3.4），依赖任务3.1
  - 定理声明（证明在附录）
  - 假设说明：L-smooth, bounded gradients, box constraints
  - 验证点：与附录引用正确

- [ ] 3.3 在 `paper/sections/methodology.tex` 添加计算复杂度章节（3.5）
  - 表格对比：MAML, Meta-SGD, LwML
  - O(L) vs O(d)分析
  - 验证点：复杂度数字正确（2L=8, d=12M）

- [ ] 3.4 在 `paper/sections/methodology.tex` 添加泛化性讨论小节（3.2末尾）
  - 解释2L << d的意义
  - 引用Khodak et al. (2019)
  - 验证点：避免不严格的定理声明

## 4. 论文内容重写

- [ ] 4.1 迁移至NeurIPS 2025模板，修改 `paper/main.tex`
  - 替换documentclass和包声明
  - 添加附录章节
  - 验证点：编译无错误

- [ ] 4.2 重写 `paper/sections/methodology.tex`（2.5页），验证 why.md#需求3-完全重写论文内容-场景3-1-方法论章节深化，依赖任务3.2, 3.3, 3.4
  - 3.1 Preliminaries（精简）
  - 3.2 Layer-wise Framework（扩充，增加Yosinski引用）
  - 3.3 Bilevel Optimization（增加隐式微分推导）
  - 3.4 Convergence Analysis（新增）
  - 3.5 Computational Complexity（新增）
  - 3.6 Implementation Details（压缩）
  - 验证点：页数约2.5页，包含定理和复杂度分析

- [ ] 4.3 重写 `paper/sections/experiments.tex`（2.5页），验证 why.md#需求3-完全重写论文内容-场景3-2-实验章节重构，依赖任务2.3-2.12
  - 4.1 Experimental Setup
  - 4.2 Main Results（Table 1, Figure 2）
  - 4.3 Ablation Studies（Table 2, Figure 7）
  - 4.4 Layer-wise Dynamics（Figures 3-4）
  - 4.5 Why Global Mode Fails（Figure 5）
  - 4.6 Computational Efficiency（Table 3）
  - 验证点：所有图表和表格正确引用，数字与summary_statistics.json一致

- [ ] 4.4 重写 `paper/sections/introduction.tex`（1.5页），依赖任务4.2, 4.3
  - 6段结构：问题背景、局限性、洞察、方法、贡献、组织
  - 贡献列表编号（3-4项）
  - 验证点：引言预览了方法和结果

- [ ] 4.5 扩充 `paper/sections/related_work.tex`（1页），验证 why.md#需求3-完全重写论文内容-场景3-3-文献综述扩充
  - 2.1 Meta-Learning（扩充ANIL, BOIL）
  - 2.2 Layer-wise Adaptation（新增：ULMFiT, LARS）
  - 2.3 Hyperparameter Meta-Learning（扩充Alpha MAML）
  - 验证点：引用数量达到分配目标

- [ ] 4.6 重写 `paper/sections/abstract.tex`（150-200词），依赖任务4.2, 4.3, 4.4
  - Problem-Approach-Results-Impact结构
  - 包含最强结果数字
  - 验证点：字数在范围内，结构清晰

- [ ] 4.7 重写 `paper/sections/conclusion.tex`（0.5页），依赖任务4.2, 4.3
  - 1段总结
  - 1段局限性和未来工作
  - 验证点：呼应引言的贡献

- [ ] 4.8 创建 `paper/sections/appendix.tex`，依赖任务3.1
  - A.1: 收敛定理证明（引用appendix_convergence.tex）
  - A.2: 额外实验结果
  - A.3: 实现细节
  - 验证点：与正文引用一致

- [ ] 4.9 扩充 `paper/references.bib`，依赖任务4.5
  - 新增15-20篇引用
  - 总量达到35-40篇
  - 验证点：所有引用在正文中被引用

- [ ] 4.10 移除 `paper/sections/discussion.tex`，将内容合并至实验和结论，依赖任务4.3, 4.7
  - "Why Layer-wise Works" → experiments.tex 4.4
  - "Global Mode Failure" → experiments.tex 4.5
  - "Limitations" → conclusion.tex
  - 验证点：main.tex不再引用discussion.tex

## 5. 质量保证与验证

- [ ] 5.1 创建一致性检查脚本 `scripts/consistency_check.py`，验证 why.md#需求4-质量保证与合规检查-场景4-1-内部一致性审计，依赖任务4.3, 4.9
  - 检查准确率数字一致性
  - 检查方法名称统一性
  - 检查图表引用解析
  - 验证点：无不一致错误

- [ ] 5.2 页数预算验证，编译PDF并检查页数，验证 why.md#需求4-质量保证与合规检查-场景4-3-页数预算验证，依赖任务4.1-4.10
  - 目标：≤8页内容（不含引用）
  - 如超页：压缩图表、移动细节至附录
  - 验证点：内容页数≤8

- [ ] 5.3 双盲合规检查，验证 why.md#需求4-质量保证与合规检查-场景4-2-双盲合规检查，依赖任务4.1-4.10
  - 检查作者信息匿名
  - 检查无识别性自引用
  - 检查无GitHub个人链接
  - 验证点：通过双盲要求

- [ ] 5.4 LaTeX编译验证，依赖任务4.1-4.10
  - 运行完整编译周期：pdflatex → bibtex → pdflatex → pdflatex
  - 检查无警告（undefined references, overfull hbox）
  - 验证点：干净编译，PDF正确生成

## 6. 安全检查

- [ ] 6.1 执行安全检查（按G9: 学术诚信、数据真实性、双盲合规），依赖任务1.1, 5.3
  - 验证实验数据来自真实运行（非模拟）
  - 验证双盲格式正确
  - 验证无剽窃内容
  - 验证点：通过学术诚信检查

## 7. 文档更新

- [ ] 7.1 更新 `helloagents/CHANGELOG.md`，依赖任务5.4
  - 添加新版本条目（v0.7.0）
  - 记录论文重写完成
  - 记录7个图表、4个表格、理论分析新增

- [ ] 7.2 更新 `CLAUDE.md`，依赖任务5.4
  - 更新论文状态为"顶会投稿就绪"
  - 更新图表清单
  - 更新实验结果数字（20-epoch完整数据）

- [ ] 7.3 更新 `helloagents/progress.md`，依赖任务1.1, 5.4
  - 记录实验执行结果
  - 记录论文重写里程碑
  - 记录遇到的问题和解决方案

## 8. 最终交付

- [ ] 8.1 生成最终PDF `paper/main.pdf`，依赖任务5.2, 5.4
  - 确认页数≤8页（不含引用）
  - 确认所有图表清晰
  - 确认双盲格式
  - 验证点：可直接提交的PDF

- [ ] 8.2 创建提交检查清单文档 `paper/SUBMISSION_CHECKLIST.md`，依赖任务8.1
  - 列出NeurIPS投稿要求
  - 逐项检查论文是否满足
  - 验证点：所有检查项通过

---

**任务状态符号说明:**
- `[ ]` 待执行
- `[√]` 已完成
- `[X]` 执行失败
- `[-]` 已跳过
- `[?]` 待确认

**依赖关系说明:**
- 任务按编号顺序执行
- "依赖任务X"表示必须在任务X完成后才能开始
- 阶段内任务可并行（如2.3-2.8可同时生成）
