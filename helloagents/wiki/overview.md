# 动态层级超参自适应元学习研究项目

> 本文件包含项目级别的核心信息。详细的模块文档见 `modules/` 目录。

---

## 1. 项目概述

### 目标与背景
实现基于元梯度的少样本视觉动态层级超参自适应优化方法，解决传统元学习中全局超参数无法适应网络不同层级特征异构性的问题。目标是发表顶级会议论文（CVPR/NeurIPS）或获得国奖级别的学术成果。

**核心创新点:**
- 为每个网络层（Block）单独计算并动态下发学习率和权重衰减
- 通过元梯度实现超参数的自动优化
- 从视觉特征提取的层级差异性出发，理论基础扎实

### 范围
- **范围内:**
  - 少样本图像分类任务（N-way K-shot）
  - miniImageNet、CIFAR-FS 数据集
  - ResNet-12、Conv-4 骨干网络
  - 双层优化（Bilevel Optimization）
  - 层级学习率和权重衰减自适应

- **范围外:**
  - 多模态学习（文本、音频等）
  - 目标检测、语义分割等其他视觉任务
  - Vision Transformer（作为未来工作）
  - 分布式训练（单卡即可）

### 干系人
- **研究者:** [待填写]
- **指导老师:** [待填写]

---

## 2. 模块索引

| 模块名称 | 职责 | 状态 | 文档 |
|---------|------|------|------|
| models | 骨干网络和元控制器实现 | 📝规划中 | [链接](modules/models.md) |
| utils | 数据加载和评估指标 | 📝规划中 | [链接](modules/utils.md) |
| experiments | 消融实验和对比实验 | 📝规划中 | [链接](modules/experiments.md) |
| visualization | 可视化图表生成 | 📝规划中 | [链接](modules/visualization.md) |
| training | 训练脚本（基线和元学习） | 📝规划中 | [链接](modules/training.md) |
| paper | 论文撰写和排版 | 📝规划中 | [链接](modules/paper.md) |

---

## 3. 快速链接
- [技术约定](../project.md)
- [架构设计](arch.md)
- [API 手册](api.md)
- [数据模型](data.md)
- [变更历史](../history/index.md)
- [研究计划](../../research_plan.md)

---

## 4. 项目里程碑

| 阶段 | 周次 | 里程碑 | 状态 |
|------|------|--------|------|
| 阶段一 | Week 1-2 | 数学建模与元学习沙盒搭建 | 📝规划中 |
| 阶段二 | Week 3-4 | 基干网络搭建与静态基线确立 | 📝规划中 |
| 阶段三 | Week 5-6 | 核心算法开发 - 层级隐式元梯度计算 | 📝规划中 |
| 阶段四 | Week 7-8 | 消融实验与高维可视化 | 📝规划中 |
| 阶段五 | Week 9-10 | 论文撰写与学术黑话封装 | 📝规划中 |

---

## 5. 性能目标

### 静态基线（ResNet-12）
- 5-way 1-shot: 60-62%
- 5-way 5-shot: 75-78%

### 元学习目标（本方法）
- 5-way 1-shot: 62-66% (+2-4 百分点)
- 5-way 5-shot: 77-81% (+2-3 百分点)

### SOTA 对比
需超越以下方法:
- MAML (Finn et al., 2017)
- MetaOptNet (Lee et al., 2019)
- Meta-SGD (Li et al., 2017)
- LEO (Rusu et al., 2019)

---

## 6. 技术栈概览
- **深度学习框架:** PyTorch 2.0+
- **元学习库:** higher (Facebook Research)
- **数据加载:** Torchmeta
- **可视化:** matplotlib, seaborn
- **实验追踪:** TensorBoard
- **论文排版:** LaTeX (CVPR/NeurIPS 模板)

---

## 7. 关键文献
- [MAML] Model-Agnostic Meta-Learning (Finn et al., ICML 2017)
- [Meta-SGD] Meta-SGD: Learning to Learn Quickly (Li et al., 2017)
- [MetaOptNet] Meta-Learning with Differentiable Convex Optimization (Lee et al., CVPR 2019)
- [iMAML] Implicit MAML (Rajeswaran et al., NeurIPS 2019)
- [higher] Higher: A PyTorch Library for Higher-Order Optimization (Facebook Research)
