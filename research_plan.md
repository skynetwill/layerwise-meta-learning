# 动态层级超参自适应元学习研究计划

**项目目标**: 完成一篇可冲击顶会(CVPR/NeurIPS)或国奖的学术论文，实现基于元梯度的少样本视觉动态层级超参自适应优化方法

**总工期**: 10周（代码开发 8周 + 论文撰写 2周）

---

## 📅 阶段一：数学建模与元学习沙盒搭建（第1-2周）

### 核心目标
定义数学框架，搭建数据流水线，为后续开发奠定理论和工程基础。

### 任务清单

#### 1.1 数学建模（理论骨架）
- [ ] **定义元参数矩阵**
  - 设定 L 层网络，每层独立的 $\alpha_l$ (学习率) 和 $\beta_l$ (权重衰减)
  - 元参数矩阵 $\Lambda = [\alpha, \beta] \in \mathbb{R}^{L \times 2}$

- [ ] **推导内层更新公式**（Inner Loop）
  ```math
  w^{(t+1)}_l = w^{(t)}_l - \alpha_l \nabla_{w_l} (\mathcal{L}_{train}(w^{(t)}) + \beta_l ||w_l^{(t)}||^2)
  ```

- [ ] **推导外层优化公式**（Outer Loop）
  - 在查询集 $\mathcal{D}_{val}$ 上评估
  - 求验证集 Loss 对 $\Lambda$ 的元梯度

- [ ] **编写 LaTeX 公式文档**
  - 创建 `docs/mathematical_formulation.tex`
  - 包含完整的双层优化推导过程

#### 1.2 数据流水线搭建
- [ ] **环境配置**
  - 安装 PyTorch, Torchmeta, higher, matplotlib
  - 验证 CUDA 可用性

- [ ] **数据集准备**
  - 下载 miniImageNet（100类，每类600张）
  - 验证数据完整性

- [ ] **实现 N-way K-shot 采样器**
  - 使用 Torchmeta 库实现标准 episodic sampling
  - 实现 5-way 1-shot 和 5-way 5-shot DataLoader
  - 编写单元测试防止数据泄露

- [ ] **数据增强策略**
  - 实现标准增强：RandomCrop, RandomHorizontalFlip, ColorJitter
  - 确保训练集和测试集增强策略一致

### 交付物
- ✅ `utils/dataloader.py` - 完整的数据加载模块
- ✅ `docs/mathematical_formulation.tex` - 数学公式推导文档
- ✅ 数据流水线测试通过（能成功加载并显示样本）

---

## 🏗️ 阶段二：基干网络搭建与静态基线确立（第3-4周）

### 核心目标
搭建模块化骨干网络，训练静态基线作为对比靶子，确保基准性能不低于同行水平（60-62%）。

### 任务清单

#### 2.1 骨干网络实现
- [ ] **ResNet-12 模块化设计**
  - 实现 4 个独立的 ResNetBlock
  - 每个 Block 支持接收层级超参数
  - 确保前向传播时可动态注入 $\alpha_l$ 和 $\beta_l$

- [ ] **网络架构配置**
  - 通道数配置：64 → 128 → 256 → 512
  - 添加全局平均池化和分类头
  - 实现权重初始化策略（Kaiming初始化）

- [ ] **Conv-4 备选实现**（可选）
  - 作为轻量级对比网络
  - 4层卷积 + BN + ReLU + MaxPool

#### 2.2 静态基线训练
- [ ] **训练脚本开发**
  - 实现 `train_baseline.py`
  - 全局统一超参：LR=0.1, WD=5e-4
  - 学习率调度：StepLR（每30 epoch衰减0.1）或 CosineAnnealing

- [ ] **训练执行**
  - 训练 5-way 1-shot 任务
  - 训练 5-way 5-shot 任务
  - 每10 epoch保存检查点

- [ ] **性能验证**
  - 目标：5-way 1-shot ≥ 60%
  - 目标：5-way 5-shot ≥ 75%
  - 如未达标，调试并重新训练

- [ ] **基线归档**
  - 保存最佳模型权重 `checkpoints/baseline_best.pth`
  - 保存完整训练日志 `logs/baseline_training.json`
  - 记录超参数配置 `configs/baseline.yaml`

### 交付物
- ✅ `models/backbone.py` - 模块化 ResNet-12/Conv-4
- ✅ `train_baseline.py` - 静态基线训练脚本
- ✅ `checkpoints/baseline_best.pth` - 基线模型权重
- ✅ `logs/baseline_training.json` - 训练日志
- ✅ 基线性能达标（作为论文对比基准）

---

## 🧠 阶段三：核心算法开发 - 层级隐式元梯度计算（第5-6周）

### 核心目标
⚠️ **CRITICAL PHASE** - 实现双层优化和元梯度计算，这是整个项目的生死局。

### 任务清单

#### 3.1 元控制器设计
- [ ] **MetaOptimizer 模块实现**
  - 创建 `models/meta_optimizer.py`
  - 维护可学习张量 `layer_lrs` 和 `layer_wds`（尺寸为 $L$）
  - 注册为 `nn.Parameter` 以接收梯度

- [ ] **初始化策略**
  - `layer_lrs` 初始化为 [0.1, 0.1, 0.1, 0.1]
  - `layer_wds` 初始化为 [5e-4, 5e-4, 5e-4, 5e-4]
  - 添加参数约束（如使用 sigmoid 限制范围）

#### 3.2 双层优化计算图展开
- [ ] **集成 higher 库**
  - 使用 `higher.innerloop_ctx` 创建元学习上下文
  - 确保网络权重变为无状态张量

- [ ] **内层循环实现**
  - 在上下文中执行 K 步梯度下降
  - 每步使用层级学习率 `layer_lrs[l]` 更新第 l 层
  - 添加层级权重衰减 `layer_wds[l]`

- [ ] **外层循环实现**
  - 在查询集上计算验证损失
  - 反向传播计算元梯度
  - 使用 Adam 优化器更新 `layer_lrs` 和 `layer_wds`

- [ ] **元梯度计算优化**
  - 实现一阶近似（First-order MAML）以节省显存
  - 如显存仍不足，实现截断反向传播（TBPTT）
  - 可选：实现隐式微分（Neumann级数近似）

#### 3.3 显存优化与错误处理
- [ ] **显存监控**
  - 添加 `torch.cuda.memory_summary()` 监控
  - 实现梯度累积（如显存不足）

- [ ] **常见错误修复**
  - 处理 "Trying to backward through the graph a second time"
  - 处理计算图分离错误
  - 添加梯度裁剪防止梯度爆炸

- [ ] **调试工具**
  - 实现逐层梯度检查
  - 添加详细日志记录元梯度数值

#### 3.4 训练脚本开发
- [ ] **实现 `train_meta.py`**
  - 集成 MetaOptimizer
  - 实现完整的双层优化循环
  - 添加 TensorBoard 可视化

- [ ] **超参数配置**
  - 外层学习率：0.001（Adam）
  - 内层步数：5-10步
  - Batch size：4个任务（根据显存调整）

### 交付物
- ✅ `models/meta_optimizer.py` - 元控制器模块
- ✅ `train_meta.py` - 元学习训练脚本
- ✅ 训练成功运行无计算图错误
- ✅ 初步性能超越静态基线

---

## 📊 阶段四：消融实验与高维可视化（第7-8周）

### 核心目标
通过多维度实验和可视化，证明方法的有效性和可解释性。

### 任务清单

#### 4.1 核心对比实验
- [ ] **实现对比方法**
  - MAML（使用官方实现或复现）
  - MetaOptNet
  - 网格搜索基线
  - 随机搜索基线

- [ ] **统一评测协议**
  - 所有方法使用相同的 ResNet-12 骨干
  - 相同的数据增强和训练轮数
  - 计算 95% 置信区间（至少 600 个测试任务）

- [ ] **性能指标**
  - 5-way 1-shot 准确率
  - 5-way 5-shot 准确率
  - 训练时间对比
  - 显存占用对比

#### 4.2 消融实验设计
- [ ] **维度1：层级 vs 全局**
  - 全局静态 LR + 静态 WD（基线）
  - 全局动态 LR + 静态 WD
  - 层级静态 LR + 静态 WD
  - 层级动态 LR + 静态 WD
  - 层级动态 LR + 动态 WD（完整方法）

- [ ] **维度2：双参数必要性**
  - 仅自适应学习率
  - 仅自适应权重衰减
  - 同时自适应（完整方法）

- [ ] **维度3：网络深度影响**
  - 在不同深度网络上验证（Conv-4, ResNet-12, ResNet-18）

#### 4.3 核心可视化（论文灵魂）
- [ ] **图2：层级学习率演化图** ⭐⭐⭐
  - 绘制 4 条曲线（ResNet-12 的 4 个 Block）
  - X轴：训练 Epoch；Y轴：学习率 $\alpha_l$
  - 使用高质量配色（建议：Seaborn colorblind palette）
  - 导出为 PDF 矢量图（可直接用于 LaTeX）
  - **预期发现**：深层学习率初期被抑制，后期逐渐升高

- [ ] **图3：权重衰减演化图**
  - 类似图2，展示 $\beta_l$ 的变化
  - 对比不同层的正则化强度差异

- [ ] **图4：验证集 Loss 曲面平滑度**
  - 对比静态基线 vs 动态层级方法
  - 展示动态方法的 Loss 下降更平稳

- [ ] **图5：t-SNE 特征可视化**（可选但极加分）
  - 提取测试集最后一层特征
  - 降维到 2D 并用散点图展示
  - 对比类间距和类内聚类质量
  - 使用不同颜色标记不同类别

- [ ] **图6：超参数热力图**
  - 绘制 $\Lambda$ 矩阵的热力图（Heatmap）
  - 展示不同层、不同训练阶段的超参数分布

#### 4.4 可解释性分析
- [ ] **梯度范数分析**
  - 记录每层的梯度 L2 范数
  - 分析层级超参与梯度范数的相关性

- [ ] **过拟合分析**
  - 绘制训练集 vs 验证集准确率曲线
  - 证明动态层级方法缓解过拟合

### 交付物
- ✅ `experiments/ablation_study.py` - 消融实验脚本
- ✅ `visualize.py` - 可视化脚本
- ✅ `figures/` - 所有高质量图表（PDF格式）
- ✅ `results/` - 完整实验结果（JSON/CSV）

---

## ✍️ 阶段五：论文撰写与学术黑话封装（第9-10周）

### 核心目标
将代码成果转化为符合顶会标准的学术论文，确保逻辑严密、图表精美、话术专业。

### 论文结构与任务清单

#### 5.1 Title & Abstract（标题与摘要）
- [ ] **标题设计**
  - 中文：《基于元梯度的少样本视觉动态层级超参自适应优化方法》
  - 英文：*Dynamic Layer-wise Hyperparameter Adaptation for Few-Shot Vision via Meta-Gradients*

- [ ] **摘要撰写**（≤250词）
  - 第1句：背景（FSL的重要性）
  - 第2-3句：问题（全局超参的局限性）
  - 第4-5句：方法（层级超参 + 元梯度）
  - 第6句：结果（SOTA性能）
  - 第7句：意义（可解释性）

#### 5.2 Chapter 1: Introduction（引言，~1.5页）
- [ ] **段落1：大背景**
  - CNN在视觉任务的成功依赖大数据
  - FSL的必要性和Meta-Learning范式

- [ ] **段落2：一般痛点**
  - 超参数对FSL的极端影响
  - 网格搜索的维度灾难
  - 现有梯度HPO的局限性

- [ ] **段落3：核心痛点（视觉降维打击）**
  - 特征异构性：浅层通用 vs 深层特异
  - 全局学习率导致浅层慢、深层过拟合
  - **插入引用**：相关视觉表征学习论文

- [ ] **段落4：本文方法**
  - 动态层级超参自适应框架
  - 元控制器 + 隐式元梯度
  - 双参数（LR + WD）实时分配

- [ ] **段落5：贡献列表**
  1. 首次提出 FSL 层级双参动态调度
  2. 推导双层优化隐式梯度更新法则
  3. SOTA性能 + 超参演化可视化揭示自发适应规律

#### 5.3 Chapter 2: Related Work（相关工作，~1页）
- [ ] **2.1 Optimization-based FSL**
  - 回顾 MAML, ANIL, MetaOptNet
  - 指出缺陷：只学初始化，忽略微调动态控制

- [ ] **2.2 AutoML & HPO**
  - 贝叶斯优化、强化学习
  - 缺陷：Black-box、算力不可接受
  - 引出 Gradient-based HPO

- [ ] **2.3 Dynamic Scheduling**
  - Cosine Annealing, Meta-SGD
  - 划清界限：缺乏层级结构考量

#### 5.4 Chapter 3: Methodology（方法论，~2.5页）⭐核心
- [ ] **3.1 Preliminaries（预备知识）**
  - N-way K-shot 任务定义
  - 支撑集 $\mathcal{S}$ 和查询集 $\mathcal{Q}$
  - 标准 MAML 双层优化目标函数：
    ```math
    \min_{\theta} \sum_{\mathcal{T}_i \sim p(\mathcal{T})} \mathcal{L}_{\mathcal{Q}} \left( \theta - \alpha \nabla_{\theta} \mathcal{L}_{\mathcal{S}}(\theta) \right)
    ```

- [ ] **3.2 Layer-wise Meta-Controller**
  - **插入图1：System Architecture**
    - 双层优化流程图
    - 网络分Block + 元控制器下发超参
  - 定义元参数矩阵 $\Lambda = \{\alpha_l, \beta_l\}_{l=1}^L$
  - 内层更新公式：
    ```math
    w_{l}^{(t+1)} = w_{l}^{(t)} - \alpha_l^{(t)} \nabla_{w_l} \left( \mathcal{L}_{\mathcal{S}}(w^{(t)}) + \frac{\beta_l^{(t)}}{2} ||w_l^{(t)}||^2 \right)
    ```

- [ ] **3.3 Meta-Gradient Derivation**
  - 外层求导链式法则
  - 二阶混合偏导数（Hessian-vector product）
  - 一阶近似或截断反向传播

- [ ] **3.4 Algorithm Pseudocode**
  - **Algorithm 1**：伪代码框图
  - 清晰的嵌套 For 循环（外层 Epoch + 内层 Inner-step）

#### 5.5 Chapter 4: Experiments（实验，~3页）⭐图表展示区
- [ ] **4.1 Experimental Setup**
  - 数据集：miniImageNet, CIFAR-FS
  - 网络：ResNet-12（通道数详细说明）
  - 优化器：Adam(外层), SGD(内层)
  - 超参数范围

- [ ] **4.2 Main Results**
  - **表1（Table 1）**：三线表
    - 对比方法：MAML, MetaOptNet, LEO 等
    - 指标：1-shot/5-shot准确率 + 95%置信区间
    - 本文方法加粗

- [ ] **4.3 Ablation Studies**
  - **表2（Table 2）**：消融实验
    - 静态全局基线
    - 动态全局 LR
    - 动态层级 LR
    - 动态层级 LR + WD（完整体）

- [ ] **4.4 Visualization & Interpretability**
  - **图2**：层级学习率演化折线图（核心爆点）
  - **图3**：t-SNE特征聚类图（可选）
  - 配套文字分析：解释超参演化规律

#### 5.6 Chapter 5: Conclusion（结论，~0.5页）
- [ ] **5.1 总结**
  - 重申视觉层级结构与双层优化的桥梁

- [ ] **5.2 Limitations & Future Work**
  - 局限：高阶导数时间开销
  - 未来：迁移到 Vision Transformer (ViT)
  - 探索自注意力层的超参自适应

#### 5.7 论文润色与排版
- [ ] **学术话术升级**
  - ❌ "We make learning rate different for each layer"
  - ✅ "We propose a fine-grained, layer-specific hyperparameter scheduling mechanism driven by meta-gradients, which explicitly disentangles the adaptation pacing of low-level and high-level representations."

- [ ] **LaTeX 排版**
  - 使用标准会议模板（CVPR/NeurIPS）
  - 图表编号和引用检查
  - 数学公式对齐和美化
  - 参考文献格式统一（BibTeX）

- [ ] **最终审校**
  - 语法检查（Grammarly）
  - 术语一致性检查
  - 图表清晰度验证
  - 补充材料准备（Supplementary）

### 交付物
- ✅ `paper/main.tex` - 完整论文 LaTeX 源码
- ✅ `paper/figures/` - 所有图表
- ✅ `paper/references.bib` - 参考文献
- ✅ `paper/main.pdf` - 编译后的 PDF
- ✅ `paper/supplementary.pdf` - 补充材料（可选）

---

## 📦 项目交付清单

### 代码仓库结构
```
meta-fsl-layer-wise/
├── data/                       # 数据集
├── models/
│   ├── backbone.py            # ResNet-12/Conv-4
│   └── meta_optimizer.py      # 元控制器
├── utils/
│   ├── dataloader.py          # N-way K-shot采样
│   └── metrics.py             # 评估指标
├── experiments/
│   └── ablation_study.py      # 消融实验
├── train_baseline.py          # 静态基线训练
├── train_meta.py              # 元学习训练
├── eval.py                    # 评估脚本
├── visualize.py               # 可视化脚本
├── configs/                   # 配置文件
├── checkpoints/               # 模型权重
├── logs/                      # 训练日志
├── figures/                   # 论文图表
├── results/                   # 实验结果
├── paper/                     # 论文LaTeX源码
├── docs/                      # 数学推导文档
├── requirements.txt           # Python依赖
├── README.md                  # 项目说明
└── CLAUDE.md                  # Claude Code指南
```

### 最终交付物
- ✅ 完整的代码仓库（带详细注释）
- ✅ 训练好的模型权重
- ✅ 完整的实验结果和日志
- ✅ 高质量的可视化图表
- ✅ 符合顶会标准的论文 PDF
- ✅ 补充材料（代码、实验细节）
- ✅ README 和使用文档

---

## 🎯 关键里程碑与检查点

| 周次 | 里程碑 | 验收标准 |
|------|--------|----------|
| Week 2 | 数据流水线完成 | 能成功加载5-way 1-shot任务，无数据泄露 |
| Week 4 | 静态基线达标 | 5-way 1-shot ≥ 60%，5-way 5-shot ≥ 75% |
| Week 6 | 元学习训练成功 | 无计算图错误，性能超越基线 |
| Week 8 | 实验和可视化完成 | 所有图表生成，消融实验完成 |
| Week 10 | 论文初稿完成 | 完整的LaTeX源码，可编译PDF |

---

## ⚠️ 风险点与应对策略

### 技术风险
1. **显存溢出**
   - 应对：实现梯度累积、截断反向传播、减小batch size
   - 备选：使用隐式微分（Neumann级数）

2. **计算图错误**
   - 应对：逐步调试，从简单案例开始
   - 工具：添加详细日志，使用 `torch.autograd.set_detect_anomaly(True)`

3. **性能不达标**
   - 应对：调整超参数搜索范围，增加训练轮数
   - 备选：尝试不同的元学习算法（如iMAML）

### 时间风险
- **缓冲策略**：每个阶段预留20%缓冲时间
- **优先级**：确保阶段1-3完成，阶段4-5可根据时间调整

---

## 🚀 快速启动指南

### Step 1: 环境配置
```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install torch torchvision torchmeta higher matplotlib seaborn tensorboard

# 验证CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Step 2: 数据准备
```bash
# 下载 miniImageNet（使用Torchmeta自动下载）
python -c "from torchmeta.datasets import MiniImagenet; MiniImagenet('data', download=True)"
```

### Step 3: 训练静态基线
```bash
python train_baseline.py --dataset miniimagenet --n-way 5 --k-shot 1 --epochs 100
```

### Step 4: 训练元学习模型
```bash
python train_meta.py --dataset miniimagenet --n-way 5 --k-shot 1 --inner-steps 5 --outer-lr 0.001 --epochs 100
```

### Step 5: 生成可视化
```bash
python visualize.py --log-file logs/meta_training.json --output-dir figures/
```

---

## 📚 参考资源

### 必读论文
- MAML (Finn et al., 2017)
- Meta-SGD (Li et al., 2017)
- MetaOptNet (Lee et al., 2019)
- iMAML (Rajeswaran et al., 2019)

### 开源代码参考
- [learn2learn](https://github.com/learnables/learn2learn) - Meta-learning库
- [Torchmeta](https://github.com/tristandeleu/pytorch-meta) - Few-shot数据加载
- [higher](https://github.com/facebookresearch/higher) - 高阶梯度

### LaTeX模板
- [CVPR Author Kit](https://cvpr2023.thecvf.com/Conferences/2023/AuthorGuidelines)
- [NeurIPS Style Files](https://neurips.cc/Conferences/2023/PaperInformation/StyleFiles)

---

**计划制定时间**: 2026-03-01
**计划版本**: v1.0
**下一步行动**: 开始阶段一 - 数学建模与数据流水线搭建
