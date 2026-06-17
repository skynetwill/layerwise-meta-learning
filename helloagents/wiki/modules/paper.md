# paper 模块

## 目的
组织论文撰写、LaTeX 排版和补充材料准备。

## 模块概述
- **职责:** 论文撰写、学术语言润色、LaTeX 编译
- **状态:** 📝规划中
- **最后更新:** 2026-03-01

---

## 规范

### 需求: 组织论文 LaTeX 源码
**模块:** paper

创建符合顶会（CVPR/NeurIPS）标准的 LaTeX 项目结构。

#### 场景: 初始化论文项目
创建论文目录，包含：
- main.tex（主文件）
- 各章节 .tex 文件
- 图表文件夹
- 参考文献 .bib 文件
- 会议模板文件（cvpr.sty / neurips_2023.sty）

#### 场景: 编译论文 PDF
运行编译脚本：
- pdflatex main.tex（两次，生成交叉引用）
- bibtex main（生成参考文献）
- pdflatex main.tex（最终版本）
- 输出 main.pdf

---

### 需求: 学术语言润色
**模块:** paper

将技术描述转化为符合学术规范的表述。

#### 场景: 升级口语化描述
**输入（口语化）:**
"We make learning rate different for each layer."

**输出（学术化）:**
"We propose a fine-grained, layer-specific hyperparameter scheduling mechanism driven by meta-gradients, which explicitly disentangles the adaptation pacing of low-level and high-level representations."

---

### 需求: 准备补充材料
**模块:** paper

创建 supplementary material，包含额外实验、代码片段和详细推导。

#### 场景: 生成补充材料 PDF
包含内容：
- 完整数学推导（元梯度计算）
- 额外消融实验结果
- 超参数敏感性分析
- 算法伪代码（详细版）
- 代码结构说明

---

## 文件结构

### paper/ 目录组织

```
paper/
├── main.tex                  # 主文件
├── abstract.tex              # 摘要
├── introduction.tex          # 引言
├── related_work.tex          # 相关工作
├── methodology.tex           # 方法论
├── experiments.tex           # 实验
├── conclusion.tex            # 结论
├── references.bib            # 参考文献
├── figures/                  # 图表
│   ├── fig1_system_arch.pdf
│   ├── fig2_layer_lr_evolution.pdf
│   ├── fig3_layer_wd_evolution.pdf
│   ├── fig4_loss_curves.pdf
│   ├── fig5_tsne_features.pdf
│   └── fig6_hyperparameter_heatmap.pdf
├── tables/                   # 表格（LaTeX 代码）
│   ├── table1_main_results.tex
│   └── table2_ablation.tex
├── supplementary/            # 补充材料
│   ├── supplementary.tex
│   ├── derivations.tex
│   ├── extra_experiments.tex
│   └── code_structure.tex
├── cvpr.sty                  # CVPR 模板
├── neurips_2023.sty          # NeurIPS 模板
├── compile.sh                # 编译脚本
└── Makefile                  # Make 构建
```

---

## API接口

### compile_paper.sh

**脚本内容:**
```bash
#!/bin/bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
echo "Compiled main.pdf"
```

**使用:**
```bash
cd paper/
bash compile.sh
```

---

### generate_tables.py

**函数签名:**
```python
def generate_latex_table(
    results_df: pd.DataFrame,
    output_path: str,
    caption: str,
    label: str
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| results_df | pd.DataFrame | 实验结果表格 |
| output_path | str | 输出 .tex 文件路径 |
| caption | str | 表格标题 |
| label | str | LaTeX 引用标签 |

**输出:** 无（生成 .tex 文件）

**示例:**
```python
generate_latex_table(
    results_df=main_results,
    output_path='tables/table1_main_results.tex',
    caption='Main results on miniImageNet 5-way classification.',
    label='tab:main_results'
)
```

---

### academic_polish

**函数签名:**
```python
def academic_polish(
    text: str,
    style: str = 'formal'
) -> str
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| text | str | 原始文本（口语化） |
| style | str | 风格（formal/technical） |

**输出:**
```python
str  # 润色后的学术文本
```

---

## 数据模型

### PaperSection

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| title | str | 章节标题 |
| file_path | str | .tex 文件路径 |
| word_limit | int | 字数限制（可选） |
| status | str | pending/draft/review/final |

---

### Reference

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| key | str | BibTeX 引用键 |
| title | str | 论文标题 |
| authors | List[str] | 作者列表 |
| venue | str | 会议/期刊名称 |
| year | int | 发表年份 |
| url | str | 链接（可选） |

---

## 依赖
- LaTeX（pdflatex, bibtex）
- pandas（表格生成）
- python-docx（可选，Word 格式）

---

## 论文结构（详细）

### 1. Abstract（摘要，≤250词）

**结构:**
1. 背景（1-2句）
2. 问题（2-3句）
3. 方法（2-3句）
4. 结果（1句）
5. 意义（1句）

**LaTeX 模板:**
```latex
\begin{abstract}
Deep learning models for few-shot learning...
However, existing meta-learning methods...
In this work, we propose...
Experiments on miniImageNet demonstrate...
Our method provides...
\end{abstract}
```

---

### 2. Introduction（引言，~1.5页）

**段落结构:**
1. 大背景（CNN 在视觉任务的成功）
2. 一般痛点（超参数对 FSL 的影响）
3. 核心痛点（特征异构性 vs 全局超参）
4. 本文方法（动态层级超参自适应）
5. 贡献列表（Contributions）

**LaTeX 示例:**
```latex
\section{Introduction}
Deep convolutional neural networks (CNNs) have achieved remarkable success...

However, their performance heavily relies on...

From a computer vision perspective, CNNs exhibit \textit{hierarchical feature heterogeneity}...

To address this limitation, we propose...

Our main contributions are summarized as follows:
\begin{itemize}
    \item We propose the first layer-wise hyperparameter adaptation framework...
    \item We derive the bilevel optimization procedure...
    \item We achieve state-of-the-art performance...
\end{itemize}
```

---

### 3. Related Work（相关工作，~1页）

**章节划分:**
- 2.1 Optimization-based Few-Shot Learning
- 2.2 Hyperparameter Optimization (HPO)
- 2.3 Dynamic Scheduling

**引用格式:**
```latex
MAML~\cite{finn2017maml} learns a good initialization...
Meta-SGD~\cite{li2017meta-sgd} extends MAML by...
```

---

### 4. Methodology（方法论，~2.5页）⭐核心

**章节划分:**
- 3.1 Preliminaries
- 3.2 Layer-wise Meta-Controller
- 3.3 Meta-Gradient Derivation
- 3.4 Algorithm Summary

**数学公式示例:**
```latex
\subsection{Layer-wise Meta-Controller}
We define the meta-parameter matrix as:
\begin{equation}
    \Lambda = \{\alpha_l, \beta_l\}_{l=1}^L
\end{equation}
where $\alpha_l$ and $\beta_l$ denote the learning rate and weight decay for layer $l$, respectively.

The inner loop update becomes:
\begin{equation}
    w_{l}^{(t+1)} = w_{l}^{(t)} - \alpha_l^{(t)} \nabla_{w_l} \left( \mathcal{L}_{\mathcal{S}}(w^{(t)}) + \frac{\beta_l^{(t)}}{2} ||w_l^{(t)}||^2 \right)
\end{equation}
```

**系统架构图引用:**
```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.48\textwidth]{figures/fig1_system_arch.pdf}
    \caption{System architecture of our layer-wise meta-learning framework.}
    \label{fig:system_arch}
\end{figure}
```

---

### 5. Experiments（实验，~3页）⭐图表展示区

**章节划分:**
- 4.1 Experimental Setup
- 4.2 Main Results
- 4.3 Ablation Studies
- 4.4 Visualization & Interpretability

**表格示例:**
```latex
\begin{table}[t]
    \centering
    \caption{Main results on miniImageNet 5-way classification.}
    \label{tab:main_results}
    \begin{tabular}{lcc}
        \toprule
        Method & 1-shot & 5-shot \\
        \midrule
        MAML~\cite{finn2017maml} & 48.70 $\pm$ 1.84 & 63.11 $\pm$ 0.92 \\
        MetaOptNet~\cite{lee2019metaoptnet} & 62.64 $\pm$ 0.61 & 78.63 $\pm$ 0.46 \\
        \textbf{Ours} & \textbf{65.82 $\pm$ 0.58} & \textbf{81.24 $\pm$ 0.43} \\
        \bottomrule
    \end{tabular}
\end{table}
```

**图表引用:**
```latex
As shown in Fig.~\ref{fig:lr_evolution}, the meta-controller spontaneously assigns higher learning rates to shallow layers...
```

---

### 6. Conclusion（结论，~0.5页）

**段落结构:**
1. 总结（重申贡献）
2. 局限性（科学严谨性）
3. 未来工作（Vision Transformer, 注意力层）

**LaTeX 示例:**
```latex
\section{Conclusion}
In this work, we proposed a layer-wise hyperparameter adaptation framework...

While our method achieves strong performance, it has limitations...

Future work includes extending this framework to Vision Transformers...
```

---

## 补充材料（Supplementary）

### 内容清单
1. 完整数学推导（5-10页）
2. 额外实验结果
3. 超参数敏感性分析
4. 算法伪代码（详细版）
5. 代码结构说明
6. 失败案例分析（可选）

---

## 学术语言升级示例

### 口语化 → 学术化

| 口语化 | 学术化 |
|--------|--------|
| We make learning rate different for each layer | We propose a fine-grained, layer-specific hyperparameter scheduling mechanism |
| Deep layers learn faster | Deep layers exhibit accelerated convergence dynamics |
| This works better | This yields superior performance |
| We found that... | Our empirical analysis reveals that... |
| It's hard to tune | Manual tuning is computationally prohibitive |

---

## 提交清单

### 主论文（Main Paper）
- [ ] main.pdf（≤8页，CVPR/NeurIPS 限制）
- [ ] 符合模板格式
- [ ] 所有图表清晰（≥300 DPI）
- [ ] 参考文献完整

### 补充材料（Supplementary）
- [ ] supplementary.pdf（≤100MB）
- [ ] 包含额外实验
- [ ] 包含代码片段或伪代码

### 代码（可选）
- [ ] 开源代码仓库（GitHub）
- [ ] README 和使用说明
- [ ] 预训练模型权重

---

## 测试要求

### LaTeX 编译测试
- 测试 main.tex 无错误编译
- 测试图表引用正确
- 测试参考文献链接

### 格式检查
- 测试页数限制（≤8页）
- 测试图表分辨率（≥300 DPI）
- 测试匿名化（盲审要求）

---

## 变更历史
（待添加）
