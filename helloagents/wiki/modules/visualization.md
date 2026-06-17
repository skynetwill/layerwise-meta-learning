# visualization 模块

## 目的
生成高质量的学术图表，用于论文撰写和实验分析。

## 模块概述
- **职责:** 可视化训练曲线、超参演化、特征分布
- **状态:** 📝规划中
- **最后更新:** 2026-03-01

---

## 规范

### 需求: 生成层级学习率演化图（核心爆点）
**模块:** visualization

绘制各层学习率随训练进程的变化，揭示元学习的自适应规律。

#### 场景: 绘制 4 层学习率演化曲线
给定训练日志（JSON 格式），包含每个 epoch 的 layer_lrs：
- 绘制 4 条曲线（对应 ResNet-12 的 4 个 Block）
- X 轴：Epoch (0-100)
- Y 轴：Learning Rate (0-0.15)
- 使用高质量配色（Seaborn colorblind palette）
- 添加图例、标签、网格
- 导出为 PDF 矢量图（600 DPI）

**预期发现:** 深层学习率初期被抑制，后期逐渐升高

---

### 需求: 生成 t-SNE 特征可视化
**模块:** visualization

降维并可视化提取的特征，展示聚类质量。

#### 场景: 对比静态基线 vs 动态层级方法
给定测试集特征（来自最后一层）：
- 提取特征：(N, 512) 张量
- t-SNE 降维到 2D
- 绘制散点图，不同类别用不同颜色
- 计算类间距和类内聚类质量
- 生成对比子图（1行2列）

---

### 需求: 生成验证集 Loss 曲面平滑度图
**模块:** visualization

展示动态方法的 Loss 下降更平稳。

#### 场景: 对比训练曲线
给定两个方法的训练日志：
- 绘制 Query Loss 曲线（平滑处理）
- 对比抖动程度（标准差）
- 使用不同线型区分方法
- 添加阴影区域表示标准差

---

## API接口

### plot_layer_lr_evolution

**函数签名:**
```python
def plot_layer_lr_evolution(
    log_file: str,
    output_path: str,
    title: str = "Layer-wise Learning Rate Evolution",
    figsize: Tuple[int, int] = (10, 6),
    dpi: int = 600
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| log_file | str | 训练日志 JSON 文件路径 |
| output_path | str | 输出 PDF 路径 |
| title | str | 图表标题 |
| figsize | Tuple | 图表尺寸（英寸） |
| dpi | int | 分辨率 |

**输出:** 无（保存文件）

---

### plot_tsne_features

**函数签名:**
```python
def plot_tsne_features(
    features: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    method_name: str = "Method",
    perplexity: int = 30
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| features | np.ndarray | 特征矩阵 (N, D) |
| labels | np.ndarray | 标签 (N,) |
| output_path | str | 输出路径 |
| method_name | str | 方法名称 |
| perplexity | int | t-SNE 困惑度 |

---

### plot_loss_curves

**函数签名:**
```python
def plot_loss_curves(
    logs: Dict[str, str],
    output_path: str,
    metric: str = 'query_loss',
    smooth_window: int = 10
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| logs | Dict[str, str] | 方法名 -> 日志文件路径 |
| output_path | str | 输出路径 |
| metric | str | 绘制的指标名称 |
| smooth_window | int | 平滑窗口大小 |

---

### plot_hyperparameter_heatmap

**函数签名:**
```python
def plot_hyperparameter_heatmap(
    layer_lrs: np.ndarray,
    layer_wds: np.ndarray,
    output_path: str
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| layer_lrs | np.ndarray | 层级学习率矩阵 (epochs, layers) |
| layer_wds | np.ndarray | 层级权重衰减矩阵 (epochs, layers) |
| output_path | str | 输出路径 |

**说明:** 生成热力图，展示超参数的时空分布。

---

### create_paper_figure

**函数签名:**
```python
def create_paper_figure(
    figure_type: str,
    data: Dict[str, Any],
    output_path: str,
    config: Optional[Dict] = None
) -> None
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| figure_type | str | 图表类型（lr_evolution/tsne/loss_curves/heatmap） |
| data | Dict | 数据字典 |
| output_path | str | 输出路径 |
| config | Dict | 自定义配置 |

**说明:** 统一的图表生成接口，自动应用论文风格。

---

## 数据模型

### PlotConfig

**字段:**
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| figsize | Tuple | (10, 6) | 图表尺寸 |
| dpi | int | 600 | 分辨率 |
| font_family | str | "serif" | 字体家族 |
| font_size | int | 12 | 字体大小 |
| line_width | float | 2.0 | 线宽 |
| color_palette | str | "colorblind" | 配色方案 |
| grid | bool | True | 是否显示网格 |
| legend_loc | str | "best" | 图例位置 |

---

## 依赖
- matplotlib
- seaborn
- numpy
- pandas
- sklearn.manifold (t-SNE)
- scipy.ndimage (平滑)

---

## 实现细节

### 论文风格配置

```python
# 使用 LaTeX 风格字体
matplotlib.rcParams['text.usetex'] = True
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 12

# 高质量输出
matplotlib.rcParams['figure.dpi'] = 600
matplotlib.rcParams['savefig.dpi'] = 600
matplotlib.rcParams['savefig.format'] = 'pdf'
```

### 配色方案

**Seaborn colorblind palette:**
```python
colors = sns.color_palette("colorblind", n_colors=4)
# 适合色盲友好的论文图表
```

**各层颜色映射:**
- Layer 1 (浅层): 蓝色
- Layer 2: 橙色
- Layer 3: 绿色
- Layer 4 (深层): 红色

### 曲线平滑

使用移动平均或 Savitzky-Golay 滤波器：
```python
from scipy.ndimage import uniform_filter1d

smoothed = uniform_filter1d(data, size=smooth_window)
```

---

## 核心图表清单

### 论文必需图表（共 6 个）

| 图号 | 图表名称 | 优先级 | 说明 |
|------|---------|--------|------|
| Fig 1 | System Architecture | 高 | 双层优化流程图（Mermaid 转图片） |
| Fig 2 | Layer-wise LR Evolution | ⭐⭐⭐ | 核心爆点，展示自适应规律 |
| Fig 3 | Layer-wise WD Evolution | 高 | 权重衰减演化 |
| Fig 4 | Loss Curves Comparison | 高 | 对比平滑度 |
| Fig 5 | t-SNE Features | 中 | 特征聚类质量（可选但加分） |
| Fig 6 | Hyperparameter Heatmap | 中 | 超参时空分布 |

---

## 输出规范

### 文件命名
```
figures/
├── fig2_layer_lr_evolution.pdf
├── fig3_layer_wd_evolution.pdf
├── fig4_loss_curves.pdf
├── fig5_tsne_features.pdf
└── fig6_hyperparameter_heatmap.pdf
```

### LaTeX 引用
```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=0.48\textwidth]{figures/fig2_layer_lr_evolution.pdf}
    \caption{Layer-wise learning rate evolution during meta-training.}
    \label{fig:lr_evolution}
\end{figure}
```

---

## 测试要求

### 单元测试
- 测试 plot_layer_lr_evolution 生成正确的 PDF
- 测试 plot_tsne_features 降维和绘图
- 测试 plot_loss_curves 平滑算法

### 集成测试
- 测试完整图表生成流程
- 测试输出文件可被 LaTeX 编译

---

## 变更历史
（待添加）
