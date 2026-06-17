# 技术设计: 阶段一 - 数学建模与数据流水线

## 技术方案

### 核心技术
- **Python 3.8+**: 开发语言
- **PyTorch 2.0+**: 深度学习框架
- **Torchmeta 1.8.0+**: Few-Shot Learning 数据加载器
- **higher 0.2.1+**: 高阶梯度计算（预研）
- **LaTeX**: 数学公式排版

### 实现要点

#### 1. 数据加载器实现
使用 Torchmeta 的 `MiniImagenet` 类和 `BatchMetaDataLoader`：
```python
from torchmeta.datasets import MiniImagenet
from torchmeta.utils.data import BatchMetaDataLoader

dataset = MiniImagenet(
    root='data',
    num_classes_per_task=n_way,
    download=True
)
dataloader = BatchMetaDataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=4
)
```

**关键设计：**
- 支持参数化配置（n_way, k_shot, batch_size）
- 封装为 `get_dataloader()` 函数，提供统一接口
- 自动应用数据增强（根据 split 参数）
- 添加数据验证逻辑（检查类别互斥、标签连续性）

#### 2. 数学推导文档结构
LaTeX 文档章节：
1. **符号定义**: 定义所有数学符号
2. **双层优化框架**: 完整的 bilevel optimization 表述
3. **内层优化推导**: 层级超参数注入机制
4. **外层优化推导**: 元梯度计算
5. **优化方法**: 一阶近似、隐式微分

#### 3. 环境验证策略
分层验证：
- **基础环境**: Python 版本、pip 可用性
- **核心依赖**: PyTorch、torchvision、CUDA
- **元学习库**: Torchmeta、higher
- **辅助工具**: matplotlib、seaborn、tensorboard

## 变更增量

> **说明:** 本章节采用 OpenSpec 风格的增量标记，清晰追踪规格变更。

### ADDED Requirements
**新增的需求/规格:**
- 实现 N-way K-shot 数据加载器，支持 miniImageNet 数据集
- [所属模块: utils]
- 编写完整的双层优化数学推导文档
- [所属模块: docs]
- 验证所有依赖的安装和版本兼容性
- [所属模块: 根目录脚本]

### ADDED Data
**新增的数据模型/字段:**
- miniImageNet 数据集：100 类，每类 600 张 84×84 RGB 图像
- 数据划分：训练 64 类，验证 16 类，测试 20 类

## 数学公式设计

### 元参数矩阵定义
$$\Lambda = \{\alpha_l, \beta_l\}_{l=1}^L$$

其中：
- $\alpha_l \in \mathbb{R}^+$: 第 $l$ 层的学习率
- $\beta_l \in \mathbb{R}^+$: 第 $l$ 层的权重衰减系数
- $L$: 网络总层数（ResNet-12 中 $L=4$）

### 内层优化（Support Set）
给定支撑集 $\mathcal{S} = \{(x_i, y_i)\}_{i=1}^{N \times K}$，网络参数 $w = \{w_l\}_{l=1}^L$，第 $l$ 层的梯度更新为：

$$w_{l}^{(t+1)} = w_{l}^{(t)} - \alpha_l \nabla_{w_l} \left( \mathcal{L}_{\mathcal{S}}(w^{(t)}) + \frac{\beta_l}{2} ||w_l^{(t)}||^2 \right)$$

其中：
- $\mathcal{L}_{\mathcal{S}}(w)$: 支撑集上的交叉熵损失
- $\frac{\beta_l}{2} ||w_l^{(t)}||^2$: 层级 L2 正则化项

### 外层优化（Query Set）
给定查询集 $\mathcal{Q} = \{(x_j, y_j)\}_{j=1}^{N \times Q}$，经过 $T$ 步内层更新后的参数为 $w'$，外层目标函数为：

$$\mathcal{L}_{meta}(\Lambda) = \mathbb{E}_{\mathcal{T} \sim p(\mathcal{T})} \left[ \mathcal{L}_{\mathcal{Q}}(w'(\Lambda)) \right]$$

元梯度计算：
$$\frac{\partial \mathcal{L}_{meta}}{\partial \Lambda} = \frac{\partial \mathcal{L}_{\mathcal{Q}}}{\partial w'} \frac{\partial w'}{\partial \Lambda}$$

### 一阶近似（First-order MAML）
忽略二阶导数项（Hessian），近似为：
$$\frac{\partial w'}{\partial \Lambda} \approx I$$

这样可以显著减少计算和显存开销。

## 文件结构

```
项目根目录/
├── docs/
│   └── mathematical_formulation.tex    # 数学推导文档
├── utils/
│   ├── __init__.py                     # 模块初始化
│   └── dataloader.py                   # 数据加载器
├── tests/
│   ├── __init__.py
│   └── test_dataloader.py              # 数据加载器测试
├── requirements.txt                    # Python 依赖
├── setup_env.sh                        # 环境配置脚本
└── README.md                           # 更新使用说明
```

## 数据增强配置

### 训练阶段
```python
train_transform = transforms.Compose([
    transforms.RandomCrop(84, padding=8),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.0
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet 均值
        std=[0.229, 0.224, 0.225]     # ImageNet 标准差
    )
])
```

### 测试阶段
```python
test_transform = transforms.Compose([
    transforms.Resize(92),
    transforms.CenterCrop(84),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

## 安全与性能

### 安全措施
- **数据验证**: 检查类别互斥性，防止数据泄露
- **错误处理**: 数据下载失败时提供清晰错误信息
- **版本锁定**: 在 requirements.txt 中指定依赖版本范围

### 性能优化
- **多进程加载**: 使用 `num_workers=4` 加速数据加载
- **缓存机制**: Torchmeta 自动缓存已下载数据集
- **显存优化**: 默认 batch_size=4，适配低显存 GPU

## 测试与部署

### 测试策略
**单元测试（pytest）:**
1. 测试数据加载器返回正确的 batch 形状
2. 测试支撑集和查询集标签正确性
3. 测试数据增强应用正确
4. 测试类别互斥性（训练/验证/测试集）
5. 测试随机种子可复现性

**测试覆盖率目标:** ≥ 80%

### 部署流程
1. 克隆代码仓库
2. 运行 `bash setup_env.sh` 自动配置环境
3. 验证环境：`python -c "import torch; print(torch.cuda.is_available())"`
4. 下载数据集：自动触发（首次运行时）
5. 运行测试：`pytest tests/test_dataloader.py -v`

### 环境要求
- **最低配置:**
  - Python 3.8+
  - PyTorch 2.0+ (CPU 或 CUDA 11.7+)
  - 8GB RAM
  - 10GB 磁盘空间（数据集）

- **推荐配置:**
  - Python 3.10
  - PyTorch 2.1+ with CUDA 12.1
  - 16GB RAM
  - NVIDIA GPU (8GB+ VRAM)
