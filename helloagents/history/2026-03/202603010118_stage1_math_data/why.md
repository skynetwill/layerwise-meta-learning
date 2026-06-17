# 变更提案: 阶段一 - 数学建模与数据流水线

## 需求背景

当前项目处于初始化阶段，需要完成阶段一的开发工作：数学建模与元学习沙盒搭建。这是整个研究项目的基础，需要：

1. **数学理论骨架**：定义双层优化的数学公式，为后续算法实现提供理论基础
2. **数据流水线**：搭建 Few-Shot Learning 的标准数据加载器，确保数据无泄露
3. **环境验证**：验证 PyTorch、CUDA、Torchmeta、higher 等依赖的可用性

**现状痛点：**
- 没有可运行的数据加载代码，无法开始训练
- 数学公式分散在研究计划中，缺乏系统的 LaTeX 推导文档
- 依赖环境未验证，可能存在版本兼容性问题

**驱动因素：**
- 必须完成阶段一才能进入阶段二（基线训练）
- 数据流水线是所有实验的前提
- 数学推导文档是论文撰写的基础

## 变更内容

1. **创建数学推导文档** (`docs/mathematical_formulation.tex`)
   - 双层优化目标函数
   - 内层更新公式（层级学习率和权重衰减）
   - 外层元梯度推导
   - 一阶近似和隐式微分方法

2. **实现数据加载器** (`utils/dataloader.py`)
   - N-way K-shot 任务采样器
   - 基于 Torchmeta 的 miniImageNet 封装
   - 数据增强策略（训练/测试）
   - 数据完整性验证

3. **环境配置和依赖管理**
   - `requirements.txt`：列出所有依赖及版本
   - `setup_env.sh`：自动化环境配置脚本
   - 环境验证脚本

4. **单元测试**
   - 数据加载器测试
   - 数据增强测试
   - 任务一致性检查

## 影响范围

- **模块:** utils（新增）, docs（新增）, tests（新增）
- **文件:**
  - `docs/mathematical_formulation.tex`
  - `utils/__init__.py`
  - `utils/dataloader.py`
  - `requirements.txt`
  - `setup_env.sh`
  - `tests/test_dataloader.py`
- **API:** N/A（基础设施，无 API 变更）
- **数据:** 下载 miniImageNet 数据集

## 核心场景

### 需求: 实现 N-way K-shot 数据加载
**模块:** utils

数据加载器必须支持标准的 Few-Shot Learning episodic sampling，确保训练集和测试集类别互斥。

#### 场景: 加载 5-way 1-shot 训练任务
给定配置（dataset="miniimagenet", n_way=5, k_shot=1, split="train"）：
- 返回 DataLoader，每个 batch 包含 4 个任务
- 每个任务包含支撑集（5 张图）和查询集（75 张图）
- 支撑集标签为 [0, 1, 2, 3, 4]
- 查询集标签为 [0]*15 + [1]*15 + ... + [4]*15
- 图像形状为 (batch, 3, 84, 84)

#### 场景: 数据增强自动应用
给定 split="train"：
- 自动应用 RandomCrop(84, padding=8)
- 自动应用 RandomHorizontalFlip()
- 自动应用 ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
- 归一化使用 ImageNet 均值和标准差

给定 split="test"：
- 自动应用 CenterCrop(84)
- 仅归一化，不进行随机增强

### 需求: 编写数学推导文档
**模块:** docs

为论文撰写和算法实现提供严谨的数学基础。

#### 场景: 完整推导双层优化公式
文档包含：
- 元参数矩阵 $\Lambda = [\alpha, \beta] \in \mathbb{R}^{L \times 2}$ 的定义
- 内层更新公式的完整推导
- 外层元梯度的链式法则
- 一阶近似的简化过程
- 使用标准 LaTeX 格式，可直接复制到论文

### 需求: 验证环境依赖
**模块:** 根目录脚本

确保所有依赖正确安装，避免后续开发中的环境问题。

#### 场景: 运行环境验证脚本
执行 `bash setup_env.sh` 后：
- 检查 Python 版本 ≥ 3.8
- 检查 PyTorch 版本 ≥ 2.0
- 检查 CUDA 可用性
- 验证 Torchmeta 和 higher 安装成功
- 输出环境信息摘要

## 风险评估

- **风险:** Torchmeta 数据下载可能失败（网络问题）
- **缓解:** 提供手动下载指引，使用备用镜像源

- **风险:** CUDA 版本不兼容导致 PyTorch 无法使用 GPU
- **缓解:** 提供 CPU fallback，在 README 中说明 CUDA 版本要求

- **风险:** 数据泄露（训练集和测试集类别重叠）
- **缓解:** 使用 Torchmeta 的标准划分，编写单元测试验证

- **风险:** 显存不足导致无法运行
- **缓解:** 使用较小的 batch_size（默认 4），在文档中说明最低显存要求
