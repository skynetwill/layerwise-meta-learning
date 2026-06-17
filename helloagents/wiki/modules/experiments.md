# experiments 模块

## 目的
实现消融实验和对比实验，验证方法有效性和优越性。

## 模块概述
- **职责:** 消融研究、SOTA 对比、性能分析
- **状态:** 📝规划中
- **最后更新:** 2026-03-01

---

## 规范

### 需求: 实现消融实验框架
**模块:** experiments

系统化地评估每个组件的贡献，包括层级 vs 全局、LR vs LR+WD 等维度。

#### 场景: 对比层级超参 vs 全局超参
给定相同的骨干网络和训练设置：
- 运行全局静态超参基线（LR=0.1, WD=5e-4）
- 运行全局动态超参（元学习调整单一 LR 和 WD）
- 运行层级动态超参（本方法）
- 记录每种配置的准确率和训练时间
- 生成对比表格和统计显著性检验

#### 场景: 评估双参数的必要性
给定层级超参框架：
- 仅自适应学习率（WD 固定）
- 仅自适应权重衰减（LR 固定）
- 同时自适应（完整方法）
- 对比三种配置的性能差异

---

### 需求: 实现 SOTA 对比实验
**模块:** experiments

与已发表的元学习方法公平对比，证明优越性。

#### 场景: 对比主流元学习方法
给定 miniImageNet 5-way 1-shot 任务：
- 运行 MAML (Finn et al., 2017)
- 运行 Meta-SGD (Li et al., 2017)
- 运行 MetaOptNet (Lee et al., 2019)
- 运行本方法
- 使用相同的 ResNet-12 骨干
- 记录准确率和 95% 置信区间
- 生成三线表对比

---

## API接口

### run_ablation_study

**函数签名:**
```python
def run_ablation_study(
    configs: List[Dict],
    dataset: str = 'miniimagenet',
    n_way: int = 5,
    k_shot: int = 1,
    num_epochs: int = 100,
    num_tasks: int = 600
) -> pd.DataFrame
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| configs | List[Dict] | 实验配置列表 |
| dataset | str | 数据集名称 |
| n_way | int | N-way 分类 |
| k_shot | int | K-shot 样本数 |
| num_epochs | int | 训练轮数 |
| num_tasks | int | 评估任务数 |

**输出:**
```python
DataFrame  # 包含所有配置的结果
```

---

### compare_with_sota

**函数签名:**
```python
def compare_with_sota(
    methods: List[str],
    dataset: str = 'miniimagenet',
    n_way: int = 5,
    k_shot: int = 1
) -> Dict[str, Dict]
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| methods | List[str] | 方法列表（maml/meta-sgd/metaoptnet/ours） |
| dataset | str | 数据集名称 |
| n_way | int | N-way 分类 |
| k_shot | int | K-shot 样本数 |

**输出:**
```python
{
    'maml': {'accuracy': 0.623, 'ci': (0.615, 0.631)},
    'ours': {'accuracy': 0.658, 'ci': (0.650, 0.666)}
}
```

---

### statistical_significance_test

**函数签名:**
```python
def statistical_significance_test(
    method_a_results: List[float],
    method_b_results: List[float],
    test: str = 't-test'
) -> Dict[str, float]
```

**输入:**
| 参数 | 类型 | 说明 |
|------|------|------|
| method_a_results | List[float] | 方法 A 的结果列表 |
| method_b_results | List[float] | 方法 B 的结果列表 |
| test | str | 统计检验方法（t-test/wilcoxon） |

**输出:**
```python
{
    'statistic': float,  # 检验统计量
    'p_value': float,    # p 值
    'significant': bool  # 是否显著（p < 0.05）
}
```

---

## 数据模型

### AblationConfig

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| name | str | 配置名称 |
| layer_wise | bool | 是否层级超参 |
| adapt_lr | bool | 是否自适应 LR |
| adapt_wd | bool | 是否自适应 WD |
| backbone | str | 骨干网络类型 |

**示例:**
```python
{
    'name': 'global_static',
    'layer_wise': False,
    'adapt_lr': False,
    'adapt_wd': False,
    'backbone': 'resnet12'
}
```

---

### ExperimentResult

**字段:**
| 字段 | 类型 | 说明 |
|------|------|------|
| config_name | str | 配置名称 |
| accuracy | float | 准确率 |
| ci_lower | float | 置信区间下界 |
| ci_upper | float | 置信区间上界 |
| train_time | float | 训练时间（秒） |
| gpu_memory | float | GPU 显存峰值（MB） |

---

## 依赖
- pandas (结果汇总)
- scipy.stats (统计检验)
- models, utils (核心模块)

---

## 实验设计

### 消融维度

#### 维度 1: 层级 vs 全局
| 配置 | 说明 |
|------|------|
| 全局静态 | LR=0.1, WD=5e-4（固定） |
| 全局动态 | 元学习单一 LR 和 WD |
| 层级静态 | 每层固定不同的 LR 和 WD |
| 层级动态 | 本方法（元学习层级超参） |

#### 维度 2: 单参 vs 双参
| 配置 | 说明 |
|------|------|
| 仅 LR 自适应 | WD 固定为 5e-4 |
| 仅 WD 自适应 | LR 固定为 0.1 |
| LR+WD 自适应 | 本方法（完整） |

#### 维度 3: 网络深度
| 配置 | 说明 |
|------|------|
| Conv-4 | 4 层卷积网络 |
| ResNet-12 | 标准配置 |
| ResNet-18 | 更深网络（可选） |

---

### SOTA 对比方法

| 方法 | 出处 | 实现来源 |
|------|------|----------|
| MAML | Finn et al., ICML 2017 | learn2learn |
| Meta-SGD | Li et al., 2017 | 手动复现 |
| MetaOptNet | Lee et al., CVPR 2019 | 官方仓库 |
| LEO | Rusu et al., 2019 | 官方仓库 |

---

## 评估协议

### 公平对比原则
1. **相同骨干:** 所有方法使用 ResNet-12
2. **相同数据:** miniImageNet 标准划分
3. **相同评估:** 600 个测试任务，95% 置信区间
4. **相同硬件:** 单张 GPU，记录训练时间

### 性能指标
- **准确率:** 主要指标
- **置信区间:** 95% CI
- **训练时间:** 总 wall-clock time
- **显存占用:** 峰值 GPU memory

---

## 测试要求

### 单元测试
- 测试 run_ablation_study 正确运行所有配置
- 测试 statistical_significance_test 计算正确性

### 集成测试
- 测试完整消融实验流程
- 测试结果可复现性（固定种子）

---

## 变更历史
（待添加）
