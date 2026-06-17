# 项目技术约定

---

## 技术栈
- **核心:** Python 3.8+ / PyTorch 2.0+
- **元学习:** higher (Facebook Research)
- **数据加载:** Torchmeta
- **可视化:** matplotlib, seaborn
- **实验追踪:** TensorBoard
- **科学计算:** NumPy, SciPy

---

## 开发约定
- **代码规范:** PEP 8（使用 black 格式化）
- **命名约定:**
  - 文件名：snake_case (如 `meta_optimizer.py`)
  - 类名：PascalCase (如 `MetaOptimizer`)
  - 函数/变量：snake_case (如 `layer_lrs`, `compute_meta_gradient`)
  - 常量：UPPER_SNAKE_CASE (如 `MAX_EPOCHS`)
- **类型注解:** 强制使用类型提示（Python 3.8+ typing）
- **文档字符串:** Google 风格 docstring

---

## 数学符号约定
- $\Lambda$: 元参数矩阵（layer-wise hyperparameters）
- $\alpha_l$: 第 l 层的学习率
- $\beta_l$: 第 l 层的权重衰减系数
- $w_l$: 第 l 层的权重参数
- $L$: 网络总层数
- $\mathcal{S}$: 支撑集（Support Set）
- $\mathcal{Q}$: 查询集（Query Set）
- $\mathcal{L}$: 损失函数
- $\theta$: 网络参数（通用符号）

---

## 错误与日志
- **策略:** 统一使用 Python logging 模块
- **日志级别:**
  - DEBUG: 详细调试信息（梯度范数、中间变量）
  - INFO: 训练进度、性能指标
  - WARNING: 非致命问题（显存接近上限、梯度异常）
  - ERROR: 错误信息（计算图断裂、CUDA OOM）
  - CRITICAL: 致命错误（数据损坏、配置错误）
- **日志格式:** `[时间戳] [级别] [模块名] - 消息`
- **异常处理:**
  - 计算图错误需详细记录调用栈
  - CUDA OOM 时自动保存检查点并降级 batch size

---

## 测试与流程
- **测试框架:** pytest
- **测试覆盖率:** ≥80% (使用 pytest-cov)
- **测试类型:**
  - 单元测试: 每个模块的核心函数
  - 集成测试: 端到端训练流程（小数据集）
  - 回归测试: 确保性能不低于基线
- **提交规范:** Conventional Commits
  - feat: 新功能（如 `feat: implement meta-optimizer module`）
  - fix: Bug 修复
  - refactor: 代码重构
  - docs: 文档更新
  - test: 测试相关
  - perf: 性能优化
  - chore: 构建/工具链变更

---

## 实验管理
- **配置文件:** YAML 格式（存放在 `configs/`）
- **检查点命名:** `{model}_{dataset}_{shot}shot_epoch{num}.pth`
- **日志存储:** `logs/{experiment_name}/`
- **可复现性:**
  - 固定随机种子（默认 42）
  - 记录完整超参数配置
  - 保存模型架构定义

---

## 代码组织原则
- **模块化:** 每个模块职责单一
- **可扩展:** 支持新增网络架构和数据集
- **可配置:** 超参数通过配置文件管理
- **可调试:** 关键步骤添加可选的中间输出

---

## 性能优化约定
- **显存管理:**
  - 优先使用 gradient checkpointing
  - 混合精度训练（AMP）可选
  - 定期清理 CUDA 缓存
- **计算优化:**
  - 避免不必要的 `.cpu()` 和 `.cuda()` 转换
  - 使用 in-place 操作（谨慎，计算图相关）
  - DataLoader 使用多进程（`num_workers`）

---

## 安全约定
- **数据隐私:** miniImageNet 数据集仅用于研究，不包含敏感信息
- **模型安全:** 避免加载未验证的检查点
- **代码安全:**
  - 禁止使用 `eval()` 或 `exec()`
  - 路径拼接使用 `pathlib.Path`
