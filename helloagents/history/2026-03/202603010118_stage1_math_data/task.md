# 任务清单: 阶段一 - 数学建模与数据流水线

目录: `helloagents/plan/202603010118_stage1_math_data/`

---

## 1. 环境配置与依赖管理

- [√] 1.1 创建 `requirements.txt`，列出所有依赖及版本范围，验证 why.md#需求背景-驱动因素
- [√] 1.2 创建 `setup_env.sh` 环境配置脚本，实现自动化依赖安装，验证 why.md#核心场景-验证环境依赖-运行环境验证脚本
- [√] 1.3 在 `setup_env.sh` 中添加环境验证逻辑（Python/PyTorch/CUDA/Torchmeta/higher），验证 why.md#核心场景-验证环境依赖-运行环境验证脚本

## 2. 数学推导文档

- [√] 2.1 创建 `docs/mathematical_formulation.tex`，编写符号定义和双层优化框架章节，验证 why.md#核心场景-编写数学推导文档-完整推导双层优化公式
- [√] 2.2 在 `docs/mathematical_formulation.tex` 中推导内层优化公式（层级学习率和权重衰减），验证 why.md#核心场景-编写数学推导文档-完整推导双层优化公式，依赖任务 2.1
- [√] 2.3 在 `docs/mathematical_formulation.tex` 中推导外层元梯度计算和一阶近似，验证 why.md#核心场景-编写数学推导文档-完整推导双层优化公式，依赖任务 2.2

## 3. 数据加载器实现

- [√] 3.1 创建 `utils/__init__.py` 模块初始化文件
- [√] 3.2 创建 `utils/dataloader.py`，实现 `get_dataloader()` 函数基础框架，验证 why.md#核心场景-实现-n-way-k-shot-数据加载-加载-5-way-1-shot-训练任务，依赖任务 3.1
- [√] 3.3 在 `utils/dataloader.py` 中实现数据增强逻辑（训练/测试不同策略），验证 why.md#核心场景-实现-n-way-k-shot-数据加载-数据增强自动应用，依赖任务 3.2
- [√] 3.4 在 `utils/dataloader.py` 中添加数据验证函数（类别互斥、标签连续性、形状检查），验证 why.md#风险评估（数据泄露缓解），依赖任务 3.3

## 4. 单元测试

- [√] 4.1 创建 `tests/__init__.py` 测试模块初始化文件
- [√] 4.2 创建 `tests/test_dataloader.py`，实现数据加载器基础测试（形状、标签、batch 大小），验证 how.md#测试与部署-测试策略，依赖任务 3.4
- [√] 4.3 在 `tests/test_dataloader.py` 中添加数据增强测试和可复现性测试，验证 how.md#测试与部署-测试策略，依赖任务 4.2

## 5. 安全检查

- [√] 5.1 执行安全检查（按G9: 数据验证、错误处理、版本锁定、无敏感信息泄露）

## 6. 文档更新

- [√] 6.1 更新 `CLAUDE.md`，添加阶段一完成状态和数据加载器使用说明
- [√] 6.2 更新 `helloagents/wiki/modules/utils.md`，补充已实现的 API 文档
- [√] 6.3 更新 `helloagents/CHANGELOG.md`，记录阶段一变更

## 7. 验证与测试

- [-] 7.1 运行环境验证脚本 `bash setup_env.sh`，确保所有依赖安装成功
> 备注: 需要用户在本地环境手动运行
- [-] 7.2 运行单元测试 `pytest tests/test_dataloader.py -v`，确保测试覆盖率 ≥ 80%
> 备注: 需要用户在本地环境手动运行（需要先安装依赖和下载数据集）
- [-] 7.3 手动测试数据加载器，验证能成功加载 5-way 1-shot 任务并显示样本
> 备注: 需要用户在本地环境手动运行
