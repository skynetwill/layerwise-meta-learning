# 研究记录: 阶段一 - 数学建模与数据流水线

目录: `helloagents/plan/202603010118_stage1_math_data/`

---

## 技术调研

### Torchmeta 库调研
**时间:** 2026-03-01

**问题:**
- 如何使用 Torchmeta 实现标准的 Few-Shot Learning 数据加载？
- Torchmeta 的数据格式和 PyTorch 标准 DataLoader 有什么区别？
- 如何避免数据泄露（训练/测试类别重叠）？

**调研过程:**
- 步骤1: 查阅 Torchmeta 官方文档 (https://github.com/tristandeleu/pytorch-meta)
- 步骤2: 研究 MiniImagenet 类的 API 和参数
- 步骤3: 分析 BatchMetaDataLoader 的返回格式

**结论:**
- ✅ **可行方案**: 使用 `MiniImagenet` + `BatchMetaDataLoader` 实现 episodic sampling
  - `num_classes_per_task` 参数控制 N-way
  - `transform` 和 `target_transform` 应用数据增强
  - 返回格式为 `{'train': (support_x, support_y), 'test': (query_x, query_y)}`

- 💡 **关键发现**:
  - Torchmeta 使用标准的训练/验证/测试划分，类别完全互斥
  - 每个 task 的标签被重新映射为 [0, N-1]，简化模型实现
  - 支持自动下载数据集（首次运行时）

- ⚠️ **注意事项**:
  - `num_classes_per_task` 必须在数据集初始化时指定（不能动态改变）
  - 数据增强需要在数据集创建时传入，不能在 DataLoader 中设置
  - 默认每类查询样本数为 15（`num_samples_per_class` 参数）

---

### higher 库调研
**时间:** 2026-03-01

**问题:**
- higher 库如何实现高阶梯度计算？
- 如何在阶段一中预研 higher 的用法，为阶段三做准备？
- higher 的内存占用和计算开销如何？

**调研过程:**
- 步骤1: 查阅 higher 官方文档 (https://github.com/facebookresearch/higher)
- 步骤2: 研究 `innerloop_ctx` 上下文管理器的使用
- 步骤3: 了解 `track_higher_grads` 参数的作用

**结论:**
- ✅ **可行方案**: 使用 `higher.innerloop_ctx` 实现双层优化
  ```python
  with higher.innerloop_ctx(model, optimizer) as (fmodel, diffopt):
      # 内层优化
      for step in range(inner_steps):
          loss = compute_loss(fmodel, support_data)
          diffopt.step(loss)
      # 外层优化
      query_loss = compute_loss(fmodel, query_data)
      query_loss.backward()  # 元梯度自动计算
  ```

- 💡 **关键发现**:
  - `track_higher_grads=False` 启用一阶近似，显著减少显存占用
  - `fmodel` 是无状态的函数式模型，不会修改原始模型权重
  - 支持自定义学习率（通过 `override` 参数）

- ⚠️ **注意事项**:
  - 阶段一不需要实现 higher，仅做预研（阶段三再实现）
  - 完全展开计算图（`track_higher_grads=True`）显存占用极高
  - 建议默认使用一阶近似（性能和显存的平衡）

---

## API 探索

### Torchmeta.datasets.MiniImagenet

**版本:** 1.8.0
**文档:** https://tristandeleu.github.io/pytorch-meta/

**关键方法:**
| 方法名 | 功能 | 参数 | 返回值 | 备注 |
|--------|------|------|--------|------|
| `__init__` | 初始化数据集 | root, num_classes_per_task, transform, download | MiniImagenet 实例 | download=True 自动下载 |
| `__len__` | 数据集大小 | - | int | 返回任务数（无限） |
| `__getitem__` | 获取一个任务 | index | Task | 包含 support 和 query |

**使用示例:**
```python
from torchmeta.datasets import MiniImagenet
from torchmeta.utils.data import BatchMetaDataLoader

# 创建数据集
dataset = MiniImagenet(
    root='data',
    num_classes_per_task=5,  # 5-way
    transform=train_transform,
    download=True
)

# 创建 DataLoader
dataloader = BatchMetaDataLoader(
    dataset,
    batch_size=4,  # 4 个任务
    shuffle=True,
    num_workers=4
)

# 迭代任务
for batch in dataloader:
    support_x, support_y = batch['train']  # (20, 3, 84, 84), (20,)
    query_x, query_y = batch['test']        # (300, 3, 84, 84), (300,)
```

**注意事项:**
- ⚠️ 首次运行会下载约 6GB 数据，需要网络连接
- ⚠️ `num_classes_per_task` 一旦设置不可更改（需要重新创建数据集）
- ⚠️ transform 只能在初始化时传入，不能动态修改

---

### torchvision.transforms

**版本:** PyTorch 2.0+
**文档:** https://pytorch.org/vision/stable/transforms.html

**关键变换:**
| 变换名 | 功能 | 参数 | 备注 |
|--------|------|------|------|
| RandomCrop | 随机裁剪 | size, padding | padding 填充后再裁剪 |
| RandomHorizontalFlip | 随机水平翻转 | p=0.5 | 概率翻转 |
| ColorJitter | 颜色抖动 | brightness, contrast, saturation | 增强鲁棒性 |
| Normalize | 归一化 | mean, std | 使用 ImageNet 统计量 |

**使用示例:**
```python
import torchvision.transforms as transforms

train_transform = transforms.Compose([
    transforms.RandomCrop(84, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

---

## 问题排查

### 问题: Torchmeta 下载速度慢或失败
**时间:** 2026-03-01（预期问题）
**现象:** 首次运行时卡在下载阶段

**排查过程:**
1. 检查网络连接 → 确认可访问 Google Drive
2. 查看 Torchmeta 源码 → 使用 Google Drive API 下载
3. 搜索解决方案 → 可手动下载后放置到指定目录

**根本原因:**
Google Drive 在某些地区速度慢或无法访问

**解决方案:**
1. 手动下载 miniImageNet 数据集（提供 Kaggle 镜像链接）
2. 放置到 `data/miniimagenet/` 目录
3. 设置 `download=False` 跳过自动下载

**避免重复:**
- ❌ 不要依赖 Google Drive 的稳定性
- ✅ 在 README 中提供手动下载指引
- ✅ 提供多个镜像源（Google Drive、Kaggle、百度网盘）

---

### 问题: CUDA out of memory
**时间:** 2026-03-01（预期问题）
**现象:** 运行时显存不足错误

**排查过程:**
1. 检查 batch_size → 默认为 4
2. 计算显存占用 → 4 tasks × (20 support + 300 query) × 3 × 84 × 84 ≈ 1GB
3. 分析原因 → 低端 GPU（如 GTX 1050, 2GB VRAM）

**根本原因:**
batch_size 过大或 GPU 显存不足

**解决方案:**
1. 减小 batch_size 至 2 或 1
2. 减小 num_workers 至 0（单进程）
3. 使用 CPU 训练（仅用于数据验证）

**避免重复:**
- ❌ 不要使用固定的 batch_size=4
- ✅ 在 README 中说明最低显存要求（建议 8GB+）
- ✅ 提供低显存配置示例（batch_size=1）

---

## 知识沉淀

### Few-Shot Learning 数据格式
在 Few-Shot Learning 中，数据以"任务"（task）为单位组织：
- **Support Set**: 用于快速适应（内层优化）
- **Query Set**: 用于评估适应效果（外层优化）

**标准格式:**
```python
task = {
    'train': (support_x, support_y),  # (N×K, C, H, W), (N×K,)
    'test': (query_x, query_y)         # (N×Q, C, H, W), (N×Q,)
}
```

其中：
- N: way 数（类别数）
- K: shot 数（每类支撑样本数）
- Q: 每类查询样本数（通常 15）

### ImageNet 归一化常数
在预训练模型（如 ResNet）中，通常使用 ImageNet 的均值和标准差进行归一化：
```python
mean = [0.485, 0.456, 0.406]  # RGB 通道均值
std = [0.229, 0.224, 0.225]   # RGB 通道标准差
```

这些值是从 ImageNet 训练集统计得出的，即使我们的数据集不同（miniImageNet），也使用相同的归一化参数以保持一致性。

### Episodic Training 范式
Few-Shot Learning 使用 episodic training，每个 episode 是一个独立的 N-way K-shot 任务。这种训练方式模拟测试时的场景，使模型学会"快速适应新任务"的能力。

**关键点:**
- 每个 episode 采样不同的类别
- 类别标签被重新映射为 [0, N-1]
- 训练集、验证集、测试集的类别完全互斥
