# 技术方案 - Phase 4: 消融实验与可视化

**创建时间:** 2026-03-01 15:45
**复杂度:** 中（实验框架 + 可视化系统）
**风险等级:** 低（主要是工程实现，技术风险较小）

---

## 架构设计

### 系统概览
```
┌─────────────────────────────────────────────────────────────┐
│                   消融实验与可视化系统                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌───────────────────┐    ┌──────────────────┐             │
│  │  run_ablation.py  │───>│  Experiment      │             │
│  │  (实验调度器)       │    │  Configurations  │             │
│  └───────────────────┘    └──────────────────┘             │
│           │                                                 │
│           ├─> Method 1: Baseline Static                     │
│           ├─> Method 2: Meta Layer-wise                     │
│           ├─> Method 3: Meta Global                         │
│           ├─> Method 4: Meta LR-only                        │
│           └─> Method 5: Meta WD-only                        │
│                        │                                    │
│                        ▼                                    │
│           ┌──────────────────────┐                          │
│           │   Training & Eval    │                          │
│           │  (使用已有train脚本)   │                          │
│           └──────────────────────┘                          │
│                        │                                    │
│                        ▼                                    │
│           ┌──────────────────────┐                          │
│           │   Results Storage    │                          │
│           │  - Checkpoints       │                          │
│           │  - Logs (JSON)       │                          │
│           │  - TensorBoard       │                          │
│           └──────────────────────┘                          │
│                        │                                    │
│                        ▼                                    │
│           ┌──────────────────────┐                          │
│           │   visualize.py       │                          │
│           │  (可视化生成器)        │                          │
│           └──────────────────────┘                          │
│                        │                                    │
│                        ▼                                    │
│           ┌──────────────────────┐                          │
│           │   Figures Output     │                          │
│           │  - Learning Rate     │                          │
│           │  - Performance Bar   │                          │
│           │  - Loss Curves       │                          │
│           │  - Heatmap           │                          │
│           │  - Ablation Table    │                          │
│           └──────────────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 核心模块设计

### 模块 1: `run_ablation.py` - 消融实验调度器

#### 设计思路
使用统一的实验配置接口，通过修改配置参数调用已有的训练脚本（train_baseline.py或train_meta.py），实现不同实验方法的自动化运行。

#### 核心功能

##### 1. 实验配置管理
```python
# configs/ablation.yaml
experiments:
  - name: "baseline_static"
    script: "train_baseline.py"
    args:
      dataset: "synthetic"
      epochs: 20
      lr: 0.1
      weight_decay: 5e-4
      n_way: 5
      k_shot: 1

  - name: "meta_layerwise"
    script: "train_meta.py"
    args:
      dataset: "synthetic"
      epochs: 20
      inner_steps: 5
      outer_lr: 0.001
      first_order: false

  - name: "meta_global"
    script: "train_meta.py"
    args:
      # 修改meta_gradient.py使所有层共享元学习率
      num_layers: 1  # 全局模式
      ...
```

##### 2. 实验调度逻辑
```python
def run_ablation_study(config_file, output_dir, quick_mode=False):
    """
    运行消融实验

    Args:
        config_file: 实验配置文件路径（YAML）
        output_dir: 结果输出目录
        quick_mode: 快速模式（2 epochs，用于验证）

    Returns:
        results: 实验结果汇总（DataFrame）
    """
    # 1. 加载实验配置
    experiments = load_config(config_file)

    # 2. 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / f"ablation_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 3. 遍历实验配置
    results = []
    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"Running Experiment: {exp['name']}")
        print(f"{'='*60}\n")

        # 修改参数（如果是quick模式）
        if quick_mode:
            exp['args']['epochs'] = 2
            exp['args']['batch_size'] = 2

        # 创建实验专属目录
        exp_dir = run_dir / exp['name']
        exp_dir.mkdir(exist_ok=True)

        # 保存实验配置
        save_config(exp, exp_dir / 'config.yaml')

        # 构建命令行
        cmd = build_command(exp['script'], exp['args'], exp_dir)

        # 执行实验
        start_time = time.time()
        returncode = run_command(cmd)
        elapsed_time = time.time() - start_time

        if returncode != 0:
            print(f"[ERROR] Experiment {exp['name']} failed!")
            continue

        # 收集结果
        result = collect_results(exp_dir, exp['name'], elapsed_time)
        results.append(result)

    # 4. 生成汇总表格
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(run_dir / 'ablation_summary.csv', index=False)

    print(f"\n{'='*60}")
    print(f"Ablation Study Complete!")
    print(f"Results saved to: {run_dir}")
    print(f"{'='*60}\n")

    return summary_df
```

##### 3. 结果收集
```python
def collect_results(exp_dir, exp_name, elapsed_time):
    """从实验目录收集结果"""
    # 读取训练日志
    log_file = exp_dir / 'logs' / 'training_log.json'
    if log_file.exists():
        with open(log_file, 'r') as f:
            log_data = json.load(f)

        # 提取最佳验证准确率
        best_val_acc = max([epoch['val_acc'] for epoch in log_data if 'val_acc' in epoch])
        final_query_loss = log_data[-1].get('query_loss', None)
    else:
        best_val_acc = None
        final_query_loss = None

    # 读取checkpoint（获取最终准确率和置信区间）
    checkpoint_file = exp_dir / 'checkpoints' / 'best.pth'
    if checkpoint_file.exists():
        checkpoint = torch.load(checkpoint_file, map_location='cpu')
        final_acc = checkpoint.get('val_acc', best_val_acc)
    else:
        final_acc = best_val_acc

    return {
        'experiment': exp_name,
        'accuracy': final_acc,
        'query_loss': final_query_loss,
        'training_time_sec': elapsed_time,
    }
```

---

### 模块 2: `visualize.py` - 可视化生成器

#### 设计思路
从TensorBoard日志和JSON日志中提取数据，使用matplotlib/seaborn生成高质量图表。

#### 图表设计

##### 图表 1: 层级学习率演化曲线
```python
def plot_layer_lr_evolution(log_dir, output_file):
    """
    绘制层级学习率随epoch的演化曲线

    Args:
        log_dir: TensorBoard日志目录
        output_file: 输出文件路径（PNG/PDF）
    """
    # 1. 从TensorBoard日志提取数据
    from tensorboard.backend.event_processing import event_accumulator

    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    # 提取MetaLR标签
    layer_lrs = {
        'Block1': [],
        'Block2': [],
        'Block3': [],
        'Block4': [],
    }

    for tag in ea.Tags()['scalars']:
        if tag.startswith('MetaLR/'):
            layer_name = tag.split('/')[1]
            events = ea.Scalars(tag)
            epochs = [e.step for e in events]
            values = [e.value for e in events]

            # 映射到标准命名
            if 'block1' in layer_name:
                layer_lrs['Block1'] = (epochs, values)
            elif 'block2' in layer_name:
                layer_lrs['Block2'] = (epochs, values)
            elif 'block3' in layer_name:
                layer_lrs['Block3'] = (epochs, values)
            elif 'block4' in layer_name:
                layer_lrs['Block4'] = (epochs, values)

    # 2. 绘图
    plt.figure(figsize=(10, 6))

    for layer_name, (epochs, values) in layer_lrs.items():
        plt.plot(epochs, values, label=layer_name, linewidth=2)

    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Layer-wise Learning Rate', fontsize=14)
    plt.title('Meta-Learning Rate Evolution Over Training', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # 3. 保存
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')  # 矢量图
    plt.close()
```

##### 图表 2: 性能对比柱状图
```python
def plot_performance_comparison(summary_csv, output_file):
    """
    绘制不同方法的性能对比柱状图

    Args:
        summary_csv: 汇总CSV文件路径
        output_file: 输出文件路径
    """
    # 1. 读取数据
    df = pd.read_csv(summary_csv)

    # 2. 绘图
    plt.figure(figsize=(12, 6))

    x = range(len(df))
    plt.bar(x, df['accuracy'], width=0.6, alpha=0.8)

    # 如果有置信区间，添加误差棒
    if 'accuracy_ci' in df.columns:
        plt.errorbar(x, df['accuracy'], yerr=df['accuracy_ci'],
                     fmt='none', ecolor='black', capsize=5)

    plt.xticks(x, df['experiment'], rotation=15, ha='right')
    plt.ylabel('Accuracy (%)', fontsize=14)
    plt.title('Performance Comparison Across Methods', fontsize=16)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    # 3. 高亮最优值
    best_idx = df['accuracy'].idxmax()
    plt.bar(best_idx, df.loc[best_idx, 'accuracy'],
            color='green', alpha=0.8, label='Best')

    plt.legend()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
```

##### 图表 3: 训练损失曲线
```python
def plot_loss_curves(log_dirs, output_file):
    """
    绘制多个实验的训练损失曲线对比

    Args:
        log_dirs: 实验日志目录列表（字典 {实验名: 日志目录}）
        output_file: 输出文件路径
    """
    plt.figure(figsize=(10, 6))

    for exp_name, log_dir in log_dirs.items():
        # 读取JSON日志
        log_file = Path(log_dir) / 'logs' / 'training_log.json'
        if not log_file.exists():
            continue

        with open(log_file, 'r') as f:
            log_data = json.load(f)

        epochs = [entry['epoch'] for entry in log_data]
        losses = [entry.get('query_loss', entry.get('train_loss')) for entry in log_data]

        # 平滑处理（移动平均）
        if len(losses) > 5:
            losses_smooth = np.convolve(losses, np.ones(5)/5, mode='valid')
            epochs_smooth = epochs[2:-2]
        else:
            losses_smooth = losses
            epochs_smooth = epochs

        plt.plot(epochs_smooth, losses_smooth, label=exp_name, linewidth=2)

    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Query Loss', fontsize=14)
    plt.title('Training Loss Comparison', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.yscale('log')  # 对数刻度
    plt.tight_layout()

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
```

##### 图表 4: 超参数热图
```python
def plot_hyperparameter_heatmap(log_dir, output_file):
    """
    绘制层级学习率的时间演化热图

    Args:
        log_dir: TensorBoard日志目录
        output_file: 输出文件路径
    """
    # 1. 提取数据
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    # 构建矩阵: (num_epochs, num_layers)
    layer_names = ['block1', 'block2', 'block3', 'block4']
    heatmap_data = []

    for layer_name in layer_names:
        tag = f'MetaLR/{layer_name}'
        events = ea.Scalars(tag)
        values = [e.value for e in events]
        heatmap_data.append(values)

    heatmap_data = np.array(heatmap_data).T  # (epochs, layers)

    # 2. 绘图
    plt.figure(figsize=(10, 8))

    sns.heatmap(heatmap_data,
                xticklabels=['Block1', 'Block2', 'Block3', 'Block4'],
                yticklabels=[f'Epoch {i}' for i in range(heatmap_data.shape[0])],
                cmap='YlOrRd',
                cbar_kws={'label': 'Learning Rate'})

    plt.xlabel('Layer', fontsize=14)
    plt.ylabel('Epoch', fontsize=14)
    plt.title('Layer-wise Learning Rate Heatmap', fontsize=16)
    plt.tight_layout()

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
```

##### 图表 5: 消融实验对比表
```python
def plot_ablation_table(summary_csv, output_file):
    """
    生成消融实验对比表（以图片形式）

    Args:
        summary_csv: 汇总CSV文件路径
        output_file: 输出文件路径
    """
    # 1. 读取数据
    df = pd.read_csv(summary_csv)

    # 2. 格式化数据
    df['accuracy'] = df['accuracy'].apply(lambda x: f"{x:.2f}%")
    df['query_loss'] = df['query_loss'].apply(lambda x: f"{x:.4f}")
    df['training_time_sec'] = df['training_time_sec'].apply(lambda x: f"{x/60:.1f} min")

    # 3. 创建表格图
    fig, ax = plt.subplots(figsize=(12, len(df)*0.5 + 1))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(cellText=df.values,
                     colLabels=df.columns,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # 高亮表头
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 高亮最优值
    best_idx = df['accuracy'].astype(str).str.replace('%', '').astype(float).idxmax()
    for i in range(len(df.columns)):
        table[(best_idx+1, i)].set_facecolor('#90EE90')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
```

---

### 模块 3: 元学习变体实现

#### Meta Global（全局元学习）
修改LayerWiseMetaLearner，使所有层共享同一个元学习率：

```python
# 在models/meta_gradient.py中添加全局模式
class LayerWiseMetaLearner(nn.Module):
    def __init__(self, ..., global_mode=False):
        ...
        if global_mode:
            # 全局模式：所有层共享元学习率
            self.layer_lrs = nn.Parameter(torch.tensor([init_lr]))
            self.layer_wds = nn.Parameter(torch.tensor([init_wd]))
        else:
            # 层级模式：每层独立元学习率
            self.layer_lrs = nn.Parameter(torch.full((num_layers,), init_lr))
            self.layer_wds = nn.Parameter(torch.full((num_layers,), init_wd))

    def _get_layer_lr(self, layer_idx):
        if self.global_mode:
            return torch.clamp(self.layer_lrs[0], ...)
        else:
            return torch.clamp(self.layer_lrs[layer_idx], ...)
```

#### Meta LR-only / WD-only
通过配置参数控制哪些元参数可学习：

```python
# 在LayerWiseMetaLearner.__init__中添加
self.layer_lrs = nn.Parameter(...) if learn_lr else init_lr  # 固定值
self.layer_wds = nn.Parameter(...) if learn_wd else init_wd  # 固定值

# 在meta_optimizer中只添加可学习参数
learnable_params = []
if isinstance(self.layer_lrs, nn.Parameter):
    learnable_params.append(self.layer_lrs)
if isinstance(self.layer_wds, nn.Parameter):
    learnable_params.append(self.layer_wds)

meta_optimizer = torch.optim.Adam(learnable_params, lr=outer_lr)
```

---

## 变更增量

### ADDED Requirements
**新增的需求/规格:**
- 消融实验调度器（`run_ablation.py`）- 所属模块: experiments
- 可视化生成器（`visualize.py`）- 所属模块: visualization
- 消融实验配置文件（`configs/ablation.yaml`）- 所属模块: configuration
- 元学习变体（全局模式、LR-only、WD-only）- 所属模块: models

### MODIFIED Requirements
**修改的需求/规格:**
- `models/meta_gradient.py` → 添加global_mode、learn_lr、learn_wd参数 ([变更原因]: 支持消融实验变体)
- `train_meta.py` → 添加--global-mode、--learn-lr、--learn-wd参数 ([变更原因]: 命令行支持实验变体)

### REMOVED Requirements
**移除的需求/规格:**
- 无

---

## 依赖管理

### 新增依赖
```python
# requirements.txt 新增
matplotlib>=3.5.0
seaborn>=0.12.0
pandas>=1.4.0
scipy>=1.8.0
```

---

## 实施顺序

1. **阶段 1: 依赖安装和环境验证** (优先级: P0)
   - 安装可视化依赖（matplotlib, seaborn, pandas）
   - 验证TensorBoard日志可读性

2. **阶段 2: 元学习变体实现** (优先级: P0)
   - 修改LayerWiseMetaLearner支持全局模式
   - 添加LR-only和WD-only模式

3. **阶段 3: 消融实验框架** (优先级: P0)
   - 实现run_ablation.py核心逻辑
   - 创建configs/ablation.yaml
   - 快速模式验证

4. **阶段 4: 可视化系统** (优先级: P1)
   - 实现5种图表生成函数
   - 集成到visualize.py

5. **阶段 5: 完整实验运行** (优先级: P2)
   - 在合成数据集上运行完整实验
   - 生成所有可视化图表
   - 验证结果质量

---

**评审检查清单:**
- [ ] 消融实验框架设计合理
- [ ] 可视化图表符合论文标准
- [ ] 实验变体实现正确
- [ ] 代码可复现性强

---

**最后更新:** 2026-03-01 15:45
