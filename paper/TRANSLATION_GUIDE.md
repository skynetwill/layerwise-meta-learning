# 论文中文翻译指南

## 已完成的翻译

### 1. 框架文件
- `main_cn.tex` - 中文版主文档（使用ctex包支持中文）
- `sections_cn/abstract.tex` - 摘要翻译
- `sections_cn/introduction.tex` - 引言翻译

### 2. 剩余章节需要翻译

以下章节需要从英文版翻译：

#### Related Work (相关工作)
- 源文件: `sections/related_work.tex`
- 目标: `sections_cn/related_work.tex`
- 关键术语翻译：
  - Meta-Learning → 元学习
  - Few-Shot Learning → 小样本学习
  - Optimization-based → 基于优化的
  - Metric-based → 基于度量的

#### Methodology (方法论)
- 源文件: `sections/methodology.tex`
- 目标: `sections_cn/methodology.tex`
- 关键术语：
  - Bilevel Optimization → 双层优化
  - Inner Loop → 内循环
  - Outer Loop → 外循环
  - Meta-parameters → 元参数

#### Experiments (实验)
- 源文件: `sections/experiments.tex`
- 目标: `sections_cn/experiments.tex`
- 保持：
  - 数字不变
  - 表格格式
  - 引用标签（\ref, \cite）

#### Conclusion (结论)
- 源文件: `sections/conclusion.tex`
- 目标: `sections_cn/conclusion.tex`

## 翻译原则

### 1. 术语一致性
```
English → Chinese
- Layer-wise → 层级/逐层
- Meta-Learning → 元学习
- Hyperparameter → 超参数
- Learning Rate → 学习率
- Weight Decay → 权重衰减
- Convergence → 收敛性
- Ablation Study → 消融研究
```

### 2. 保持不变的内容
- 数学公式：$\Lambda$, $O(1/\sqrt{T})$
- 引用：\cite{finn2017maml}
- 标签：\label{}, \ref{}
- 数字和百分比：45.67%, 20.45%

### 3. 图表说明
- 图题(\caption)需要翻译
- 表格内容翻译，但保持数据
- 算法伪代码可选翻译

## 编译方法

### 使用XeLaTeX（推荐）
```bash
cd paper
xelatex main_cn.tex
bibtex main_cn
xelatex main_cn.tex
xelatex main_cn.tex
```

### 使用PDFLaTeX + CTeX
```bash
cd paper
pdflatex main_cn.tex
bibtex main_cn
pdflatex main_cn.tex
pdflatex main_cn.tex
```

## 快速翻译建议

### 方法1: 使用翻译工具辅助
1. 复制英文章节内容
2. 使用DeepL或Google Translate翻译
3. 人工校对专业术语
4. 调整学术语言表达

### 方法2: 逐段翻译
1. 打开英文和中文文件并排显示
2. 逐段翻译，保持段落结构
3. 特别注意公式前后的衔接
4. 编译检查格式

### 方法3: 重点翻译
如果时间有限，优先翻译：
1. ✅ 摘要（已完成）
2. ✅ 引言（已完成）
3. 📝 实验章节（包含结果）
4. 📝 结论
5. 📝 方法论（技术细节可简化）

## 质量检查清单

翻译完成后检查：
- [ ] 所有\cite引用正常工作
- [ ] 所有\ref引用指向正确
- [ ] 数学公式显示正常
- [ ] 图表编号连续
- [ ] 术语翻译一致
- [ ] 语句通顺流畅
- [ ] 编译无错误

## 常见问题

### Q: 参考文献如何处理？
A: 参考文献使用原英文即可，BibTeX会自动处理。

### Q: 图表需要重新生成吗？
A: 不需要，直接引用英文版的图表文件（../figures/）

### Q: 数学公式需要翻译吗？
A: 不需要，数学公式保持原样，只翻译公式前后的文字说明。

---
**创建时间:** 2026-03-04
**状态:** 已完成框架 + 摘要 + 引言
