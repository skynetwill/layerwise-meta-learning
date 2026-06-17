# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Chinese language academic paper** (19 pages, 100% pure Chinese) on layer-wise meta-learning for few-shot learning. The paper proposes an adaptive hyperparameter optimization method using bilevel optimization.

**Key Point**: This is a LaTeX documentation project, not a code implementation. The corresponding Python implementation is in the parent directory.

## Paper Topic

**Title**: 基于双层优化的层级元学习研究 - 自适应逐层超参数优化方法

**Core Innovation**: Using a meta-learner to dynamically compute layer-specific hyperparameters (learning rate and weight decay) rather than global hyperparameters, addressing the heterogeneity between shallow layers (general features) and deep layers (task-specific features) in few-shot learning scenarios.

## Compilation

**CRITICAL**: This project uses XeLaTeX (not pdflatex) for Chinese character support.

```bash
# Standard compilation workflow
cd paper_chinese
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex

# Quick compile (without bibliography)
xelatex main.tex
```

**Why XeLaTeX?**
- Required for `ctexbook` document class (Chinese LaTeX)
- UTF-8 encoding support
- Native Chinese font handling

## Document Structure

```
main.tex                    # Main document (ctexbook class)
├── sections/
│   ├── abstract.tex        # 摘要 (Abstract + keywords)
│   ├── introduction.tex    # 第一章：引言 (3 pages)
│   ├── related.tex         # 第二章：相关工作 (2 pages)
│   ├── method.tex          # 第三章：方法论 (4 pages)
│   ├── experiment.tex      # 第四章：实验与分析 (6 pages, 3 tables)
│   ├── discussion.tex      # 第五章：讨论 (2 pages)
│   └── conclusion.tex      # 第六章：结论 (2 pages)
├── refs.bib                # Bibliography (BibTeX format)
├── figures/                # Figures directory
└── main.pdf                # Compiled output (177 KB)
```

## Content Highlights

### Mathematical Framework
- **Meta-parameter matrix**: $\Lambda = [\alpha, \beta]$ where $\alpha_l$ = learning rate, $\beta_l$ = weight decay for layer $l$
- **Bilevel optimization**: Inner loop (support set adaptation) + outer loop (meta-parameter learning)
- **Key equations**: Layer-wise gradient descent with adaptive hyperparameters

### Experimental Data
- **Table 1**: 5-way 1-shot classification performance (3 methods comparison)
- **Table 2**: Ablation study (4 variants, 4 metrics)
- **Table 3**: Training time comparison (5 methods)

### Analysis Sections
- Layer-wise learning rate evolution
- Meta-gradient norm comparison
- Three failure modes analysis (global mode)
- Three working mechanisms explanation

## LaTeX Customization

### Document Class Settings
```latex
\documentclass[UTF8,a4paper,zihao=-4,oneside]{ctexbook}
```
- `UTF8`: Chinese encoding
- `zihao=-4`: Font size (小四号, approximately 12pt)
- `oneside`: Single-sided printing (no blank pages)

### Page Layout
- Margins: left=3cm, right=2.5cm, top=2.5cm, bottom=2.5cm
- Line spacing: 1.5
- Header: Chapter name (centered)
- Footer: Page number (centered)

### Packages Used
- `amsmath, amssymb, amsthm`: Mathematical typesetting
- `booktabs`: Professional tables
- `fancyhdr`: Custom headers/footers
- `hyperref`: PDF hyperlinks (hidelinks option)

## Common Editing Tasks

### Adding Content to Sections
Edit files in `sections/` directory directly. All content MUST be in Chinese (100% requirement).

### Adding References
1. Add BibTeX entry to `refs.bib`
2. Cite in text: `\cite{key}`
3. Recompile with bibtex step

### Adding Tables
Use `booktabs` package format:
```latex
\begin{table}[htbp]
\centering
\caption{表格标题}
\begin{tabular}{lcccc}
\toprule
... & ... & ... \\
\midrule
... & ... & ... \\
\bottomrule
\end{tabular}
\end{table}
```

### Adding Figures
1. Place image files in `figures/` directory
2. Include in text:
```latex
\begin{figure}[htbp]
\centering
\includegraphics[width=0.8\textwidth]{figures/filename}
\caption{图片标题}
\end{figure}
```

## File Encoding

**CRITICAL**: All `.tex` files MUST use UTF-8 encoding without BOM.

- Windows editors: Save as "UTF-8" (not "UTF-8 with BOM")
- Verify encoding if Chinese characters show as garbled text

## Quality Requirements

- **Language**: 100% Chinese (no English paragraphs except in math/citations)
- **Terminology**: Use Chinese academic terms consistently
- **Formatting**: Follow ctexbook conventions (章/节/小节)
- **Math**: Use proper Chinese mathematical punctuation (中文标点)

## Viewing Compiled PDF

```bash
# Windows
start main.pdf

# Linux
xdg-open main.pdf

# macOS
open main.pdf
```

## Troubleshooting

**Q: XeLaTeX not found**
```bash
# Install TeX Live (full distribution recommended)
# Windows: https://tug.org/texlive/windows.html
# Linux: sudo apt install texlive-full
# macOS: brew install --cask mactex
```

**Q: Chinese characters display as boxes**
- Verify file encoding is UTF-8
- Ensure `ctex` package is installed
- Use XeLaTeX (not pdflatex)

**Q: Bibliography not showing**
- Run full compilation workflow (xelatex → bibtex → xelatex × 2)
- Check `refs.bib` syntax
- Verify citation keys match

**Q: Compilation warnings about overfull hbox**
- Normal for Chinese text (word breaking differences)
- Safe to ignore unless text overflows page margins
- Adjust `\parskip` or use `\linebreak` if needed

## Related Projects

This paper documents the theoretical framework and experimental results. For the Python implementation, see the parent directory which contains:
- ResNet-12 backbone implementation
- Meta-learning training scripts
- Dataset loaders (miniImageNet, synthetic)
- Evaluation and visualization tools
