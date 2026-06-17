#!/bin/bash
# 环境配置脚本 - 阶段一：数学建模与数据流水线
# 用于自动化依赖安装和环境验证

set -e  # 遇到错误立即退出

echo "========================================="
echo "  动态层级超参自适应元学习项目"
echo "  环境配置脚本 v1.0"
echo "========================================="
echo ""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. 检查 Python 版本
echo "步骤 1/5: 检查 Python 版本..."
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 8 ]; then
    echo -e "${GREEN}✓${NC} Python 版本: $PYTHON_VERSION (符合要求 >= 3.8)"
else
    echo -e "${RED}✗${NC} Python 版本过低: $PYTHON_VERSION (需要 >= 3.8)"
    exit 1
fi
echo ""

# 2. 创建虚拟环境（可选）
echo "步骤 2/5: 创建虚拟环境..."
if [ ! -d "venv" ]; then
    echo "创建新的虚拟环境..."
    python -m venv venv
    echo -e "${GREEN}✓${NC} 虚拟环境已创建: venv/"
else
    echo -e "${YELLOW}!${NC} 虚拟环境已存在，跳过创建"
fi

# 激活虚拟环境提示
echo ""
echo -e "${YELLOW}提示:${NC} 请手动激活虚拟环境："
echo "  - Linux/Mac: source venv/bin/activate"
echo "  - Windows (Git Bash): source venv/Scripts/activate"
echo "  - Windows (PowerShell): venv\\Scripts\\Activate.ps1"
echo ""
read -p "虚拟环境已激活? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${RED}✗${NC} 已取消安装"
    exit 1
fi

# 3. 安装依赖
echo "步骤 3/5: 安装 Python 依赖..."
pip install --upgrade pip
pip install -r requirements.txt
echo -e "${GREEN}✓${NC} 依赖安装完成"
echo ""

# 4. 验证核心依赖
echo "步骤 4/5: 验证核心依赖..."

# 4.1 检查 PyTorch
echo -n "  - PyTorch: "
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "未安装")
if [ "$TORCH_VERSION" != "未安装" ]; then
    echo -e "${GREEN}$TORCH_VERSION${NC}"
else
    echo -e "${RED}未安装${NC}"
    exit 1
fi

# 4.2 检查 CUDA
echo -n "  - CUDA 可用: "
CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")
if [ "$CUDA_AVAILABLE" == "True" ]; then
    CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda)" 2>/dev/null)
    echo -e "${GREEN}是 (CUDA $CUDA_VERSION)${NC}"
else
    echo -e "${YELLOW}否 (将使用 CPU 模式)${NC}"
fi

# 4.3 检查 Torchmeta
echo -n "  - Torchmeta: "
TORCHMETA_VERSION=$(python -c "import torchmeta; print(torchmeta.__version__)" 2>/dev/null || echo "未安装")
if [ "$TORCHMETA_VERSION" != "未安装" ]; then
    echo -e "${GREEN}$TORCHMETA_VERSION${NC}"
else
    echo -e "${RED}未安装${NC}"
    exit 1
fi

# 4.4 检查 higher
echo -n "  - higher: "
HIGHER_VERSION=$(python -c "import higher; print(higher.__version__)" 2>/dev/null || echo "未安装")
if [ "$HIGHER_VERSION" != "未安装" ]; then
    echo -e "${GREEN}$HIGHER_VERSION${NC}"
else
    echo -e "${RED}未安装${NC}"
    exit 1
fi

# 4.5 检查其他依赖
echo -n "  - NumPy: "
python -c "import numpy; print(numpy.__version__)" 2>/dev/null || echo -e "${RED}未安装${NC}"

echo -n "  - matplotlib: "
python -c "import matplotlib; print(matplotlib.__version__)" 2>/dev/null || echo -e "${RED}未安装${NC}"

echo -n "  - pytest: "
python -c "import pytest; print(pytest.__version__)" 2>/dev/null || echo -e "${RED}未安装${NC}"

echo ""

# 5. 环境信息摘要
echo "步骤 5/5: 环境信息摘要"
echo "========================================="
echo "Python 版本:    $PYTHON_VERSION"
echo "PyTorch 版本:   $TORCH_VERSION"
echo "CUDA 可用:      $CUDA_AVAILABLE"
if [ "$CUDA_AVAILABLE" == "True" ]; then
    GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null)
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null)
    echo "GPU 数量:       $GPU_COUNT"
    echo "GPU 型号:       $GPU_NAME"
fi
echo "Torchmeta:      $TORCHMETA_VERSION"
echo "higher:         $HIGHER_VERSION"
echo "========================================="
echo ""

echo -e "${GREEN}✓ 环境配置完成！${NC}"
echo ""
echo "下一步："
echo "  1. 运行测试: pytest tests/test_dataloader.py -v"
echo "  2. 开始开发: 阅读 CLAUDE.md 获取更多信息"
