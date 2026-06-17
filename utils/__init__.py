"""
utils 模块初始化文件
提供数据加载、评估和检查点管理工具函数
"""

# 导入不依赖外部库的工具函数
from .metrics import compute_accuracy, compute_loss, format_accuracy_with_ci
from .checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint

__all__ = [
    'compute_accuracy',
    'compute_loss',
    'format_accuracy_with_ci',
    'save_checkpoint',
    'load_checkpoint',
    'get_latest_checkpoint',
]

# 可选导入：dataloader 依赖 torchmeta
try:
    from .dataloader import get_dataloader, validate_task_data
    __all__.extend(['get_dataloader', 'validate_task_data'])
except ImportError:
    # torchmeta 未安装时跳过
    pass
