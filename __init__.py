try:
    from .numpy_mini_transformer import *          # 作为包导入（正常用法）
except ImportError:                                # 被当作顶层模块导入（pytest 收集 / 直接执行）
    from numpy_mini_transformer import *

__version__ = "0.6.0"
__author__ = 'xyzYaeMiko'