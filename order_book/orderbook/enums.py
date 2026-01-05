"""
Level 2数据枚举类型定义
"""
from enum import Enum, IntEnum


class Direction(IntEnum):
    """订单方向"""
    BUY = 1   # 买
    SELL = 2  # 卖


class OrdActionType(IntEnum):
    """委托动作类型"""
    ADD = 1      # 新增委托
    DELETE = 2   # 删除委托
    STATUS = 3   # 产品状态


class TrdType(IntEnum):
    """成交类型"""
    UNKNOWN = 0     # 未知（委托撤单）
    UNKNOWN_N = 1   # 未知N
    BUY = 2         # 买入
    SELL = 3        # 卖出
