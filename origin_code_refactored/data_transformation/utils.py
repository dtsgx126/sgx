"""
数据转换工具函数库

功能描述:
    提供数据转换模块的通用工具函数
    
主要功能:
    1. 日志配置
    2. 文件路径处理
    3. 数据验证
    
修订: 2026-01-01 - Python 3.10+语法转译与注释
依赖: pandas>=2.2.0, numpy>=1.26.0
"""
import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np


def setup_logger(name: str, log_dir: Path = None, level: str = 'INFO') -> logging.Logger:
    """
    配置日志记录器
    
    功能:
        创建并配置logger，同时输出到文件和控制台
        
    参数:
        name: logger名称
        log_dir: 日志文件目录，None则不输出到文件
        level: 日志级别，默认'INFO'
        
    返回:
        Logger: 配置好的logger对象
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    
    # 避免重复添加handler
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f'{name}_{datetime.now():%Y%m%d_%H%M%S}.log'
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def format_date(year: int, month: int, day: int) -> tuple[str, str, str]:
    """
    格式化日期为字符串
    
    功能:
        将年月日格式化为两位数字符串
        
    参数:
        year: 年份
        month: 月份
        day: 日期
        
    返回:
        tuple: (year_str, month_str, day_str)
        
    示例:
        >>> format_date(2014, 1, 2)
        ('2014', '01', '02')
    """
    month_str = f'{month:02d}'
    day_str = f'{day:02d}'
    year_str = str(year)
    
    return year_str, month_str, day_str


def validate_order_book(
    order_book_bid: pd.DataFrame,
    order_book_ask: pd.DataFrame,
    logger: logging.Logger = None
) -> bool:
    """
    验证订单簿数据有效性
    
    功能:
        检查订单簿是否满足基本约束条件
        
    参数:
        order_book_bid: 买盘订单簿DataFrame
        order_book_ask: 卖盘订单簿DataFrame
        logger: 日志记录器
        
    返回:
        bool: True表示有效，False表示无效
        
    验证规则:
        1. 买盘价格降序排列
        2. 卖盘价格升序排列
        3. 最优买价 < 最优卖价（无交叉盘口）
        4. 数量均为非负数
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    is_valid = True
    
    # 检查买盘价格降序
    if len(order_book_bid) > 1:
        bid_prices = order_book_bid['Price'].values
        if not all(bid_prices[i] >= bid_prices[i+1] for i in range(len(bid_prices)-1)):
            logger.warning('买盘价格未降序排列')
            is_valid = False
    
    # 检查卖盘价格升序
    if len(order_book_ask) > 1:
        ask_prices = order_book_ask['Price'].values
        if not all(ask_prices[i] <= ask_prices[i+1] for i in range(len(ask_prices)-1)):
            logger.warning('卖盘价格未升序排列')
            is_valid = False
    
    # 检查是否存在交叉盘口
    if len(order_book_bid) > 0 and len(order_book_ask) > 0:
        best_bid = order_book_bid['Price'].iloc[0]
        best_ask = order_book_ask['Price'].iloc[0]
        if best_bid >= best_ask:
            logger.warning(f'存在交叉盘口: best_bid={best_bid}, best_ask={best_ask}')
            is_valid = False
    
    # 检查数量非负
    if 'QuantityDifference' in order_book_bid.columns:
        if (order_book_bid['QuantityDifference'] < 0).any():
            logger.warning('买盘存在负数量')
            is_valid = False
    
    if 'QuantityDifference' in order_book_ask.columns:
        if (order_book_ask['QuantityDifference'] < 0).any():
            logger.warning('卖盘存在负数量')
            is_valid = False
    
    return is_valid


def save_dataframe(
    df: pd.DataFrame,
    file_path: Path | str,
    file_format: str = 'csv',
    logger: logging.Logger = None
) -> None:
    """
    保存DataFrame到文件
    
    功能:
        支持多种格式保存DataFrame，并自动创建目录
        
    参数:
        df: 要保存的DataFrame
        file_path: 文件路径
        file_format: 文件格式，支持'csv'或'parquet'
        logger: 日志记录器
        
    异常:
        ValueError: 不支持的文件格式
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if file_format == 'csv':
        df.to_csv(file_path, index=False, encoding='utf-8')
    elif file_format == 'parquet':
        df.to_parquet(file_path, compression='snappy', index=False)
    else:
        raise ValueError(f'不支持的文件格式: {file_format}')
    
    logger.info(f'数据已保存至: {file_path} (格式: {file_format}, 行数: {len(df)})')


def load_dataframe(
    file_path: Path | str,
    file_format: str = 'csv',
    logger: logging.Logger = None
) -> pd.DataFrame:
    """
    从文件加载DataFrame
    
    功能:
        支持多种格式加载DataFrame
        
    参数:
        file_path: 文件路径
        file_format: 文件格式，支持'csv'或'parquet'
        logger: 日志记录器
        
    返回:
        DataFrame: 加载的数据
        
    异常:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的文件格式
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f'文件不存在: {file_path}')
    
    if file_format == 'csv':
        df = pd.read_csv(file_path)
    elif file_format == 'parquet':
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f'不支持的文件格式: {file_format}')
    
    logger.info(f'数据已加载: {file_path} (格式: {file_format}, 行数: {len(df)})')
    
    return df
