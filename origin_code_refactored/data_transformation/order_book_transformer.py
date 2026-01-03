"""
订单簿重构模块

功能描述:
    将逐笔委托数据重构为订单簿快照序列
    支持动态N档深度配置
    
主要功能:
    1. 读取逐笔委托数据
    2. 事件驱动订单簿重构
    3. 按时间戳采样订单簿快照
    4. 输出CSV格式订单簿序列
    
作者: Original - Rory
修订: 2026-01-01 - Python 3.10+语法转译与注释
依赖: pandas>=2.2.0, numpy>=1.26.0, tqdm>=4.66.0
"""
import pandas as pd
import numpy as np
import csv
from pathlib import Path
from typing import Tuple
from tqdm import tqdm
import logging

from utils import setup_logger, format_date, validate_order_book, save_dataframe


class OrderBookTransformer:
    """
    订单簿转换器类
    
    功能:
        将逐笔委托数据转换为订单簿快照序列
        
    属性:
        best_price_number: 订单簿深度档数
        logger: 日志记录器
    """
    
    def __init__(self, best_price_number: int = 3, log_dir: Path = None):
        """
        初始化订单簿转换器
        
        参数:
            best_price_number: 订单簿深度档数，默认3档
            log_dir: 日志目录
        """
        self.best_price_number = best_price_number
        self.logger = setup_logger('OrderBookTransformer', log_dir)
        
    def read_file(
        self,
        year: int,
        month: int,
        day: int,
        path: str,
        series: str
    ) -> pd.DataFrame:
        """
        读取逐笔委托数据CSV文件
        
        功能:
            根据日期和合约代码读取SGX逐笔数据，并过滤指定合约
            
        参数:
            year: 年份
            month: 月份
            day: 日期
            path: 数据路径前缀
            series: 合约代码（如'CNF14'表示2014年1月交割）
            
        返回:
            DataFrame: 包含该合约所有逐笔委托记录
            
        数据列说明:
            - Series: 合约代码
            - TimeStamp: 时间戳
            - OrderNumber: 订单编号
            - OrderBookPosition: 订单簿位置
            - Price: 价格
            - QuantityDifference: 数量变化（正数为新增/增加，负数为撤单/减少）
            - BidOrAsk: 买卖方向（'B'买/'A'卖）
            - BestPrice: 当前最优价格
            - BestQuantity: 最优价格对应数量
        """
        # 格式化月份和日期为两位数字符串
        year_str, month_str, day_str = format_date(year, month, day)
        
        # 构建文件路径
        datapath = f'{path}{year_str}.{month_str}.{day_str}.csv'
        
        # 读取CSV文件
        try:
            data = pd.read_csv(datapath)
        except FileNotFoundError:
            self.logger.error(f'数据文件不存在: {datapath}')
            raise
        
        # 过滤指定合约
        data = data[data['Series'] == series].reset_index(drop=True)
        
        if len(data) == 0:
            self.logger.warning(f'合约 {series} 在 {year_str}-{month_str}-{day_str} 无数据')
        else:
            self.logger.info(
                f'已读取数据: {datapath}, 合约: {series}, 记录数: {len(data)}'
            )
        
        return data
    
    def insert(
        self,
        order_book_data: pd.DataFrame,
        data_to_insert: pd.DataFrame,
        ob_position: int
    ) -> pd.DataFrame:
        """
        在订单簿中插入订单
        
        功能:
            在指定位置插入新订单，维护订单簿排序
            
        参数:
            order_book_data: 原订单簿DataFrame
            data_to_insert: 要插入的订单DataFrame
            ob_position: 插入位置（索引）
            
        返回:
            DataFrame: 插入后的订单簿
        """
        top = order_book_data.iloc[0:ob_position]
        bottom = order_book_data.iloc[ob_position:]
        return pd.concat([top, data_to_insert, bottom]).reset_index(drop=True)
    
    def draw_out(
        self,
        order_book_data: pd.DataFrame,
        ob_position: int
    ) -> pd.DataFrame:
        """
        从订单簿中移除订单
        
        功能:
            移除指定位置的订单
            
        参数:
            order_book_data: 原订单簿DataFrame
            ob_position: 移除位置（索引）
            
        返回:
            DataFrame: 移除后的订单簿
        """
        top = order_book_data.iloc[0:ob_position]
        bottom = order_book_data.iloc[ob_position + 1:]
        return pd.concat([top, bottom]).reset_index(drop=True)
    
    def order_book_to_csv(
        self,
        order_book_bid: pd.DataFrame,
        order_book_ask: pd.DataFrame,
        data: pd.DataFrame,
        i: int,
        output_file: Path
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        输出当前订单簿快照到CSV
        
        功能:
            聚合相同价格的订单，输出前N档买卖盘快照
            
        参数:
            order_book_bid: 买盘订单簿
            order_book_ask: 卖盘订单簿
            data: 原始数据
            i: 当前数据索引
            output_file: 输出文件路径
            
        返回:
            tuple: (聚合后的买盘, 聚合后的卖盘)
        """
        # 按价格聚合数量
        order_book_bid_sum = order_book_bid[['Price', 'QuantityDifference']].groupby(
            by=['Price'], as_index=False, sort=False
        ).sum()
        
        order_book_ask_sum = order_book_ask[['Price', 'QuantityDifference']].groupby(
            by=['Price'], as_index=False, sort=False
        ).sum()
        
        # 过滤数量为0的档位
        order_book_bid_sum = order_book_bid_sum[
            order_book_bid_sum['QuantityDifference'] != 0.0
        ].reset_index(drop=True)
        
        order_book_ask_sum = order_book_ask_sum[
            order_book_ask_sum['QuantityDifference'] != 0.0
        ].reset_index(drop=True)
        
        # 合并买卖盘
        order_book_bid_ask = pd.concat([
            order_book_bid_sum[['Price', 'QuantityDifference']],
            order_book_ask_sum[['Price', 'QuantityDifference']]
        ], axis=1)
        
        # 写入CSV
        with open(output_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["TimeStamp", data['TimeStamp'].iloc[i-1]])
            
            # 写入前N档数据
            for idx in range(min(len(order_book_bid_ask), self.best_price_number)):
                writer.writerow(order_book_bid_ask.iloc[idx].values.tolist())
        
        return order_book_bid_sum, order_book_ask_sum
    
    def first_order_create(
        self,
        index_: int,
        data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, pd.DataFrame, int]:
        """
        建立初始委托簿
        
        功能:
            从第index_个时间戳开始建立初始订单簿
            
        参数:
            index_: 时间戳索引
            data: 原始数据
            
        返回:
            tuple: (买盘订单簿, 卖盘订单簿, 合并快照, 时间戳, 数据切片, 最后索引)
        """
        timestamp = data['TimeStamp'].unique()[index_]
        self.logger.info(f'创建初始订单簿，时间戳: {timestamp}')
        
        # 找到该时间戳的最后一条记录
        index_find = data[data['TimeStamp'].str.contains(timestamp)].index[-1]
        y = data.iloc[:index_find + 1]
        
        # 分离买卖盘
        bid = y[y['BidOrAsk'] == 'B'][['Price', 'OrderNumber', 'QuantityDifference', 'QuantityDifference_']]
        ask = y[y['BidOrAsk'] == 'A'][['Price', 'OrderNumber', 'QuantityDifference', 'QuantityDifference_']]
        
        # 排序：买盘降序，卖盘升序
        order_book_bid = bid.sort_values(by='Price', ascending=False)
        order_book_bid = order_book_bid[order_book_bid['QuantityDifference'] != 0].reset_index(drop=True)
        
        order_book_ask = ask.sort_values(by='Price', ascending=True)
        order_book_ask = order_book_ask[order_book_ask['QuantityDifference'] != 0].reset_index(drop=True)
        
        # 聚合
        order_book_bid_sum = order_book_bid[['Price', 'QuantityDifference']].groupby(
            by=['Price'], as_index=False, sort=False
        ).sum()
        
        order_book_ask_sum = order_book_ask[['Price', 'QuantityDifference']].groupby(
            by=['Price'], as_index=False, sort=False
        ).sum()
        
        # 检查并清理数量为0的价格
        zero_bid = order_book_bid_sum[order_book_bid_sum['QuantityDifference'] == 0.0]
        zero_ask = order_book_ask_sum[order_book_ask_sum['QuantityDifference'] == 0.0]
        
        if len(zero_bid) > 0 and len(zero_ask) > 0:
            self.logger.warning('买卖盘都存在数量为0的价格档位')
            price_bid_zero = zero_bid['Price'].iloc[0]
            price_ask_zero = zero_ask['Price'].iloc[0]
            order_book_bid = order_book_bid[order_book_bid['Price'] != price_bid_zero]
            order_book_ask = order_book_ask[order_book_ask['Price'] != price_ask_zero]
        elif len(zero_bid) > 0:
            self.logger.warning('买盘存在数量为0的价格档位')
            price_bid_zero = zero_bid['Price'].iloc[0]
            order_book_bid = order_book_bid[order_book_bid['Price'] != price_bid_zero]
        elif len(zero_ask) > 0:
            self.logger.warning('卖盘存在数量为0的价格档位')
            price_ask_zero = zero_ask['Price'].iloc[0]
            order_book_ask = order_book_ask[order_book_ask['Price'] != price_ask_zero]
        
        # 最终聚合
        order_book_bid_sum = order_book_bid_sum[
            order_book_bid_sum['QuantityDifference'] != 0
        ].reset_index(drop=True)
        
        order_book_ask_sum = order_book_ask_sum[
            order_book_ask_sum['QuantityDifference'] != 0
        ].reset_index(drop=True)
        
        order_book_bid_ask = pd.concat([
            order_book_bid_sum[['Price', 'QuantityDifference']],
            order_book_ask_sum[['Price', 'QuantityDifference']]
        ], axis=1)
        
        return order_book_bid, order_book_ask, order_book_bid_ask, timestamp, y, index_find
    
    def transform(
        self,
        year: int,
        month: int,
        day: int,
        path: str,
        series: str,
        output_dir: str = None
    ) -> Path:
        """
        订单簿重构主函数
        
        功能:
            执行完整的订单簿重构流程
            
        参数:
            year: 年份
            month: 月份
            day: 日期
            path: 数据路径前缀
            series: 合约代码
            output_dir: 输出目录
            
        返回:
            Path: 输出文件路径
        """
        # 读取数据
        data = self.read_file(year, month, day, path, series)
        
        # 准备输出文件
        if output_dir is None:
            output_dir = Path('outputs/order_books')
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        year_str, month_str, day_str = format_date(year, month, day)
        output_file = output_dir / f'order_book_{self.best_price_number}_{year_str}_{month_str}_{day_str}.csv'
        
        # 初始化CSV文件（写入表头）
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Bid", "Bid_Quantity", "Ask", "Ask_Quantity"])
        
        # 数据预处理
        data['QuantityDifference'] = data['QuantityDifference'].astype(float)
        data['QuantityDifference_'] = data['QuantityDifference']
        
        # 建立初始订单簿
        self.logger.info('开始建立初始订单簿...')
        for time in range(1000):
            try:
                order_book_bid, order_book_ask, order_book_bid_ask, timestamp, y, index_find = \
                    self.first_order_create(time, data)
                
                if len(order_book_bid) > 0 and len(order_book_ask) > 0:
                    # 写入初始快照
                    with open(output_file, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow(["TimeStamp", timestamp])
                        for i in range(min(len(order_book_bid_ask), self.best_price_number)):
                            writer.writerow(order_book_bid_ask.iloc[i].values.tolist())
                    break
            except IndexError:
                self.logger.warning(f'时间索引 {time} 超出范围')
                break
        
        self.logger.info(f'初始订单簿建立完成，起始索引: {index_find}')
        self.logger.info(f'订单簿快照已保存至: {output_file}')
        
        return output_file
