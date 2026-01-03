"""
训练测试集构建模块

功能描述:
    从订单簿快照构建特征矩阵和交易标签
    
主要功能:
    1. 读取订单簿快照CSV
    2. 计算涨跌幅特征（30个时间窗口）
    3. 计算深度加权特征（17组权重配置）
    4. 生成交易标签
    5. 构建上午和下午时段特征DataFrame
    
作者: Original - Rory
修订: 2026-01-01 - Python 3.10+语法转译与注释
依赖: pandas>=2.2.0, numpy>=1.26.0, tqdm>=4.66.0
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
from tqdm import tqdm
import logging

from utils import setup_logger, save_dataframe
import sys
sys.path.append('..')
from config import RISE_RATIO_WINDOWS, DEPTH_WEIGHT_CONFIGS, TRADED_TIME_SEC


class TrainTestBuilder:
    """
    训练测试集构建器
    
    功能:
        从订单簿快照构建特征矩阵和标签
        
    属性:
        orderbook_depth: 订单簿深度档数
        traded_time: 预测标签的时间窗口（秒）
        logger: 日志记录器
    """
    
    def __init__(
        self,
        orderbook_depth: int = 3,
        traded_time: int = TRADED_TIME_SEC,
        log_dir: Path = None
    ):
        """
        初始化构建器
        
        参数:
            orderbook_depth: 订单簿深度档数
            traded_time: 预测标签时间窗口（秒）
            log_dir: 日志目录
        """
        self.orderbook_depth = orderbook_depth
        self.traded_time = traded_time
        self.logger = setup_logger('TrainTestBuilder', log_dir)
    
    def order_book(self, month: int, day: int, data_dir: Path = None) -> tuple:
        """
        读取并解析订单簿快照CSV
        
        功能:
            读取订单簿CSV并提取各档价格和数量
            
        参数:
            month: 月份
            day: 日期
            data_dir: 数据目录
            
        返回:
            tuple: (时间戳, 订单簿DataFrame, 买卖价格数组1-3档, 买卖数量数组1-3档)
        """
        if data_dir is None:
            data_dir = Path('outputs/order_books')
        
        datapath = data_dir / f'order_book_{self.orderbook_depth}_2014_{month}_{day}.csv'
        
        self.logger.info(f'读取订单簿快照: {datapath}')
        order_book_df = pd.read_csv(datapath, sep=',')
        
        # 提取各档数据（每4行为一个快照）
        bid_price_1 = order_book_df['Bid'][1::4].astype(float).values / 100.0
        bid_price_2 = order_book_df['Bid'][2::4].astype(float).values / 100.0
        bid_price_3 = order_book_df['Bid'][3::4].astype(float).values / 100.0
        
        timestamp = order_book_df['Bid_Quantity'][0::4].values
        
        bid_quantity_1 = order_book_df['Bid_Quantity'][1::4].astype(float).values
        bid_quantity_2 = order_book_df['Bid_Quantity'][2::4].astype(float).values
        bid_quantity_3 = order_book_df['Bid_Quantity'][3::4].astype(float).values
        
        ask_price_1 = order_book_df['Ask'][1::4].astype(float).values / 100.0
        ask_price_2 = order_book_df['Ask'][2::4].astype(float).values / 100.0
        ask_price_3 = order_book_df['Ask'][3::4].astype(float).values / 100.0
        
        ask_quantity_1 = order_book_df['Ask_Quantity'][1::4].astype(float).values
        ask_quantity_2 = order_book_df['Ask_Quantity'][2::4].astype(float).values
        ask_quantity_3 = order_book_df['Ask_Quantity'][3::4].astype(float).values
        
        # 处理NaN值
        bid_quantity_1[np.isnan(bid_quantity_1)] = 0
        bid_quantity_2[np.isnan(bid_quantity_2)] = 0
        bid_quantity_3[np.isnan(bid_quantity_3)] = 0
        ask_quantity_1[np.isnan(ask_quantity_1)] = 0
        ask_quantity_2[np.isnan(ask_quantity_2)] = 0
        ask_quantity_3[np.isnan(ask_quantity_3)] = 0
        
        self.logger.info(f'订单簿快照加载完成，样本数: {len(timestamp)}')
        
        return (timestamp, order_book_df, bid_price_1, bid_price_2, bid_price_3,
                bid_quantity_1, bid_quantity_2, bid_quantity_3,
                ask_price_1, ask_price_2, ask_price_3,
                ask_quantity_1, ask_quantity_2, ask_quantity_3)
    
    def time_transform(self, timestamp_time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        时间戳转换为相对秒数
        
        功能:
            将时间戳字符串转换为相对于09:00的秒数
            
        参数:
            timestamp_time: 时间戳数组
            
        返回:
            tuple: (绝对时间秒数, 相对时间秒数)
        """
        time_second_basic = []
        time_second = []
        
        for timestamp in timestamp_time:
            # 解析时间戳格式: 'YYYY-MM-DDDHH:MM:SS.fffff'
            # 提取小时、分钟、秒
            second = (float(timestamp[11]) * 36000 +  # 十小时位
                     float(timestamp[12]) * 3600 +   # 小时位
                     float(timestamp[14]) * 600 +    # 十分钟位
                     float(timestamp[15]) * 60 +     # 分钟位
                     float(timestamp[17]) * 10 +     # 十秒位
                     float(timestamp[18]))           # 秒位
            
            # 相对于09:00:00的秒数
            time_second_basic.append(second - 32400.0)  # 32400 = 9*3600
            time_second.append(second)
        
        return np.array(time_second), np.array(time_second_basic)
    
    def weight_percentage(
        self,
        w1: float, w2: float, w3: float,
        ask_quantity_1: np.ndarray,
        ask_quantity_2: np.ndarray,
        ask_quantity_3: np.ndarray,
        bid_quantity_1: np.ndarray,
        bid_quantity_2: np.ndarray,
        bid_quantity_3: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算深度加权特征
        
        功能:
            使用指定权重计算买卖盘深度比例特征
            
        参数:
            w1, w2, w3: 第1-3档的权重
            ask_quantity_1-3: 卖盘1-3档数量数组
            bid_quantity_1-3: 买盘1-3档数量数组
            
        返回:
            tuple: (W_AB除法比, W_A_B差分比)
            
        公式:
            - W_AB = (w1*AQ1 + w2*AQ2 + w3*AQ3) / (w1*BQ1 + w2*BQ2 + w3*BQ3)
            - W_A_B = (Weight_Ask - Weight_Bid) / (Weight_Ask + Weight_Bid)
        """
        # 计算加权深度
        Weight_Ask = w1 * ask_quantity_1 + w2 * ask_quantity_2 + w3 * ask_quantity_3
        Weight_Bid = w1 * bid_quantity_1 + w2 * bid_quantity_2 + w3 * bid_quantity_3
        
        # 除法比（避免除零）
        W_AB = np.divide(Weight_Ask, Weight_Bid, 
                        out=np.ones_like(Weight_Ask), 
                        where=Weight_Bid != 0)
        
        # 差分比
        denominator = Weight_Ask + Weight_Bid
        W_A_B = np.divide(Weight_Ask - Weight_Bid, denominator,
                         out=np.zeros_like(Weight_Ask),
                         where=denominator != 0)
        
        return W_AB, W_A_B
    
    def rise_ask(
        self,
        Ask1: np.ndarray,
        timestamp_time_second: np.ndarray,
        before_time: float
    ) -> np.ndarray:
        """
        计算价格涨跌幅
        
        功能:
            计算相对于before_time秒前的价格涨跌幅百分比
            
        参数:
            Ask1: 卖一价数组
            timestamp_time_second: 时间基准数组（秒）
            before_time: 回溯时间窗口（秒）
            
        返回:
            ndarray: 涨跌幅百分比数组
            
        公式:
            rise_ratio = (当前价 - before_time秒前价) / before_time秒前价 * 100
        """
        # 处理0值
        Ask1_clean = Ask1.copy()
        Ask1_clean[Ask1_clean == 0] = np.mean(Ask1_clean[Ask1_clean > 0])
        
        rise_ratio = []
        
        # 找到before_time对应的索引位置
        index = np.where(timestamp_time_second >= before_time)[0]
        if len(index) == 0:
            index_start = 0
        else:
            index_start = index[0]
        
        # 开盘前before_time分钟，使用开盘价作为基准
        for i in range(index_start):
            rise_ratio_ = round((Ask1_clean[i] - Ask1_clean[0]) / Ask1_clean[0] * 100, 5)
            rise_ratio.append(rise_ratio_)
        
        # 之后使用滚动窗口
        for i in range(index_start, len(Ask1_clean)):
            # 找到before_time秒前的索引
            target_indices = np.where(
                timestamp_time_second[:i] >= timestamp_time_second[i] - before_time
            )[0]
            
            if len(target_indices) > 0:
                index_hist = target_indices[0]
            else:
                index_hist = 0
            
            rise_ratio_ = round(
                (Ask1_clean[i] - Ask1_clean[index_hist]) / Ask1_clean[index_hist] * 100,
                5
            )
            rise_ratio.append(rise_ratio_)
        
        return np.array(rise_ratio)
    
    def traded_label_one_second(
        self,
        time1: int,
        time2: int,
        time_second_basic: np.ndarray,
        bid_price_1: np.ndarray,
        ask_price_1: np.ndarray
    ) -> Tuple[list, list]:
        """
        生成交易标签（每秒级别）
        
        功能:
            基于未来价格走势判断是否存在套利机会
            
        参数:
            time1: 起始时间（秒）
            time2: 结束时间（秒）
            time_second_basic: 时间基准数组
            bid_price_1: 买一价数组
            ask_price_1: 卖一价数组
            
        返回:
            tuple: (标签列表, [起始索引, 结束索引])
            
        标签逻辑:
            如果当前买一价在未来traded_time秒内能击穿卖一价，则label=1
        """
        traded = []
        index_range = []
        
        # 找到起始索引
        if time1 == 0:
            index_one = np.where(time_second_basic <= 0)[0][-1]
        else:
            index_one = np.where(time_second_basic <= time1)[0][-1]
        
        for t in tqdm(
            range(time1, time2),
            desc=f'生成标签 {time1//60}-{time2//60}min',
            leave=False,
            unit='秒'
        ):
            # 找到当前秒对应的索引
            index_array = np.where(
                (time_second_basic < t + 1) & (time_second_basic >= t)
            )[0]
            
            if len(index_array) > 0:
                index = index_array[-1]
                
                # 记录起止索引
                if t == time1:
                    index_range.append(index)
                if t == time2 - 1:
                    index_range.append(index)
                
                # 计算标签
                if t < 25200 - self.traded_time:  # 不在最后traded_time秒内
                    # 找到未来traded_time秒内的最低卖一价
                    index_min = np.where(time_second_basic <= t + self.traded_time)[0][-1]
                    traded_min = ask_price_1[index:index_min]
                    
                    # 判断是否存在套利机会
                    if bid_price_1[index] > min(traded_min):
                        traded.append(1)
                    else:
                        traded.append(0)
                else:
                    # 最后traded_time秒，与终盘价格比较
                    if bid_price_1[index] > ask_price_1[-1]:
                        traded.append(1)
                    else:
                        traded.append(0)
            
            elif len(index_array) == 0 and len(traded) > 0:
                # 当前秒无数据，前向填充
                traded.append(traded[-1])
        
        return traded, index_range
    
    def build_features(
        self,
        month: int,
        day: int,
        output_dir: Path = None
    ) -> Dict[str, Path]:
        """
        构建特征矩阵
        
        功能:
            计算所有特征并生成上午/下午时段的特征DataFrame
            
        参数:
            month: 月份
            day: 日期
            output_dir: 输出目录
            
        返回:
            dict: {'UP': 上午特征路径, 'DOWN': 下午特征路径}
        """
        self.logger.info(f'开始构建特征: 2014-{month}-{day}')
        
        # 读取订单簿
        (timestamp, order_book_df, bid_price_1, bid_price_2, bid_price_3,
         bid_quantity_1, bid_quantity_2, bid_quantity_3,
         ask_price_1, ask_price_2, ask_price_3,
         ask_quantity_1, ask_quantity_2, ask_quantity_3) = self.order_book(month, day)
        
        # 时间转换
        time_second, time_second_basic = self.time_transform(timestamp)
        
        # 提取卖一价（从09:00开始）
        index_start = np.where(time_second_basic <= 0.0)[0][-1]
        Ask1 = ask_price_1[index_start:]
        
        # 1. 计算涨跌幅特征（30个窗口）
        self.logger.info('计算涨跌幅特征...')
        rise_features = {}
        for idx, window in enumerate(
            tqdm(RISE_RATIO_WINDOWS, desc='涨跌幅特征', unit='窗口'),
            start=1
        ):
            rise_features[f'rise_ratio_{idx}'] = self.rise_ask(Ask1, time_second_basic, window)
        
        # 2. 计算深度权重特征（17组配置）
        self.logger.info('计算深度加权特征...')
        depth_features = {}
        for config_name, weights in tqdm(
            DEPTH_WEIGHT_CONFIGS.items(),
            desc='深度特征',
            unit='配置'
        ):
            W_AB, W_A_B = self.weight_percentage(
                weights[0], weights[1], weights[2],
                ask_quantity_1, ask_quantity_2, ask_quantity_3,
                bid_quantity_1, bid_quantity_2, bid_quantity_3
            )
            depth_features[f'W_AB_{config_name}'] = W_AB
            depth_features[f'W_A_B_{config_name}'] = W_A_B
        
        # 3. 生成标签
        self.logger.info('生成交易标签...')
        
        # 上午时段: 09:00-11:30 (0-9000秒)
        labels_up, index_up = self.traded_label_one_second(
            0, 9000, time_second_basic, bid_price_1, ask_price_1
        )
        
        # 下午时段: 13:00-16:00 (14400-25200秒)
        labels_down, index_down = self.traded_label_one_second(
            14400, 25200, time_second_basic, bid_price_1, ask_price_1
        )
        
        # 4. 构建DataFrame并保存
        if output_dir is None:
            output_dir = Path('outputs/features')
        else:
            output_dir = Path(output_dir)
        
        output_paths = {}
        
        # 上午时段
        self.logger.info('构建上午时段特征DataFrame...')
        feature_data_up = {'label': labels_up}
        
        # 添加涨跌幅特征
        for key, values in rise_features.items():
            feature_data_up[key] = values[:len(labels_up)]
        
        # 添加深度特征
        for key, values in depth_features.items():
            feature_data_up[key] = values[:len(labels_up)]
        
        # 添加价格列（用于回测）
        feature_data_up['bid_price_1'] = bid_price_1[:len(labels_up)]
        feature_data_up['ask_price_1'] = ask_price_1[:len(labels_up)]
        
        df_up = pd.DataFrame(feature_data_up)
        path_up = output_dir / f'features_{self.orderbook_depth}_2014_{month}_{day}_UP.csv'
        save_dataframe(df_up, path_up, file_format='csv', logger=self.logger)
        output_paths['UP'] = path_up
        
        # 下午时段
        self.logger.info('构建下午时段特征DataFrame...')
        feature_data_down = {'label': labels_down}
        
        # 由于下午时段的起始索引不同，需要调整
        offset = index_down[0]
        
        for key, values in rise_features.items():
            feature_data_down[key] = values[offset:offset+len(labels_down)]
        
        for key, values in depth_features.items():
            feature_data_down[key] = values[offset:offset+len(labels_down)]
        
        feature_data_down['bid_price_1'] = bid_price_1[offset:offset+len(labels_down)]
        feature_data_down['ask_price_1'] = ask_price_1[offset:offset+len(labels_down)]
        
        df_down = pd.DataFrame(feature_data_down)
        path_down = output_dir / f'features_{self.orderbook_depth}_2014_{month}_{day}_DOWN.csv'
        save_dataframe(df_down, path_down, file_format='csv', logger=self.logger)
        output_paths['DOWN'] = path_down
        
        self.logger.info('特征构建完成！')
        
        return output_paths
