"""
特征提取器 - 计算价格涨跌特征和订单簿深度特征
完全按照开源项目的计算逻辑实现
"""
import numpy as np
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    特征提取器类
    负责从订单簿快照序列中提取价格涨跌特征和深度特征
    """
    
    # 17种权重组合配置
    WEIGHT_COMBINATIONS = [
        ('100', 100.0, 0.0, 0.0),
        ('010', 0.0, 100.0, 0.0),
        ('001', 0.0, 0.0, 100.0),
        ('910', 90.0, 10.0, 0.0),
        ('820', 80.0, 20.0, 0.0),
        ('730', 70.0, 30.0, 0.0),
        ('640', 60.0, 40.0, 0.0),
        ('550', 50.0, 50.0, 0.0),
        ('721', 70.0, 20.0, 10.0),
        ('532', 50.0, 30.0, 20.0),
        ('111', 1.0, 1.0, 1.0),
        ('190', 10.0, 90.0, 0.0),
        ('280', 20.0, 80.0, 0.0),
        ('370', 30.0, 70.0, 0.0),
        ('460', 40.0, 60.0, 0.0),
        ('127', 10.0, 20.0, 70.0),
        ('235', 20.0, 30.0, 50.0),
    ]
    
    def __init__(self, time_multiplier: float = 5.0):
        """
        初始化特征提取器
        
        Args:
            time_multiplier: 时间窗口乘数，用于调整涨跌特征的时间窗口
        """
        self.time_multiplier = time_multiplier
        
        # 生成30个时间窗口（秒）
        # 基础窗口: 6min, 6.5min, 7min, ..., 20min, 20.5min
        base_windows_minutes = [6.0 + 0.5 * i for i in range(30)]
        self.time_windows = [int(60 * minutes * time_multiplier) for minutes in base_windows_minutes]
        
        logger.info(f"FeatureExtractor initialized with time_multiplier={time_multiplier}")
        logger.info(f"Time windows (seconds): {self.time_windows[:5]}...{self.time_windows[-5:]}")
    
    def rise_ask(self, Ask1: np.ndarray, timestamp_time_second: np.ndarray, 
                 before_time: float) -> np.ndarray:
        """
        计算指定时间窗口的价格涨跌比率特征
        完全按照开源项目的逻辑实现
        
        Args:
            Ask1: 卖一价序列
            timestamp_time_second: 时间戳秒数序列（相对于09:00）
            before_time: 时间窗口（秒）
        
        Returns:
            涨跌比率数组（百分比）
        """
        # 处理零值，用平均值替换
        Ask1_copy = Ask1.copy()
        Ask1_copy[Ask1_copy == 0] = np.mean(Ask1_copy[Ask1_copy > 0]) if np.any(Ask1_copy > 0) else 1.0
        
        rise_ratio = []
        index = np.where(timestamp_time_second >= before_time)[0]
        
        if len(index) == 0:
            # 所有数据都在before_time之前
            index_start = 0
        else:
            index_start = index[0]
        
        # 开盘前before_time的数据，与第一个快照比较
        for i in range(0, index_start):
            rise_ratio_ = round((Ask1_copy[i] - Ask1_copy[0]) * 1.0 / Ask1_copy[0] * 100, 5)
            rise_ratio.append(rise_ratio_)
        
        # 之后的数据，与before_time秒前的快照比较
        for i in range(index_start, len(Ask1_copy)):
            # 找到i时刻之前before_time秒的位置
            index_before = np.where(timestamp_time_second[:i] >= timestamp_time_second[i] - before_time)[0]
            if len(index_before) > 0:
                idx_start = index_before[0]
            else:
                idx_start = 0
            
            rise_ratio_ = round((Ask1_copy[i] - Ask1_copy[idx_start]) * 1.0 / Ask1_copy[idx_start] * 100, 5)
            rise_ratio.append(rise_ratio_)
        
        return np.array(rise_ratio)
    
    def weight_percentage(self, w1: float, w2: float, w3: float,
                          ask_quantity_1: np.ndarray, ask_quantity_2: np.ndarray, ask_quantity_3: np.ndarray,
                          bid_quantity_1: np.ndarray, bid_quantity_2: np.ndarray, bid_quantity_3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算加权订单簿深度特征
        
        Args:
            w1, w2, w3: 三档价格的权重
            ask_quantity_1/2/3: 卖盘三档数量
            bid_quantity_1/2/3: 买盘三档数量
        
        Returns:
            W_AB: 加权卖盘数量 / 加权买盘数量
            W_A_B: (加权卖盘数量 - 加权买盘数量) / (加权卖盘数量 + 加权买盘数量)
        """
        # 计算加权数量
        Weight_Ask = w1 * ask_quantity_1 + w2 * ask_quantity_2 + w3 * ask_quantity_3
        Weight_Bid = w1 * bid_quantity_1 + w2 * bid_quantity_2 + w3 * bid_quantity_3
        
        # 避免除零错误
        Weight_Bid = np.where(Weight_Bid == 0, 1e-6, Weight_Bid)
        Weight_Sum = Weight_Ask + Weight_Bid
        Weight_Sum = np.where(Weight_Sum == 0, 1e-6, Weight_Sum)
        
        # 计算比率特征和差值特征
        W_AB = Weight_Ask / Weight_Bid
        W_A_B = (Weight_Ask - Weight_Bid) / Weight_Sum
        
        return W_AB, W_A_B
    
    def extract_price_features(self, snapshots: List[Dict]) -> Dict[str, np.ndarray]:
        """
        提取30个价格涨跌特征
        
        Args:
            snapshots: 订单簿快照列表
        
        Returns:
            包含30个涨跌特征的字典
        """
        logger.info("Extracting price rise/fall features...")
        
        # 提取卖一价序列和时间戳序列
        ask_prices_1 = []
        timestamps = []
        
        for snapshot in snapshots:
            if snapshot['ask_prices'] and len(snapshot['ask_prices']) > 0:
                ask_prices_1.append(snapshot['ask_prices'][0])
            else:
                # 如果没有卖一价，使用上一个值或0
                ask_prices_1.append(ask_prices_1[-1] if ask_prices_1 else 0.0)
            
            timestamps.append(snapshot['timestamp'])
        
        # 转换为numpy数组
        Ask1 = np.array(ask_prices_1)
        
        # 计算相对秒数（相对于第一个快照的时间）
        if len(timestamps) > 0 and timestamps[0] is not None:
            first_time = timestamps[0]
            time_second_basic = np.array([
                (ts - first_time).total_seconds() if ts else 0.0 
                for ts in timestamps
            ])
        else:
            time_second_basic = np.arange(len(timestamps), dtype=float)
        
        # 计算30个涨跌特征
        rise_features = {}
        for i, before_time in enumerate(self.time_windows, start=1):
            feature_name = f'rise_ratio_ask_{i}'
            rise_features[feature_name] = self.rise_ask(Ask1, time_second_basic, before_time)
            
            if i % 10 == 0:
                logger.info(f"Calculated {i}/30 price features")
        
        logger.info(f"Price features extracted: {len(rise_features)} features")
        return rise_features
    
    def extract_depth_features(self, snapshots: List[Dict]) -> Dict[str, np.ndarray]:
        """
        提取34个订单簿深度特征（17种权重×2）
        
        Args:
            snapshots: 订单簿快照列表
        
        Returns:
            包含34个深度特征的字典
        """
        logger.info("Extracting order book depth features...")
        
        # 提取三档买卖量
        bid_quantity_1 = []
        bid_quantity_2 = []
        bid_quantity_3 = []
        ask_quantity_1 = []
        ask_quantity_2 = []
        ask_quantity_3 = []
        
        for snapshot in snapshots:
            # 买盘数量
            if snapshot['bid_volumes'] and len(snapshot['bid_volumes']) > 0:
                bid_quantity_1.append(snapshot['bid_volumes'][0])
            else:
                bid_quantity_1.append(0)
            
            if snapshot['bid_volumes'] and len(snapshot['bid_volumes']) > 1:
                bid_quantity_2.append(snapshot['bid_volumes'][1])
            else:
                bid_quantity_2.append(0)
            
            if snapshot['bid_volumes'] and len(snapshot['bid_volumes']) > 2:
                bid_quantity_3.append(snapshot['bid_volumes'][2])
            else:
                bid_quantity_3.append(0)
            
            # 卖盘数量
            if snapshot['ask_volumes'] and len(snapshot['ask_volumes']) > 0:
                ask_quantity_1.append(snapshot['ask_volumes'][0])
            else:
                ask_quantity_1.append(0)
            
            if snapshot['ask_volumes'] and len(snapshot['ask_volumes']) > 1:
                ask_quantity_2.append(snapshot['ask_volumes'][1])
            else:
                ask_quantity_2.append(0)
            
            if snapshot['ask_volumes'] and len(snapshot['ask_volumes']) > 2:
                ask_quantity_3.append(snapshot['ask_volumes'][2])
            else:
                ask_quantity_3.append(0)
        
        # 转换为numpy数组
        bid_quantity_1 = np.array(bid_quantity_1, dtype=float)
        bid_quantity_2 = np.array(bid_quantity_2, dtype=float)
        bid_quantity_3 = np.array(bid_quantity_3, dtype=float)
        ask_quantity_1 = np.array(ask_quantity_1, dtype=float)
        ask_quantity_2 = np.array(ask_quantity_2, dtype=float)
        ask_quantity_3 = np.array(ask_quantity_3, dtype=float)
        
        # 处理NaN值
        for arr in [bid_quantity_1, bid_quantity_2, bid_quantity_3, 
                    ask_quantity_1, ask_quantity_2, ask_quantity_3]:
            arr[np.isnan(arr)] = 0
        
        # 计算17种权重组合的深度特征
        depth_features = {}
        for weight_name, w1, w2, w3 in self.WEIGHT_COMBINATIONS:
            W_AB, W_A_B = self.weight_percentage(
                w1, w2, w3,
                ask_quantity_1, ask_quantity_2, ask_quantity_3,
                bid_quantity_1, bid_quantity_2, bid_quantity_3
            )
            
            depth_features[f'W_AB_{weight_name}'] = W_AB
            depth_features[f'W_A_B_{weight_name}'] = W_A_B
        
        logger.info(f"Depth features extracted: {len(depth_features)} features")
        return depth_features
    
    def extract_all_features(self, snapshots: List[Dict]) -> Dict[str, np.ndarray]:
        """
        提取所有特征（30个价格特征 + 34个深度特征）
        
        Args:
            snapshots: 订单簿快照列表
        
        Returns:
            包含所有64个特征的字典
        """
        logger.info(f"Starting feature extraction for {len(snapshots)} snapshots...")
        
        # 提取价格特征
        price_features = self.extract_price_features(snapshots)
        
        # 提取深度特征
        depth_features = self.extract_depth_features(snapshots)
        
        # 合并所有特征
        all_features = {**price_features, **depth_features}
        
        logger.info(f"Feature extraction completed: {len(all_features)} features total")
        return all_features
