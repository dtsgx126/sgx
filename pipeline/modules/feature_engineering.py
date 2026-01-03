"""
特征工程模块

功能: 计算rise_ratio和depth加权特征
特性:
- 30个回溯窗口的价格涨跌幅特征(6-20.5分钟)
- 支持动态N档的深度加权特征
- 17组预定义权重配置(3档)
- 支持自定义权重配置策略
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class FeatureEngineer:
    """特征工程器"""
    
    def __init__(self, orderbook_depth: int = 3):
        """
        初始化特征工程器
        
        Args:
            orderbook_depth: 订单簿深度档数N
        """
        self.orderbook_depth = orderbook_depth
        
        # 30个回溯窗口(秒): 6分钟到20.5分钟,间隔30秒
        self.rise_ratio_windows = [360 + i * 30 for i in range(30)]  # [360, 390, ..., 1230]
        
        # 根据档位生成权重配置
        self.weight_configs = self._generate_weight_configs()
    
    def _generate_weight_configs(self) -> List[Tuple[str, List[float]]]:
        """
        根据档位N生成权重配置
        
        Returns:
            权重配置列表 [(配置名, 权重向量), ...]
        """
        configs = []
        
        if self.orderbook_depth == 3:
            # 原项目的17组3档配置
            configs = [
                ('100', [100.0, 0.0, 0.0]),
                ('010', [0.0, 100.0, 0.0]),
                ('001', [0.0, 0.0, 100.0]),
                ('910', [90.0, 10.0, 0.0]),
                ('820', [80.0, 20.0, 0.0]),
                ('730', [70.0, 30.0, 0.0]),
                ('640', [60.0, 40.0, 0.0]),
                ('550', [50.0, 50.0, 0.0]),
                ('721', [70.0, 20.0, 10.0]),
                ('532', [50.0, 30.0, 20.0]),
                ('111', [1.0, 1.0, 1.0]),
                ('190', [10.0, 90.0, 0.0]),
                ('280', [20.0, 80.0, 0.0]),
                ('370', [30.0, 70.0, 0.0]),
                ('460', [40.0, 60.0, 0.0]),
                ('127', [10.0, 20.0, 70.0]),
                ('235', [20.0, 30.0, 50.0])
            ]
        else:
            # N档扩展配置策略
            N = self.orderbook_depth
            
            # 仅首档
            configs.append(('first_only', [100.0] + [0.0] * (N - 1)))
            
            # 等权N档
            configs.append(('uniform', [1.0] * N))
            
            # 线性递减
            linear_weights = [N - i for i in range(N)]
            configs.append(('linear_decay', linear_weights))
            
            # 指数递减
            expo_weights = [2 ** (N - 1 - i) for i in range(N)]
            configs.append(('exponential_decay', expo_weights))
            
            # 前3档均权
            if N >= 3:
                front3_weights = [100.0/3] * 3 + [0.0] * (N - 3)
                configs.append(('front3_uniform', front3_weights))
            
            # 前5档均权
            if N >= 5:
                front5_weights = [100.0/5] * 5 + [0.0] * (N - 5)
                configs.append(('front5_uniform', front5_weights))
        
        return configs
    
    def compute_rise_ratio(
        self,
        ask_price_1: np.ndarray,
        time_second_basic: np.ndarray,
        before_time: float
    ) -> np.ndarray:
        """
        计算价格涨跌幅特征
        
        Args:
            ask_price_1: 卖一价数组
            time_second_basic: 相对时间基准数组(秒)
            before_time: 回溯窗口(秒)
            
        Returns:
            涨跌幅数组
        """
        # 处理0值
        ask_price_clean = ask_price_1.copy()
        ask_price_clean[ask_price_clean == 0] = np.mean(ask_price_clean[ask_price_clean > 0])
        
        rise_ratio = np.zeros(len(ask_price_clean))
        
        # 找到before_time对应的索引位置
        if len(time_second_basic) == 0:
            return rise_ratio
        
        # 计算每个时刻的涨跌幅
        for i in range(len(ask_price_clean)):
            current_time = time_second_basic[i]
            target_time = current_time - before_time
            
            # 找到最接近target_time的索引
            if current_time < before_time:
                # 历史数据不足,使用最早数据
                hist_idx = 0
            else:
                # 使用二分查找或numpy.where
                hist_indices = np.where(time_second_basic <= target_time)[0]
                if len(hist_indices) > 0:
                    hist_idx = hist_indices[-1]
                else:
                    hist_idx = 0
            
            # 计算涨跌幅百分比
            if ask_price_clean[hist_idx] > 0:
                rise_ratio[i] = round(
                    (ask_price_clean[i] - ask_price_clean[hist_idx]) / ask_price_clean[hist_idx] * 100,
                    5
                )
        
        return rise_ratio
    
    def compute_depth_features(
        self,
        bid_quantities: List[np.ndarray],
        ask_quantities: List[np.ndarray],
        weight_vector: List[float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算深度加权特征
        
        Args:
            bid_quantities: N档买盘数量数组列表 [bid_qty_1, bid_qty_2, ..., bid_qty_N]
            ask_quantities: N档卖盘数量数组列表 [ask_qty_1, ask_qty_2, ..., ask_qty_N]
            weight_vector: 权重向量
            
        Returns:
            (W_AB, W_A_B) 除法比和差分比数组
        """
        # 计算加权深度
        Weight_Ask = np.zeros(len(ask_quantities[0]))
        Weight_Bid = np.zeros(len(bid_quantities[0]))
        
        for i in range(len(weight_vector)):
            if i < len(ask_quantities):
                Weight_Ask += weight_vector[i] * ask_quantities[i]
            if i < len(bid_quantities):
                Weight_Bid += weight_vector[i] * bid_quantities[i]
        
        # 除零保护
        W_AB = np.divide(
            Weight_Ask,
            Weight_Bid,
            out=np.ones_like(Weight_Ask),
            where=Weight_Bid != 0
        )
        
        # 差分比
        denominator = Weight_Ask + Weight_Bid
        W_A_B = np.divide(
            Weight_Ask - Weight_Bid,
            denominator,
            out=np.zeros_like(Weight_Ask),
            where=denominator != 0
        )
        
        return W_AB, W_A_B
    
    def extract_features(self, snapshot_df: pd.DataFrame) -> pd.DataFrame:
        """
        从快照DataFrame提取所有特征
        
        Args:
            snapshot_df: 快照DataFrame,包含timestamp和各档价格数量
            
        Returns:
            特征DataFrame,列0-29为rise_ratio特征,后续为depth特征
        """
        if snapshot_df.empty:
            return pd.DataFrame()
        
        # 提取时间基准数组(相对于第一个时间点的秒数)
        timestamps = pd.to_datetime(snapshot_df['timestamp'])
        first_time = timestamps.iloc[0]
        time_second_basic = (timestamps - first_time).dt.total_seconds().values
        
        # 提取价格和数量数组
        ask_price_1 = snapshot_df['ask_price_1'].values
        
        bid_quantities = []
        ask_quantities = []
        for i in range(1, self.orderbook_depth + 1):
            bid_quantities.append(snapshot_df[f'bid_quantity_{i}'].values)
            ask_quantities.append(snapshot_df[f'ask_quantity_{i}'].values)
        
        # 计算30维rise_ratio特征
        rise_features = {}
        for idx, window in enumerate(self.rise_ratio_windows, start=1):
            rise_ratio = self.compute_rise_ratio(ask_price_1, time_second_basic, window)
            rise_features[f'rise_ratio_{idx}'] = rise_ratio
        
        # 计算depth特征
        depth_features = {}
        for config_name, weight_vector in self.weight_configs:
            W_AB, W_A_B = self.compute_depth_features(
                bid_quantities,
                ask_quantities,
                weight_vector
            )
            depth_features[f'W_AB_{config_name}'] = W_AB
            depth_features[f'W_A_B_{config_name}'] = W_A_B
        
        # 组装特征DataFrame
        feature_df = pd.DataFrame(rise_features)
        depth_df = pd.DataFrame(depth_features)
        
        result_df = pd.concat([feature_df, depth_df], axis=1)
        
        return result_df
    
    def get_feature_names(self) -> List[str]:
        """获取所有特征名称"""
        feature_names = []
        
        # rise_ratio特征名
        for i in range(1, 31):
            feature_names.append(f'rise_ratio_{i}')
        
        # depth特征名
        for config_name, _ in self.weight_configs:
            feature_names.append(f'W_AB_{config_name}')
            feature_names.append(f'W_A_B_{config_name}')
        
        return feature_names
    
    def get_feature_dimensions(self) -> Dict[str, int]:
        """获取特征维度信息"""
        return {
            'rise_ratio_dims': 30,
            'depth_config_count': len(self.weight_configs),
            'depth_dims': len(self.weight_configs) * 2,
            'total_dims': 30 + len(self.weight_configs) * 2
        }
