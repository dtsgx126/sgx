"""
增强特征提取器 (EnhancedFeatureExtractor)

从采样后的订单簿快照中提取48维特征:
- 40维订单簿深度特征 (10档买卖价格和挂单量)
- 8维事件统计特征 (主动交易和撤单统计)
"""

import logging
import numpy as np
from datetime import timedelta
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class EnhancedFeatureExtractor:
    """增强特征提取器"""
    
    # 特征列名定义
    DEPTH_FEATURES = (
        [f'bid_price_{i}' for i in range(1, 11)] +
        [f'ask_price_{i}' for i in range(1, 11)] +
        [f'bid_volume_{i}' for i in range(1, 11)] +
        [f'ask_volume_{i}' for i in range(1, 11)]
    )
    
    EVENT_FEATURES = [
        'active_buy_volume', 'active_buy_amount',
        'active_sell_volume', 'active_sell_amount',
        'cancel_buy_volume', 'cancel_buy_amount',
        'cancel_sell_volume', 'cancel_sell_amount'
    ]
    
    ALL_FEATURES = DEPTH_FEATURES + EVENT_FEATURES
    
    def __init__(self, event_window_ms: int = 1000, orderbook_depth: int = 10):
        """
        初始化增强特征提取器
        
        Args:
            event_window_ms: 事件统计窗口(毫秒),默认1000
            orderbook_depth: 订单簿深度档位,默认10
        """
        self.event_window_ms = event_window_ms
        self.orderbook_depth = orderbook_depth
        logger.info(f"EnhancedFeatureExtractor初始化: event_window={event_window_ms}ms, "
                   f"depth={orderbook_depth}")
    
    def extract(self, sampled_snapshots: List[Dict],
                global_event_stream: List[Tuple],
                order_price_map: Dict[int, float]) -> np.ndarray:
        """
        提取特征矩阵
        
        Args:
            sampled_snapshots: 采样后的快照列表
            global_event_stream: 全局事件流 [(timestamp, event_dict), ...]
            order_price_map: 订单价格映射表 {order_id: price}
        
        Returns:
            features_matrix: numpy数组,形状为(N, 48)
        """
        if not sampled_snapshots:
            logger.warning("快照列表为空,无法提取特征")
            return np.array([]).reshape(0, 48)
        
        logger.info(f"开始提取特征: 采样快照数={len(sampled_snapshots)}, "
                   f"事件流大小={len(global_event_stream)}")
        
        # 初始化特征矩阵
        n_samples = len(sampled_snapshots)
        features_matrix = np.zeros((n_samples, 48), dtype=float)
        
        # 为每个采样快照提取特征
        for idx, snapshot in enumerate(sampled_snapshots):
            # 提取订单簿深度特征 (40维)
            depth_features = self._extract_depth_features(snapshot)
            
            # 提取事件统计特征 (8维)
            event_features = self._extract_event_features(
                snapshot, global_event_stream, order_price_map
            )
            
            # 合并特征
            features_matrix[idx, :40] = depth_features
            features_matrix[idx, 40:] = event_features
            
            # 每1000个快照打印一次进度
            if (idx + 1) % 1000 == 0:
                logger.info(f"已提取特征 {idx + 1}/{n_samples}")
        
        logger.info(f"特征提取完成: 特征矩阵形状={features_matrix.shape}")
        
        return features_matrix
    
    def _extract_depth_features(self, snapshot: Dict) -> np.ndarray:
        """
        提取订单簿深度特征
        
        特征顺序:
        - bid_price_1 ~ bid_price_10 (10个)
        - ask_price_1 ~ ask_price_10 (10个)
        - bid_volume_1 ~ bid_volume_10 (10个)
        - ask_volume_1 ~ ask_volume_10 (10个)
        
        Args:
            snapshot: 订单簿快照
        
        Returns:
            depth_features: numpy数组,长度为40
        """
        features = np.zeros(40, dtype=float)
        
        # 提取买盘价格 (0-9)
        bid_prices = snapshot.get('bid_prices', [])
        for i in range(self.orderbook_depth):
            if i < len(bid_prices):
                features[i] = bid_prices[i]
            else:
                features[i] = 0.0
        
        # 提取卖盘价格 (10-19)
        ask_prices = snapshot.get('ask_prices', [])
        for i in range(self.orderbook_depth):
            if i < len(ask_prices):
                features[10 + i] = ask_prices[i]
            else:
                features[10 + i] = 0.0
        
        # 提取买盘挂单量 (20-29)
        bid_volumes = snapshot.get('bid_volumes', [])
        for i in range(self.orderbook_depth):
            if i < len(bid_volumes):
                features[20 + i] = bid_volumes[i]
            else:
                features[20 + i] = 0.0
        
        # 提取卖盘挂单量 (30-39)
        ask_volumes = snapshot.get('ask_volumes', [])
        for i in range(self.orderbook_depth):
            if i < len(ask_volumes):
                features[30 + i] = ask_volumes[i]
            else:
                features[30 + i] = 0.0
        
        return features
    
    def _extract_event_features(self, snapshot: Dict,
                                global_event_stream: List[Tuple],
                                order_price_map: Dict[int, float]) -> np.ndarray:
        """
        提取事件统计特征
        
        特征顺序:
        - active_buy_volume: 主动买单总量
        - active_buy_amount: 主动买单成交额
        - active_sell_volume: 主动卖单总量
        - active_sell_amount: 主动卖单成交额
        - cancel_buy_volume: 撤买单总量
        - cancel_buy_amount: 撤买单价值
        - cancel_sell_volume: 撤卖单总量
        - cancel_sell_amount: 撤卖单价值
        
        Args:
            snapshot: 当前采样快照
            global_event_stream: 全局事件流
            order_price_map: 订单价格映射表
        
        Returns:
            event_features: numpy数组,长度为8
        """
        features = np.zeros(8, dtype=float)
        
        # 获取当前时间和窗口起始时间
        current_time = snapshot['timestamp']
        if current_time is None:
            return features
        
        window_start = current_time - timedelta(milliseconds=self.event_window_ms)
        
        # 筛选时间窗口内的事件
        window_events = [
            event for ts, event in global_event_stream
            if window_start <= ts <= current_time
        ]
        
        # 统计主动交易
        active_buy_vol = 0.0
        active_buy_amt = 0.0
        active_sell_vol = 0.0
        active_sell_amt = 0.0
        
        # 统计撤单
        cancel_buy_vol = 0.0
        cancel_buy_amt = 0.0
        cancel_sell_vol = 0.0
        cancel_sell_amt = 0.0
        
        for event in window_events:
            event_type = event.get('event_type')
            
            if event_type == 'trade':
                # 成交事件: 通过订单号大小判断主动方向
                buy_order_id = event.get('buy_order_id', 0)
                sell_order_id = event.get('sell_order_id', 0)
                trade_price = event.get('trade_price', 0.0)
                trade_volume = event.get('trade_volume', 0.0)
                
                if buy_order_id > sell_order_id:
                    # 主动买入
                    active_buy_vol += trade_volume
                    active_buy_amt += trade_price * trade_volume
                else:
                    # 主动卖出
                    active_sell_vol += trade_volume
                    active_sell_amt += trade_price * trade_volume
            
            elif event_type == 'cancel':
                # 撤单事件
                side = event.get('side', '')
                
                # 获取撤单量
                if 'volume' in event:
                    cancel_volume = event['volume']
                elif 'cancel_volume' in event:
                    cancel_volume = event['cancel_volume']
                else:
                    cancel_volume = 0.0
                
                # 获取价格
                if 'price' in event:
                    price = event['price']
                elif 'order_id' in event:
                    order_id = event['order_id']
                    price = order_price_map.get(order_id, 0.0)
                elif 'buy_order_id' in event:
                    order_id = event['buy_order_id']
                    price = order_price_map.get(order_id, 0.0)
                elif 'sell_order_id' in event:
                    order_id = event['sell_order_id']
                    price = order_price_map.get(order_id, 0.0)
                else:
                    price = 0.0
                
                # 根据方向累计
                if side == 'buy':
                    cancel_buy_vol += cancel_volume
                    if price > 0:
                        cancel_buy_amt += price * cancel_volume
                elif side == 'sell':
                    cancel_sell_vol += cancel_volume
                    if price > 0:
                        cancel_sell_amt += price * cancel_volume
        
        # 填充特征
        features[0] = active_buy_vol
        features[1] = active_buy_amt
        features[2] = active_sell_vol
        features[3] = active_sell_amt
        features[4] = cancel_buy_vol
        features[5] = cancel_buy_amt
        features[6] = cancel_sell_vol
        features[7] = cancel_sell_amt
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """获取特征名称列表"""
        return self.ALL_FEATURES
