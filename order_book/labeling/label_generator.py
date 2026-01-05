"""
标签生成器 - 生成可交易性标签
完全按照开源项目的标签逻辑实现
"""
import numpy as np
import logging
from typing import List, Dict
from datetime import datetime, time

logger = logging.getLogger(__name__)


class LabelGenerator:
    """
    标签生成器类
    根据未来价格变化情况，为每个时刻生成可交易性标签（0或1）
    """
    
    def __init__(self, traded_time: int = 300):
        """
        初始化标签生成器
        
        Args:
            traded_time: 预测窗口（秒），默认300秒（5分钟）
        """
        self.traded_time = traded_time
        logger.info(f"LabelGenerator initialized with traded_time={traded_time} seconds")
    
    def generate_labels(self, snapshots: List[Dict]) -> np.ndarray:
        """
        生成可交易性标签
        
        标签定义：
        - 如果 bid_price_1[t] > min(ask_price_1[t : t+traded_time])
          则 label[t] = 1  # 可交易（存在套利机会）
        - 否则 label[t] = 0  # 不可交易
        
        Args:
            snapshots: 订单簿快照列表
        
        Returns:
            标签数组（0或1）
        """
        logger.info(f"Generating labels for {len(snapshots)} snapshots...")
        
        if len(snapshots) == 0:
            logger.warning("No snapshots provided for label generation")
            return np.array([])
        
        # 提取买一价和卖一价
        bid_prices_1 = []
        ask_prices_1 = []
        timestamps = []
        
        for snapshot in snapshots:
            # 买一价
            if snapshot['bid_prices'] and len(snapshot['bid_prices']) > 0:
                bid_prices_1.append(snapshot['bid_prices'][0])
            else:
                bid_prices_1.append(0.0)
            
            # 卖一价
            if snapshot['ask_prices'] and len(snapshot['ask_prices']) > 0:
                ask_prices_1.append(snapshot['ask_prices'][0])
            else:
                ask_prices_1.append(0.0)
            
            timestamps.append(snapshot['timestamp'])
        
        # 转换为numpy数组
        bid_price_1 = np.array(bid_prices_1)
        ask_price_1 = np.array(ask_prices_1)
        
        # 计算相对秒数
        if timestamps[0] is not None:
            first_time = timestamps[0]
            time_second_basic = np.array([
                (ts - first_time).total_seconds() if ts else 0.0 
                for ts in timestamps
            ])
        else:
            time_second_basic = np.arange(len(timestamps), dtype=float)
        
        # 生成标签
        labels = []
        
        # 判断是否临近收盘
        # 假设交易日到15:00结束，相对于第一个快照的时间
        max_time = time_second_basic[-1]
        closing_threshold = max_time - self.traded_time
        
        for i in range(len(snapshots)):
            current_time = time_second_basic[i]
            
            # 如果临近收盘（不足traded_time秒）
            if current_time >= closing_threshold:
                # 与收盘时的卖一价比较
                if bid_price_1[i] > ask_price_1[-1]:
                    labels.append(1)
                else:
                    labels.append(0)
            else:
                # 正常情况：找到未来traded_time秒内的最低卖一价
                future_time = current_time + self.traded_time
                
                # 找到未来traded_time秒内的索引
                future_indices = np.where(
                    (time_second_basic > current_time) & 
                    (time_second_basic <= future_time)
                )[0]
                
                if len(future_indices) > 0:
                    # 取未来窗口内的最低卖一价
                    min_future_ask = np.min(ask_price_1[future_indices])
                    
                    # 如果当前买一价高于未来最低卖一价，则可交易
                    if bid_price_1[i] > min_future_ask:
                        labels.append(1)
                    else:
                        labels.append(0)
                else:
                    # 如果没有未来数据，使用最后的卖一价
                    if bid_price_1[i] > ask_price_1[-1]:
                        labels.append(1)
                    else:
                        labels.append(0)
        
        labels = np.array(labels)
        
        # 统计标签分布
        label_0_count = np.sum(labels == 0)
        label_1_count = np.sum(labels == 1)
        label_1_ratio = label_1_count / len(labels) * 100 if len(labels) > 0 else 0
        
        logger.info(f"Label generation completed:")
        logger.info(f"  Total labels: {len(labels)}")
        logger.info(f"  Label 0: {label_0_count} ({100-label_1_ratio:.2f}%)")
        logger.info(f"  Label 1: {label_1_count} ({label_1_ratio:.2f}%)")
        
        # 检查标签平衡性
        if label_1_ratio < 10:
            logger.warning(f"Label 1 ratio is very low ({label_1_ratio:.2f}%). Consider decreasing traded_time.")
        elif label_1_ratio > 50:
            logger.warning(f"Label 1 ratio is very high ({label_1_ratio:.2f}%). Consider increasing traded_time.")
        
        return labels
    
    def generate_labels_by_time_periods(self, snapshots: List[Dict], 
                                         time_periods: List[tuple]) -> Dict[str, np.ndarray]:
        """
        按时间段生成标签
        
        Args:
            snapshots: 订单簿快照列表
            time_periods: 时间段列表，每个元素为 (period_name, start_time, end_time)
                         start_time 和 end_time 为 datetime.time 对象
        
        Returns:
            字典，键为时段名称，值为对应时段的标签数组
        """
        logger.info(f"Generating labels by time periods: {[p[0] for p in time_periods]}")
        
        labels_by_period = {}
        
        for period_name, start_time, end_time in time_periods:
            # 过滤该时段的快照
            period_snapshots = []
            for snapshot in snapshots:
                ts = snapshot['timestamp']
                if ts and start_time <= ts.time() <= end_time:
                    period_snapshots.append(snapshot)
            
            if len(period_snapshots) == 0:
                logger.warning(f"No snapshots found for period {period_name}")
                labels_by_period[period_name] = np.array([])
                continue
            
            # 生成该时段的标签
            labels = self.generate_labels(period_snapshots)
            labels_by_period[period_name] = labels
            
            logger.info(f"Period {period_name}: {len(labels)} labels generated")
        
        return labels_by_period
