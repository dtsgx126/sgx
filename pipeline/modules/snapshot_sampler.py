"""
事件驱动快照采样器模块

功能: 在事件流处理过程中基于时间触发快照采集
特性:
- 支持动态N档订单簿深度配置
- 事件驱动采样(每秒触发)
- 前向填充处理事件稀疏时段
- 北京时间支持(UTC+8)
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from collections import defaultdict


class SnapshotSampler:
    """事件驱动快照采样器"""
    
    def __init__(
        self,
        orderbook_depth: int = 3,
        sampling_interval: int = 1,
        data_start_time: str = "09:00:00",
        feature_start_time: str = "09:45:00",
        feature_end_time: str = "14:55:00",
        timezone: str = "Asia/Shanghai"
    ):
        """
        初始化采样器
        
        Args:
            orderbook_depth: 订单簿深度档数N
            sampling_interval: 采样间隔(秒)
            data_start_time: 数据采集起始时间
            feature_start_time: 特征计算起始时间
            feature_end_time: 特征计算结束时间
            timezone: 时区
        """
        self.orderbook_depth = orderbook_depth
        self.sampling_interval = sampling_interval
        self.data_start_time = data_start_time
        self.feature_start_time = feature_start_time
        self.feature_end_time = feature_end_time
        self.timezone = timezone
        
        # 存储结构
        self.snapshot_record = self._init_snapshot_record()
        self.current_snapshot = None
        self.next_sample_time = None
        self.trade_date = None
        
        # 统计信息
        self.stats = {
            'total_events': 0,
            'total_snapshots': 0,
            'forward_fill_count': 0,
            'event_time_intervals': []
        }
        
    def _init_snapshot_record(self) -> Dict[str, List]:
        """初始化快照记录结构"""
        record = {'timestamp': []}
        
        # 动态创建N档的列
        for i in range(1, self.orderbook_depth + 1):
            record[f'bid_price_{i}'] = []
            record[f'bid_quantity_{i}'] = []
            record[f'ask_price_{i}'] = []
            record[f'ask_quantity_{i}'] = []
            
        return record
    
    def initialize(self, trade_date: datetime.date):
        """
        初始化采样器状态
        
        Args:
            trade_date: 交易日期
        """
        self.trade_date = trade_date
        
        # 解析时间
        hour, minute, second = map(int, self.data_start_time.split(':'))
        self.next_sample_time = datetime.combine(
            trade_date,
            datetime.min.time().replace(hour=hour, minute=minute, second=second)
        )
        
        # 解析特征计算时间范围
        hour, minute, second = map(int, self.feature_start_time.split(':'))
        self.feature_start_dt = datetime.combine(
            trade_date,
            datetime.min.time().replace(hour=hour, minute=minute, second=second)
        )
        
        hour, minute, second = map(int, self.feature_end_time.split(':'))
        self.feature_end_dt = datetime.combine(
            trade_date,
            datetime.min.time().replace(hour=hour, minute=minute, second=second)
        )
        
        # 重置记录
        self.snapshot_record = self._init_snapshot_record()
        self.current_snapshot = None
        self.stats = {
            'total_events': 0,
            'total_snapshots': 0,
            'forward_fill_count': 0,
            'event_time_intervals': [],
            'last_event_time': None
        }
    
    def process_event(self, event_time: datetime, order_book_snapshot: Dict) -> None:
        """
        处理单个事件并判断是否触发采样
        
        Args:
            event_time: 事件时间戳(datetime对象,北京时间)
            order_book_snapshot: 订单簿快照字典,包含bid_price, bid_volume, ask_price, ask_volume
        """
        self.stats['total_events'] += 1
        
        # 记录事件时间间隔
        if self.stats['last_event_time'] is not None:
            interval = (event_time - self.stats['last_event_time']).total_seconds()
            self.stats['event_time_intervals'].append(interval)
        self.stats['last_event_time'] = event_time
        
        # 检查是否跨越采样点
        while event_time >= self.next_sample_time:
            # 如果有当前快照,记录到结果
            if self.current_snapshot is not None:
                self._record_snapshot(self.next_sample_time, self.current_snapshot)
            else:
                # 第一个采样点但还没有快照,跳过
                pass
            
            # 移动到下一个采样点
            self.next_sample_time += timedelta(seconds=self.sampling_interval)
            
            # 检查是否超过结束时间
            if self.next_sample_time > self.feature_end_dt:
                break
        
        # 更新当前快照
        self.current_snapshot = self._extract_snapshot(order_book_snapshot)
    
    def _extract_snapshot(self, order_book_snapshot: Dict) -> Dict:
        """
        从订单簿快照中提取前N档数据
        
        Args:
            order_book_snapshot: 订单簿快照(千档数据)
            
        Returns:
            提取的N档快照
        """
        snapshot = {}
        
        # 提取bid和ask数据
        bid_prices = order_book_snapshot.get('bid_price', [])
        bid_volumes = order_book_snapshot.get('bid_volume', [])
        ask_prices = order_book_snapshot.get('ask_price', [])
        ask_volumes = order_book_snapshot.get('ask_volume', [])
        
        # 提取前N档,不足则填0
        for i in range(self.orderbook_depth):
            snapshot[f'bid_price_{i+1}'] = bid_prices[i] if i < len(bid_prices) else 0.0
            snapshot[f'bid_quantity_{i+1}'] = bid_volumes[i] if i < len(bid_volumes) else 0.0
            snapshot[f'ask_price_{i+1}'] = ask_prices[i] if i < len(ask_prices) else 0.0
            snapshot[f'ask_quantity_{i+1}'] = ask_volumes[i] if i < len(ask_volumes) else 0.0
        
        return snapshot
    
    def _record_snapshot(self, timestamp: datetime, snapshot: Dict) -> None:
        """
        记录快照到存储结构
        
        Args:
            timestamp: 时间戳
            snapshot: 快照数据
        """
        # 记录时间戳
        self.snapshot_record['timestamp'].append(timestamp.strftime('%Y-%m-%d %H:%M:%S'))
        
        # 记录各档数据
        for key in snapshot:
            self.snapshot_record[key].append(snapshot[key])
        
        self.stats['total_snapshots'] += 1
    
    def finalize(self) -> None:
        """
        完成采样,填充最后的快照到结束时间
        """
        if self.current_snapshot is None:
            return
        
        # 填充剩余的采样点
        while self.next_sample_time <= self.feature_end_dt:
            self._record_snapshot(self.next_sample_time, self.current_snapshot)
            self.stats['forward_fill_count'] += 1
            self.next_sample_time += timedelta(seconds=self.sampling_interval)
    
    def get_dataframe(self, filter_feature_range: bool = True) -> pd.DataFrame:
        """
        将快照记录转换为DataFrame
        
        Args:
            filter_feature_range: 是否筛选特征计算区间的数据
            
        Returns:
            快照DataFrame
        """
        df = pd.DataFrame(self.snapshot_record)
        
        if df.empty:
            return df
        
        # 转换时间戳为datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 筛选特征计算区间
        if filter_feature_range:
            df = df[
                (df['timestamp'] >= self.feature_start_dt) &
                (df['timestamp'] <= self.feature_end_dt)
            ].reset_index(drop=True)
        
        return df
    
    def get_statistics(self) -> Dict:
        """获取采样统计信息"""
        stats = self.stats.copy()
        
        # 计算时间间隔统计
        if stats['event_time_intervals']:
            intervals = np.array(stats['event_time_intervals'])
            stats['event_interval_mean'] = float(np.mean(intervals))
            stats['event_interval_std'] = float(np.std(intervals))
            stats['event_interval_min'] = float(np.min(intervals))
            stats['event_interval_max'] = float(np.max(intervals))
        
        # 计算前向填充比例
        if stats['total_snapshots'] > 0:
            stats['forward_fill_ratio'] = stats['forward_fill_count'] / stats['total_snapshots']
        
        return stats
    
    def save_to_csv(self, filepath: str, filter_feature_range: bool = True) -> None:
        """
        保存快照到CSV文件
        
        Args:
            filepath: 文件路径
            filter_feature_range: 是否筛选特征计算区间
        """
        df = self.get_dataframe(filter_feature_range=filter_feature_range)
        df.to_csv(filepath, index=False)
        print(f"快照数据已保存到: {filepath}")
        print(f"总快照数: {len(df)}")
