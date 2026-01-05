"""
时间采样器 (TimeSampler)

负责从筛选后的订单簿快照序列中,按固定时间间隔进行采样
"""

import logging
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class TimeSampler:
    """时间采样器"""
    
    def __init__(self, interval_ms: int = 1000):
        """
        初始化时间采样器
        
        Args:
            interval_ms: 采样间隔(毫秒),默认1000
        """
        self.interval_ms = interval_ms
        logger.info(f"TimeSampler初始化: interval={interval_ms}ms")
    
    def sample(self, snapshots: List[Dict]) -> Tuple[List[Dict], List[int]]:
        """
        对快照序列进行时间间隔采样
        
        采样策略:
        - 时间基准: 以第一个快照的时间戳作为起始时间t0
        - 采样时刻: t0 + k*N (k=0,1,2,...)
        - 快照选择: 选择时间戳最接近采样时刻且不超过该时刻的快照
        
        Args:
            snapshots: 快照列表,每个快照包含timestamp字段
        
        Returns:
            (sampled_snapshots, sample_indices)
            - sampled_snapshots: 采样后的快照列表
            - sample_indices: 采样快照在原序列中的索引列表
        """
        if not snapshots:
            logger.warning("快照列表为空,无法采样")
            return [], []
        
        logger.info(f"开始采样: 原始快照数={len(snapshots)}, 采样间隔={self.interval_ms}ms")
        
        # 获取起始时间
        t0 = snapshots[0]['timestamp']
        if t0 is None:
            logger.error("第一个快照的timestamp为None")
            return [], []
        
        # 采样结果
        sampled_snapshots = []
        sample_indices = []
        
        # 当前采样点索引
        k = 0
        # 当前遍历位置
        current_index = 0
        
        while current_index < len(snapshots):
            # 计算采样时刻
            target_time = t0 + timedelta(milliseconds=k * self.interval_ms)
            
            # 查找最接近且不超过target_time的快照
            best_snapshot = None
            best_index = -1
            
            # 从current_index开始向后查找
            for i in range(current_index, len(snapshots)):
                snapshot_time = snapshots[i]['timestamp']
                
                if snapshot_time is None:
                    continue
                
                # 如果快照时间不超过目标时间,记录为候选
                if snapshot_time <= target_time:
                    best_snapshot = snapshots[i]
                    best_index = i
                else:
                    # 超过目标时间,停止查找
                    break
            
            # 如果找到了合适的快照
            if best_snapshot is not None:
                sampled_snapshots.append(best_snapshot)
                sample_indices.append(best_index)
                current_index = best_index + 1
            
            # 移动到下一个采样点
            k += 1
            
            # 如果current_index已经到末尾,退出
            if current_index >= len(snapshots):
                break
        
        logger.info(f"采样完成: 采样后快照数={len(sampled_snapshots)}, "
                   f"采样率={len(sampled_snapshots)/len(snapshots)*100:.2f}%")
        
        return sampled_snapshots, sample_indices
    
    def get_sampling_info(self, snapshots: List[Dict], 
                         sampled_snapshots: List[Dict]) -> Dict:
        """
        获取采样统计信息
        
        Args:
            snapshots: 原始快照列表
            sampled_snapshots: 采样后的快照列表
        
        Returns:
            统计信息字典
        """
        if not snapshots or not sampled_snapshots:
            return {
                'original_count': len(snapshots),
                'sampled_count': len(sampled_snapshots),
                'sampling_rate': 0.0,
                'time_span_seconds': 0.0,
                'actual_mean_interval_ms': 0.0
            }
        
        # 计算时间跨度
        time_span = (snapshots[-1]['timestamp'] - snapshots[0]['timestamp']).total_seconds()
        
        # 计算实际平均采样间隔
        if len(sampled_snapshots) > 1:
            total_interval = (sampled_snapshots[-1]['timestamp'] - 
                            sampled_snapshots[0]['timestamp']).total_seconds() * 1000
            actual_mean_interval_ms = total_interval / (len(sampled_snapshots) - 1)
        else:
            actual_mean_interval_ms = 0.0
        
        return {
            'original_count': len(snapshots),
            'sampled_count': len(sampled_snapshots),
            'sampling_rate': len(sampled_snapshots) / len(snapshots),
            'time_span_seconds': time_span,
            'expected_interval_ms': self.interval_ms,
            'actual_mean_interval_ms': actual_mean_interval_ms,
            'interval_deviation_pct': abs(actual_mean_interval_ms - self.interval_ms) / self.interval_ms * 100
                if self.interval_ms > 0 else 0.0
        }
