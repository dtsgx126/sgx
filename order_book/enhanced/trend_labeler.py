"""
三分类标签生成器 (TrendLabelGenerator)

为每个采样时刻生成标签,标签反映未来N毫秒内的价格趋势
标签值: -1(下跌), 0(震荡), 1(上涨)
"""

import logging
import numpy as np
from datetime import timedelta
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class TrendLabelGenerator:
    """三分类标签生成器"""
    
    def __init__(self, future_window_ms: int = 1000, price_threshold: float = 1.002):
        """
        初始化标签生成器
        
        Args:
            future_window_ms: 未来窗口长度(毫秒),默认1000
            price_threshold: 价格涨跌阈值,默认1.002 (0.2%的价格变化)
        """
        self.future_window_ms = future_window_ms
        self.price_threshold = price_threshold
        logger.info(f"TrendLabelGenerator初始化: future_window={future_window_ms}ms, "
                   f"threshold={price_threshold}")
    
    def generate(self, sampled_snapshots: List[Dict],
                all_snapshots: List[Dict]) -> Tuple[np.ndarray, Dict]:
        """
        生成标签向量
        
        标签规则:
        - future_min_bid > threshold × current_bid  → 标签=1 (上涨)
        - current_bid > threshold × future_min_bid  → 标签=-1 (下跌)
        - 其他情况 → 标签=0 (震荡)
        
        Args:
            sampled_snapshots: 采样后的快照列表
            all_snapshots: 全部原始快照 (用于查找未来窗口)
        
        Returns:
            (labels, label_distribution)
            - labels: numpy数组,形状为(N,),元素为-1/0/1
            - label_distribution: 标签分布统计字典
        """
        if not sampled_snapshots:
            logger.warning("快照列表为空,无法生成标签")
            return np.array([]), {}
        
        logger.info(f"开始生成标签: 采样快照数={len(sampled_snapshots)}, "
                   f"原始快照数={len(all_snapshots)}")
        
        n_samples = len(sampled_snapshots)
        labels = np.zeros(n_samples, dtype=int)
        
        # 为每个采样快照生成标签
        for idx, snapshot in enumerate(sampled_snapshots):
            label = self._compute_label(snapshot, all_snapshots)
            labels[idx] = label
            
            # 每1000个快照打印一次进度
            if (idx + 1) % 1000 == 0:
                logger.info(f"已生成标签 {idx + 1}/{n_samples}")
        
        # 统计标签分布
        label_distribution = self._compute_distribution(labels)
        
        logger.info(f"标签生成完成: {label_distribution}")
        
        # 验证标签分布
        self._validate_distribution(label_distribution)
        
        return labels, label_distribution
    
    def _compute_label(self, snapshot: Dict, all_snapshots: List[Dict]) -> int:
        """
        为单个快照计算标签
        
        Args:
            snapshot: 当前采样快照
            all_snapshots: 全部原始快照
        
        Returns:
            标签值: -1/0/1
        """
        current_time = snapshot['timestamp']
        if current_time is None:
            return 0
        
        # 获取当前bid_price_1
        bid_prices = snapshot.get('bid_prices', [])
        if len(bid_prices) == 0:
            return 0
        
        current_bid = bid_prices[0]
        if current_bid <= 0:
            return 0
        
        # 确定未来窗口
        future_end = current_time + timedelta(milliseconds=self.future_window_ms)
        
        # 从all_snapshots中查找未来窗口内的快照
        future_bids = []
        for snap in all_snapshots:
            snap_time = snap.get('timestamp')
            if snap_time is None:
                continue
            
            # 窗口范围: [current_time, future_end]
            if current_time <= snap_time <= future_end:
                snap_bid_prices = snap.get('bid_prices', [])
                if len(snap_bid_prices) > 0 and snap_bid_prices[0] > 0:
                    future_bids.append(snap_bid_prices[0])
        
        # 如果没有未来数据,返回0
        if len(future_bids) == 0:
            return 0
        
        # 计算未来最小bid价格
        future_min_bid = min(future_bids)
        
        # 应用标签规则
        if future_min_bid > self.price_threshold * current_bid:
            # 未来价格显著上升
            return 1
        elif current_bid > self.price_threshold * future_min_bid:
            # 未来价格显著下降
            return -1
        else:
            # 价格变化不显著
            return 0
    
    def _compute_distribution(self, labels: np.ndarray) -> Dict:
        """
        计算标签分布统计
        
        Args:
            labels: 标签数组
        
        Returns:
            分布统计字典
        """
        total = len(labels)
        if total == 0:
            return {
                "-1": 0, "-1_pct": 0.0,
                "0": 0, "0_pct": 0.0,
                "1": 0, "1_pct": 0.0,
                "total": 0
            }
        
        count_down = np.sum(labels == -1)
        count_neutral = np.sum(labels == 0)
        count_up = np.sum(labels == 1)
        
        return {
            "-1": int(count_down),
            "-1_pct": float(count_down / total * 100),
            "0": int(count_neutral),
            "0_pct": float(count_neutral / total * 100),
            "1": int(count_up),
            "1_pct": float(count_up / total * 100),
            "total": total
        }
    
    def _validate_distribution(self, distribution: Dict) -> None:
        """
        验证标签分布合理性
        
        Args:
            distribution: 标签分布统计
        """
        down_pct = distribution["-1_pct"]
        neutral_pct = distribution["0_pct"]
        up_pct = distribution["1_pct"]
        
        # 检查是否有标签占比过低
        if down_pct < 5.0:
            logger.warning(f"下跌标签占比过低: {down_pct:.2f}%, 建议调整阈值或采样间隔")
        
        if up_pct < 5.0:
            logger.warning(f"上涨标签占比过低: {up_pct:.2f}%, 建议调整阈值或采样间隔")
        
        # 检查是否有标签占比过高
        if down_pct > 90.0:
            logger.error(f"下跌标签占比过高: {down_pct:.2f}%, 请检查数据质量")
        
        if neutral_pct > 90.0:
            logger.warning(f"震荡标签占比过高: {neutral_pct:.2f}%, 建议调整阈值")
        
        if up_pct > 90.0:
            logger.error(f"上涨标签占比过高: {up_pct:.2f}%, 请检查数据质量")
        
        # 检查上涨和下跌占比是否严重不平衡
        if down_pct > 0 and up_pct > 0:
            ratio = max(down_pct, up_pct) / min(down_pct, up_pct)
            if ratio > 3.0:
                logger.info(f"上涨和下跌标签占比相差较大(比例={ratio:.2f}), "
                           f"数据可能存在单边趋势")
