"""
订单簿重构管理器 (OrderBookManager)

负责生成一天内所有tick的订单簿快照,并支持按时间段筛选快照子集
"""

import logging
from datetime import datetime, time, timedelta
from typing import List, Dict, Tuple, Optional
import sys
import os

# 添加父目录到路径以便导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import DatabaseConnection, DataLoader
from orderbook.orderbook import OrderBook

logger = logging.getLogger(__name__)


class OrderBookManager:
    """订单簿重构管理器"""
    
    # 预设时段定义
    PRESET_PERIODS = {
        'UP': ('09:00:00:000', '11:30:00:000'),    # 上午时段
        'DOWN': ('13:00:00:000', '15:00:00:000'),  # 下午时段
        'FULL': ('09:00:00:000', '15:00:00:000')   # 全天
    }
    
    def __init__(self, db_connection: DatabaseConnection, symbol: str, 
                 trade_date: str, start_time: str = "09:00:00:000",
                 end_time: str = "15:00:00:000", snapshot_depth: int = 10):
        """
        初始化订单簿重构管理器
        
        Args:
            db_connection: 数据库连接对象
            symbol: 证券代码
            trade_date: 交易日期 (格式: YYYY-MM-DD)
            start_time: 重构起始时间 (格式: HH:MM:SS:mmm)
            end_time: 重构结束时间 (格式: HH:MM:SS:mmm)
            snapshot_depth: 订单簿深度档位
        """
        self.db_connection = db_connection
        self.symbol = symbol
        self.trade_date = trade_date
        self.start_time = start_time
        self.end_time = end_time
        self.snapshot_depth = snapshot_depth
        
        # 存储所有快照
        self.all_snapshots: List[Dict] = []
        # 全局事件流
        self.global_event_stream: List[Tuple[datetime, Dict]] = []
        # 订单价格映射表
        self.order_price_map: Dict[int, float] = {}
        
        logger.info(f"OrderBookManager初始化: symbol={symbol}, date={trade_date}, "
                   f"time_range={start_time}~{end_time}, depth={snapshot_depth}")
    
    def reconstruct_full_day(self) -> None:
        """
        完整重构一天的订单簿快照
        
        执行流程:
        1. 加载order和trans数据
        2. 合并并按时间戳排序
        3. 逐tick重构订单簿
        4. 保存快照和事件流
        5. 构建订单价格映射表
        """
        logger.info("开始完整重构订单簿...")
        
        # 1. 加载数据
        data_loader = DataLoader(self.db_connection)
        
        # 转换时间格式为数据库查询格式
        db_start_time = self._convert_time_to_interval(self.start_time)
        db_end_time = self._convert_time_to_interval(self.end_time)
        
        logger.info(f"加载order数据: {db_start_time} ~ {db_end_time}")
        order_ticks = data_loader.load_order_ticks(
            self.symbol, self.trade_date, db_start_time, db_end_time
        )
        
        logger.info(f"加载trans数据: {db_start_time} ~ {db_end_time}")
        trans_ticks = data_loader.load_trans_ticks(
            self.symbol, self.trade_date, db_start_time, db_end_time
        )
        
        # 2. 合并数据
        logger.info(f"合并tick数据: order={len(order_ticks)}, trans={len(trans_ticks)}")
        merged_ticks = data_loader.merge_ticks(order_ticks, trans_ticks)
        
        # 3. 初始化OrderBook
        order_book = OrderBook(symbol=self.symbol, snapshot_depth=self.snapshot_depth)
        
        # 4. 逐tick重构
        logger.info(f"开始逐tick重构,总共{len(merged_ticks)}条tick...")
        
        for idx, (tick_type, row) in enumerate(merged_ticks):
            # 更新订单簿
            order_book.update_from_tick(tick_type, row)
            
            # 获取快照
            snapshot = order_book.get_snapshot(depth=self.snapshot_depth)
            
            # 确保快照有效
            if snapshot['timestamp'] is not None:
                # 保存快照
                self.all_snapshots.append(snapshot)
                
                # 收集事件到全局事件流
                for event in snapshot['order_events']:
                    self.global_event_stream.append((snapshot['timestamp'], event))
                    
                    # 如果是add事件,记录订单价格
                    if event.get('event_type') == 'add' and 'order_id' in event and 'price' in event:
                        self.order_price_map[event['order_id']] = event['price']
            
            # 每10000条tick打印一次进度
            if (idx + 1) % 10000 == 0:
                logger.info(f"已处理 {idx + 1}/{len(merged_ticks)} ticks, "
                           f"快照数: {len(self.all_snapshots)}")
        
        # 5. 按时间戳排序全局事件流
        self.global_event_stream.sort(key=lambda x: x[0])
        
        logger.info(f"订单簿重构完成: 快照数={len(self.all_snapshots)}, "
                   f"事件数={len(self.global_event_stream)}, "
                   f"订单价格映射={len(self.order_price_map)}")
    
    def filter_by_time_range(self, start_time: str, end_time: str) -> List[Dict]:
        """
        按精确时间范围筛选快照
        
        Args:
            start_time: 起始时间 (格式: HH:MM:SS:mmm, 如 "09:45:00:000")
            end_time: 结束时间 (格式: HH:MM:SS:mmm, 如 "14:55:00:000")
        
        Returns:
            筛选后的快照列表
        """
        if not self.all_snapshots:
            logger.warning("没有快照数据,请先调用reconstruct_full_day()")
            return []
        
        # 解析时间
        start_dt = self._parse_time_str(start_time)
        end_dt = self._parse_time_str(end_time)
        
        # 筛选快照: start_time <= timestamp < end_time
        filtered = []
        for snapshot in self.all_snapshots:
            ts = snapshot['timestamp']
            snapshot_time = ts.time()
            
            if start_dt <= snapshot_time < end_dt:
                filtered.append(snapshot)
        
        logger.info(f"时间范围筛选: {start_time}~{end_time}, "
                   f"筛选前={len(self.all_snapshots)}, 筛选后={len(filtered)}")
        
        return filtered
    
    def filter_by_period(self, period: str) -> List[Dict]:
        """
        按预设时段筛选快照
        
        Args:
            period: 预设时段 ('UP'上午, 'DOWN'下午, 'FULL'全天)
        
        Returns:
            筛选后的快照列表
        """
        if period not in self.PRESET_PERIODS:
            raise ValueError(f"无效的时段: {period}, 可选值: {list(self.PRESET_PERIODS.keys())}")
        
        start_time, end_time = self.PRESET_PERIODS[period]
        logger.info(f"使用预设时段: {period} ({start_time}~{end_time})")
        
        return self.filter_by_time_range(start_time, end_time)
    
    def get_all_snapshots(self) -> List[Dict]:
        """获取所有快照"""
        return self.all_snapshots
    
    def get_global_event_stream(self) -> List[Tuple[datetime, Dict]]:
        """获取全局事件流"""
        return self.global_event_stream
    
    def get_order_price_map(self) -> Dict[int, float]:
        """获取订单价格映射表"""
        return self.order_price_map
    
    def _convert_time_to_interval(self, time_str: str) -> str:
        """
        将HH:MM:SS:mmm格式转换为PostgreSQL interval格式
        
        Args:
            time_str: 时间字符串 (格式: HH:MM:SS:mmm)
        
        Returns:
            interval字符串 (格式: "HH hours MM minutes SS.mmm seconds")
        """
        parts = time_str.split(':')
        if len(parts) != 4:
            raise ValueError(f"时间格式错误: {time_str}, 应为 HH:MM:SS:mmm")
        
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2])
        milliseconds = int(parts[3])
        
        total_seconds = seconds + milliseconds / 1000.0
        
        return f"{hours} hours {minutes} minutes {total_seconds} seconds"
    
    def _parse_time_str(self, time_str: str) -> time:
        """
        解析时间字符串为time对象
        
        Args:
            time_str: 时间字符串 (格式: HH:MM:SS:mmm)
        
        Returns:
            time对象
        """
        parts = time_str.split(':')
        if len(parts) != 4:
            raise ValueError(f"时间格式错误: {time_str}, 应为 HH:MM:SS:mmm")
        
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2])
        milliseconds = int(parts[3])
        microseconds = milliseconds * 1000
        
        return time(hour=hours, minute=minutes, second=seconds, microsecond=microseconds)
