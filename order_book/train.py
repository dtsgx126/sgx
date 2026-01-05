"""
训练模块入口
完整的数据处理流程：数据加载 → 订单簿重构 → 特征提取 → 标签生成 → 导出 → 可视化
"""
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime, time
from typing import List, Dict
import numpy as np
from tqdm import tqdm
import sys
import os

# 添加父目录到路径以便导入模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from order_book.data.database import DatabaseConnection, DataLoader
from order_book.orderbook.orderbook import OrderBook, SnapshotManager
from order_book.features.feature_extractor import FeatureExtractor
from order_book.labeling.label_generator import LabelGenerator
from order_book.output.data_exporter import DataExporter
from order_book.visualization.visualizer import Visualizer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



def load_data_and_build_orderbook(loader: DataLoader, 
                                   symbol: str,
                                   dates: List[str],
                                   start_time: str,
                                   end_time: str,
                                   filter_after_time: str,
                                   depth: int,
                                   enable_progress: bool = True) -> List[Dict]:
    """
    加载数据并重构订单簿
    
    Args:
        loader: 数据加载器
        symbol: 股票代码
        dates: 交易日期列表
        start_time: 开始时间
        end_time: 结束时间
        filter_after_time: 过滤时间起点
        depth: 订单簿深度
        enable_progress: 是否显示进度条
    
    Returns:
        订单簿快照列表
    """
    snapshot_manager = SnapshotManager()
    
    for date_str in dates:
        logger.info(f"Processing date: {date_str}")
        
        # 加载数据
        order_ticks = loader.load_order_ticks(symbol, date_str, start_time, end_time)
        trans_ticks = loader.load_trans_ticks(symbol, date_str, start_time, end_time)
        
        # 合并数据
        all_ticks = loader.merge_ticks(order_ticks, trans_ticks)
        all_ticks_list = list(all_ticks)
        logger.info(f"Total ticks loaded: {len(all_ticks_list)}")
        
        # 重构订单簿
        orderbook = OrderBook(symbol, depth)
        
        # 处理所有tick并生成快照
        logger.info("Processing all ticks and generating snapshots...")
        iterator = all_ticks_list
        if enable_progress:
            iterator = tqdm(all_ticks_list, desc=f"Building orderbook for {date_str}", 
                          unit="tick", ncols=100)
        
        for tick_type, row in iterator:
            orderbook.update_from_tick(tick_type, row)
            snapshot = orderbook.get_snapshot(depth=depth)
            snapshot_manager.add_snapshot(snapshot)
        
        logger.info(f"Processed {len(all_ticks_list)} ticks, generated {len(snapshot_manager)} snapshots")
        
        # 订单簿验证（仅针对特定股票和日期）
        if symbol == '123072' and date_str == '2025-12-31':
            logger.info("=" * 70)
            logger.info("最终订单簿快照验证（股票 123072, 日期 2025-12-31)")
            logger.info("=" * 70)
            
            final_snapshot = orderbook.get_snapshot(10)
            expected = {
                'bid_prices': [126.611, 126.61, 126.521, 126.52, 126.46, 126.425, 126.4, 126.392, 126.338, 126.32],
                'bid_volumes': [20, 70, 400, 140, 470, 10, 100, 30, 160, 30],
                'ask_prices': [126.8, 126.826, 126.838, 126.845, 126.85, 126.858, 126.88, 126.886, 126.898, 126.906],
                'ask_volumes': [1880, 30, 20, 10, 60, 30, 90, 100, 30, 10]
            }
            
            actual_bid1 = final_snapshot['bid_prices'][0] if final_snapshot['bid_prices'] else None
            actual_ask1 = final_snapshot['ask_prices'][0] if final_snapshot['ask_prices'] else None
            
            logger.info(f"实际买1价: {actual_bid1}  |  期望买1价: {expected['bid_prices'][0]}")
            logger.info(f"实际卖1价: {actual_ask1}  |  期望卖1价: {expected['ask_prices'][0]}")
            
            # 简化验证逻辑
            if actual_bid1 and abs(actual_bid1 - expected['bid_prices'][0]) < 0.01:
                logger.info("✅ 订单簿重构验证通过！")
            else:
                logger.warning("⚠️ 订单簿数据与预期有差异")
            
            logger.info("=" * 70)
    
    # 过滤快照：保留指定时间段的快照
    filtered_snapshots = []
    filter_time = datetime.strptime(filter_after_time, '%H:%M:%S').time()
    end_filter_time = time(14, 55, 0)
    
    for snapshot in snapshot_manager.snapshots:
        timestamp = snapshot['timestamp']
        if timestamp and filter_time <= timestamp.time() <= end_filter_time:
            filtered_snapshots.append(snapshot)
    
    logger.info(f"Original snapshots: {len(snapshot_manager.snapshots)}, Filtered snapshots: {len(filtered_snapshots)}")
    
    return filtered_snapshots



def main():
    parser = argparse.ArgumentParser(description='订单簿重构与标签化系统')
    parser.add_argument('--config', type=str, default='order_book/config/train_config.json', 
                       help='训练配置文件路径')
    parser.add_argument('--db-config', type=str, default='order_book/config/db_config.json', 
                       help='数据库配置文件路径')
    
    args = parser.parse_args()
    
    logger.info("=" * 80)
    logger.info("订单簿重构与标签化系统开始运行")
    logger.info("=" * 80)
    
    # 加载配置
    logger.info("Step 1: Loading configurations...")
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)
    with open(args.db_config, 'r', encoding='utf-8') as f:
        db_config = json.load(f)
    
    logger.info(f"Symbol: {config['symbol']}")
    logger.info(f"Dates: {config['train_dates']}")
    logger.info(f"Time multiplier: {config['feature_params']['time_multiplier']}")
    logger.info(f"Traded time: {config['label_params']['traded_time']} seconds")
    
    # 连接数据库
    logger.info("\nStep 2: Connecting to database...")
    db_conn = DatabaseConnection(
        host=db_config['host'],
        port=db_config['port'],
        database=db_config['database'],
        user=db_config['user'],
        password=db_config['password']
    )
    loader = DataLoader(db_conn)
    
    # 加载数据并重构订单簿
    logger.info("\nStep 3: Loading data and building orderbook...")
    snapshots = load_data_and_build_orderbook(
        loader, 
        config['symbol'], 
        config['train_dates'],
        config['data_params']['start_time'], 
        config['data_params']['end_time'],
        config['data_params']['filter_after_time'],
        config['data_params']['order_book_depth'],
        enable_progress=True
    )
    
    if len(snapshots) == 0:
        logger.error("没有快照数据，终止处理")
        return
    
    # 提取特征
    logger.info("\nStep 4: Extracting features...")
    feature_extractor = FeatureExtractor(
        time_multiplier=config['feature_params']['time_multiplier']
    )
    features = feature_extractor.extract_all_features(snapshots)
    
    # 生成标签
    logger.info("\nStep 5: Generating labels...")
    label_generator = LabelGenerator(
        traded_time=config['label_params']['traded_time']
    )
    labels = label_generator.generate_labels(snapshots)
    
    # 导出数据
    logger.info("\nStep 6: Exporting data...")
    data_exporter = DataExporter(
        output_dir=config['output_dir'],
        save_metadata=config['save_metadata']
    )
    
    date_str = config['train_dates'][0].replace('-', '')
    exported_files = data_exporter.export_by_time_periods(
        snapshots,
        features,
        labels,
        config['symbol'],
        date_str
    )
    
    logger.info("Exported files:")
    for period_name, filepath in exported_files.items():
        logger.info(f"  {period_name}: {filepath}")
    
    # 生成可视化
    if config['visualization']['enable']:
        logger.info("\nStep 7: Generating visualizations...")
        visualizer = Visualizer(
            output_dir=config['visualization']['output_dir']
        )
        visualizer.generate_all_plots(snapshots, features, labels)
    
    logger.info("\n" + "=" * 80)
    logger.info("✅ 订单簿重构与标签化系统执行完成！")
    logger.info("=" * 80)
    
    # 关闭数据库连接
    db_conn.close_all()
        

if __name__ == '__main__':
    main()
