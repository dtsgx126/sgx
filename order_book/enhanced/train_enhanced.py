"""
主执行脚本 - 增强特征提取与标签生成

执行完整的流程:
1. 加载配置
2. 连接数据库
3. 完整重构订单簿(一天的数据)
4. 时间段筛选
5. 时间间隔采样
6. 增强特征提取
7. 三分类标签生成
8. 时序数据导出
9. 数据完整性验证
"""

import sys
import os
import json
import logging
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import DatabaseConnection, DataLoader
from enhanced.orderbook_manager import OrderBookManager
from enhanced.time_sampler import TimeSampler
from enhanced.enhanced_extractor import EnhancedFeatureExtractor
from enhanced.trend_labeler import TrendLabelGenerator
from enhanced.time_series_exporter import TimeSeriesExporter
from enhanced.data_validator import DataValidator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('train_enhanced.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = '../config/train_config.json') -> dict:
    """加载配置文件"""
    logger.info(f"加载配置文件: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    logger.info(f"配置加载完成: {json.dumps(config, indent=2, ensure_ascii=False)}")
    return config


def load_db_config(config_path: str = '../config/db_config.json') -> dict:
    """加载数据库配置"""
    logger.info(f"加载数据库配置: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        db_config = json.load(f)
    
    logger.info("数据库配置加载完成")
    return db_config


def main():
    """主执行函数"""
    logger.info("="*60)
    logger.info("增强特征提取与标签生成 - 开始执行")
    logger.info("="*60)
    
    start_time = datetime.now()
    
    try:
        # 1. 加载配置
        logger.info("\n[步骤1/9] 加载配置")
        config = load_config()
        db_config = load_db_config()
        
        # 提取配置参数
        symbol = config['symbol']
        train_dates = config['train_dates']
        data_params = config.get('data_params', {})
        time_period_filter = config.get('time_period_filter', {})
        enhanced_feature_params = config.get('enhanced_feature_params', {})
        trend_label_params = config.get('trend_label_params', {})
        validation_config = config.get('validation', {})
        output_dir = config.get('output_dir', './output')
        
        # 2. 连接数据库
        logger.info("\n[步骤2/9] 连接数据库")
        db_connection = DatabaseConnection(**db_config)
        data_loader = DataLoader(db_connection)
        
        # 测试连接
        if not data_loader.test_connection():
            raise Exception("数据库连接测试失败")
        
        logger.info("数据库连接成功")
        
        # 处理每个交易日期
        for trade_date in train_dates:
            logger.info(f"\n{'='*60}")
            logger.info(f"处理交易日期: {trade_date}")
            logger.info(f"{'='*60}")
            
            # 3. 完整重构订单簿
            logger.info(f"\n[步骤3/9] 完整重构订单簿 - {trade_date}")
            
            manager = OrderBookManager(
                db_connection=db_connection,
                symbol=symbol,
                trade_date=trade_date,
                start_time=data_params.get('start_time', '09:00:00:000'),
                end_time=data_params.get('end_time', '15:00:00:000'),
                snapshot_depth=data_params.get('order_book_depth', 10)
            )
            
            manager.reconstruct_full_day()
            
            all_snapshots = manager.get_all_snapshots()
            global_event_stream = manager.get_global_event_stream()
            order_price_map = manager.get_order_price_map()
            
            logger.info(f"订单簿重构完成: 快照数={len(all_snapshots)}")
            
            # 4. 时间段筛选
            logger.info(f"\n[步骤4/9] 时间段筛选")
            
            if time_period_filter.get('enabled', False):
                mode = time_period_filter.get('mode', 'custom')
                
                if mode == 'custom':
                    custom_start = time_period_filter.get('custom_start_time')
                    custom_end = time_period_filter.get('custom_end_time')
                    
                    if custom_start and custom_end:
                        filtered_snapshots = manager.filter_by_time_range(
                            custom_start, custom_end
                        )
                        time_range = (custom_start, custom_end)
                    else:
                        logger.warning("自定义时间范围未配置,使用全部快照")
                        filtered_snapshots = all_snapshots
                        time_range = None
                
                elif mode == 'preset':
                    period = time_period_filter.get('preset_period', 'FULL')
                    filtered_snapshots = manager.filter_by_period(period)
                    time_range = manager.PRESET_PERIODS.get(period)
                
                else:
                    logger.warning(f"未知的筛选模式: {mode},使用全部快照")
                    filtered_snapshots = all_snapshots
                    time_range = None
            else:
                logger.info("时间段筛选未启用,使用全部快照")
                filtered_snapshots = all_snapshots
                time_range = None
            
            logger.info(f"筛选后快照数: {len(filtered_snapshots)}")
            
            if len(filtered_snapshots) == 0:
                logger.warning(f"筛选后无快照数据,跳过日期: {trade_date}")
                continue
            
            # 5. 时间间隔采样
            logger.info(f"\n[步骤5/9] 时间间隔采样")
            
            sampling_interval_ms = enhanced_feature_params.get('sampling_interval_ms', 1000)
            sampler = TimeSampler(interval_ms=sampling_interval_ms)
            
            sampled_snapshots, sample_indices = sampler.sample(filtered_snapshots)
            
            sampling_info = sampler.get_sampling_info(filtered_snapshots, sampled_snapshots)
            logger.info(f"采样完成: {sampling_info}")
            
            if len(sampled_snapshots) == 0:
                logger.warning(f"采样后无快照数据,跳过日期: {trade_date}")
                continue
            
            # 6. 增强特征提取
            logger.info(f"\n[步骤6/9] 增强特征提取")
            
            extractor = EnhancedFeatureExtractor(
                event_window_ms=enhanced_feature_params.get('event_window_ms', 1000),
                orderbook_depth=enhanced_feature_params.get('orderbook_depth', 10)
            )
            
            features_matrix = extractor.extract(
                sampled_snapshots, global_event_stream, order_price_map
            )
            
            feature_names = extractor.get_feature_names()
            logger.info(f"特征提取完成: 形状={features_matrix.shape}")
            
            # 7. 三分类标签生成
            logger.info(f"\n[步骤7/9] 三分类标签生成")
            
            labeler = TrendLabelGenerator(
                future_window_ms=trend_label_params.get('future_window_ms', 1000),
                price_threshold=trend_label_params.get('price_threshold', 1.002)
            )
            
            labels, label_distribution = labeler.generate(
                sampled_snapshots, all_snapshots
            )
            
            logger.info(f"标签生成完成: {label_distribution}")
            
            # 8. 时序数据导出
            logger.info(f"\n[步骤8/9] 时序数据导出")
            
            exporter = TimeSeriesExporter(output_dir=output_dir)
            
            # 准备元数据
            metadata = {
                'sampling_interval_ms': sampling_interval_ms,
                'feature_count': len(feature_names),
                'total_columns': len(feature_names) + 2,  # timestamp + label + features
                'label_threshold': trend_label_params.get('price_threshold', 1.002),
                'event_window_ms': enhanced_feature_params.get('event_window_ms', 1000),
                'future_window_ms': trend_label_params.get('future_window_ms', 1000),
                'label_distribution': label_distribution,
                'feature_columns': {
                    'orderbook_depth': feature_names[:40],
                    'event_statistics': feature_names[40:]
                }
            }
            
            csv_filepath = exporter.export(
                sampled_snapshots=sampled_snapshots,
                features_matrix=features_matrix,
                labels=labels,
                feature_names=feature_names,
                symbol=symbol,
                trade_date=trade_date,
                time_range=time_range,
                metadata=metadata
            )
            
            logger.info(f"数据导出完成: {csv_filepath}")
            
            # 9. 数据完整性验证
            if validation_config.get('enabled', True):
                logger.info(f"\n[步骤9/9] 数据完整性验证")
                
                validator = DataValidator(output_dir=output_dir)
                
                validation_report = validator.validate(
                    csv_filepath=csv_filepath,
                    expected_interval_ms=sampling_interval_ms
                )
                
                logger.info(f"验证完成: {validation_report['overall_status']}")
            else:
                logger.info(f"\n[步骤9/9] 数据完整性验证 - 已跳过(未启用)")
        
        # 完成
        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()
        
        logger.info("\n" + "="*60)
        logger.info("增强特征提取与标签生成 - 执行完成")
        logger.info(f"总耗时: {elapsed:.2f} 秒")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"执行过程中发生错误: {e}", exc_info=True)
        raise
    finally:
        # 关闭数据库连接
        if 'db_connection' in locals():
            db_connection.close_all()
            logger.info("数据库连接已关闭")


if __name__ == '__main__':
    main()
