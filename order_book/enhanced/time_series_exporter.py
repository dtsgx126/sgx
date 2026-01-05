"""
时序数据导出器 (TimeSeriesExporter)

将采样快照、特征矩阵、标签向量组装成DataFrame,导出为CSV文件
"""

import logging
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict

logger = logging.getLogger(__name__)


class TimeSeriesExporter:
    """时序数据导出器"""
    
    def __init__(self, output_dir: str = "./output"):
        """
        初始化导出器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"TimeSeriesExporter初始化: output_dir={output_dir}")
    
    def export(self, sampled_snapshots: List[Dict],
              features_matrix: np.ndarray,
              labels: np.ndarray,
              feature_names: List[str],
              symbol: str,
              trade_date: str,
              time_range: tuple = None,
              metadata: Dict = None) -> str:
        """
        导出数据为CSV文件
        
        Args:
            sampled_snapshots: 采样后的快照列表
            features_matrix: 特征矩阵 (N, 48)
            labels: 标签向量 (N,)
            feature_names: 特征名称列表
            symbol: 证券代码
            trade_date: 交易日期
            time_range: 时间范围 (start_time, end_time) 或 None
            metadata: 额外的元数据
        
        Returns:
            CSV文件路径
        """
        logger.info(f"开始导出数据: 样本数={len(sampled_snapshots)}")
        
        # 构建DataFrame
        df = self._build_dataframe(
            sampled_snapshots, features_matrix, labels, feature_names
        )
        
        # 生成文件名
        filename = self._generate_filename(symbol, trade_date, time_range)
        filepath = os.path.join(self.output_dir, filename)
        
        # 导出CSV
        logger.info(f"导出CSV文件: {filepath}")
        df.to_csv(filepath, index=False)
        
        # 生成元数据
        if metadata:
            self._save_metadata(metadata, symbol, trade_date, time_range, filename)
        
        logger.info(f"导出完成: {filepath}, 行数={len(df)}, 列数={len(df.columns)}")
        
        return filepath
    
    def _build_dataframe(self, sampled_snapshots: List[Dict],
                        features_matrix: np.ndarray,
                        labels: np.ndarray,
                        feature_names: List[str]) -> pd.DataFrame:
        """
        构建DataFrame
        
        列顺序:
        - timestamp (时间戳)
        - label (标签)
        - 48个特征列
        
        Args:
            sampled_snapshots: 采样后的快照列表
            features_matrix: 特征矩阵
            labels: 标签向量
            feature_names: 特征名称列表
        
        Returns:
            DataFrame
        """
        # 提取时间戳
        timestamps = [snap['timestamp'].strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                     if snap['timestamp'] else ''
                     for snap in sampled_snapshots]
        
        # 构建数据字典
        data = {
            'timestamp': timestamps,
            'label': labels
        }
        
        # 添加特征列
        for i, name in enumerate(feature_names):
            data[name] = features_matrix[:, i]
        
        # 创建DataFrame
        df = pd.DataFrame(data)
        
        return df
    
    def _generate_filename(self, symbol: str, trade_date: str,
                          time_range: tuple = None) -> str:
        """
        生成CSV文件名
        
        Args:
            symbol: 证券代码
            trade_date: 交易日期 (格式: YYYY-MM-DD)
            time_range: 时间范围 (start_time, end_time) 或 None
        
        Returns:
            文件名
        """
        # 格式化日期: YYYY-MM-DD -> YYYYMMDD
        date_str = trade_date.replace('-', '')
        
        if time_range:
            # 自定义时间范围
            start_time, end_time = time_range
            # HH:MM:SS:mmm -> HHMMSSmmm (去掉冒号)
            start_str = start_time.replace(':', '')
            end_str = end_time.replace(':', '')
            filename = f"orderbook_features_{symbol}_{date_str}_{start_str}_{end_str}.csv"
        else:
            # 全天数据
            filename = f"orderbook_features_{symbol}_{date_str}_FULL.csv"
        
        return filename
    
    def _save_metadata(self, metadata: Dict, symbol: str, trade_date: str,
                      time_range: tuple, csv_filename: str) -> None:
        """
        保存元数据到JSON文件
        
        Args:
            metadata: 元数据字典
            symbol: 证券代码
            trade_date: 交易日期
            time_range: 时间范围
            csv_filename: CSV文件名
        """
        metadata_path = os.path.join(self.output_dir, 'metadata.json')
        
        # 读取现有元数据(如果存在)
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                try:
                    all_metadata = json.load(f)
                except json.JSONDecodeError:
                    all_metadata = {}
        else:
            all_metadata = {}
        
        # 更新元数据
        if 'symbol' not in all_metadata:
            all_metadata['symbol'] = symbol
        
        if 'dates' not in all_metadata:
            all_metadata['dates'] = []
        if trade_date not in all_metadata['dates']:
            all_metadata['dates'].append(trade_date)
        
        # 更新配置参数
        for key in ['sampling_interval_ms', 'feature_count', 'total_columns',
                   'label_threshold', 'event_window_ms', 'future_window_ms']:
            if key in metadata:
                all_metadata[key] = metadata[key]
        
        # 更新标签分布
        if 'label_distribution' not in all_metadata:
            all_metadata['label_distribution'] = {}
        
        if 'label_distribution' in metadata:
            period_key = f"{trade_date}_{'_'.join(time_range) if time_range else 'FULL'}"
            all_metadata['label_distribution'][period_key] = metadata['label_distribution']
        
        # 更新特征列分组
        if 'feature_columns' in metadata:
            all_metadata['feature_columns'] = metadata['feature_columns']
        
        # 更新生成时间
        all_metadata['generation_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 更新数据文件列表
        if 'data_files' not in all_metadata:
            all_metadata['data_files'] = []
        if csv_filename not in all_metadata['data_files']:
            all_metadata['data_files'].append(csv_filename)
        
        # 保存元数据
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(all_metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"元数据已保存: {metadata_path}")
