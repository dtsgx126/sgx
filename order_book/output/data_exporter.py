"""
数据导出器 - 将特征和标签组装成DataFrame并导出为CSV
完全按照开源项目的格式导出
"""
import numpy as np
import pandas as pd
import logging
import os
import json
from typing import Dict, List
from datetime import datetime, time

logger = logging.getLogger(__name__)


class DataExporter:
    """
    数据导出器类
    负责将特征和标签组装成DataFrame，分时段输出为CSV文件
    """
    
    def __init__(self, output_dir: str = "./output", save_metadata: bool = True):
        """
        初始化数据导出器
        
        Args:
            output_dir: 输出目录
            save_metadata: 是否保存元数据
        """
        self.output_dir = output_dir
        self.save_metadata = save_metadata
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"DataExporter initialized with output_dir={output_dir}")
    
    def build_dataframe(self, features: Dict[str, np.ndarray], 
                       labels: np.ndarray) -> pd.DataFrame:
        """
        构建DataFrame
        
        DataFrame列定义（64列）：
        - 第0列：traded（标签，0/1）
        - 第1-30列：30个涨跌比率特征
        - 第31-47列：17个W_AB特征
        - 第48-64列：17个W_A_B特征
        
        Args:
            features: 特征字典
            labels: 标签数组
        
        Returns:
            pandas DataFrame
        """
        logger.info("Building DataFrame...")
        
        # 检查数据长度一致性
        feature_length = len(list(features.values())[0]) if features else 0
        label_length = len(labels)
        
        if feature_length != label_length:
            logger.error(f"Feature length ({feature_length}) != Label length ({label_length})")
            raise ValueError("Feature and label lengths must match")
        
        # 构建数据字典
        data_dict = {'0': labels}  # 第0列是标签
        
        # 添加30个涨跌特征
        for i in range(1, 31):
            feature_name = f'rise_ratio_ask_{i}'
            if feature_name in features:
                data_dict[str(i)] = features[feature_name]
            else:
                logger.warning(f"Feature {feature_name} not found, using zeros")
                data_dict[str(i)] = np.zeros(label_length)
        
        # 添加17个W_AB特征（列31-47）
        weight_names = ['100', '010', '001', '910', '820', '730', '640', '550', 
                       '721', '532', '111', '190', '280', '370', '460', '127', '235']
        
        for idx, weight_name in enumerate(weight_names, start=31):
            feature_name = f'W_AB_{weight_name}'
            if feature_name in features:
                data_dict[str(idx)] = features[feature_name]
            else:
                logger.warning(f"Feature {feature_name} not found, using zeros")
                data_dict[str(idx)] = np.zeros(label_length)
        
        # 添加17个W_A_B特征（列48-64）
        for idx, weight_name in enumerate(weight_names, start=48):
            feature_name = f'W_A_B_{weight_name}'
            if feature_name in features:
                data_dict[str(idx)] = features[feature_name]
            else:
                logger.warning(f"Feature {feature_name} not found, using zeros")
                data_dict[str(idx)] = np.zeros(label_length)
        
        # 创建DataFrame
        df = pd.DataFrame(data_dict)
        
        logger.info(f"DataFrame built: shape={df.shape}")
        return df
    
    def export_by_time_periods(self, snapshots: List[Dict], 
                               features: Dict[str, np.ndarray],
                               labels: np.ndarray,
                               symbol: str,
                               date_str: str) -> Dict[str, str]:
        """
        按时段导出CSV文件
        
        时段划分：
        - 上午时段（UP）：09:00 - 11:30
        - 下午时段（DOWN）：13:00 - 16:00
        
        Args:
            snapshots: 订单簿快照列表
            features: 特征字典
            labels: 标签数组
            symbol: 股票代码
            date_str: 日期字符串（YYYYMMDD）
        
        Returns:
            导出的文件路径字典
        """
        logger.info(f"Exporting data by time periods for {symbol} on {date_str}...")
        
        # 定义时段
        time_periods = [
            ('UP', time(9, 0, 0), time(11, 30, 0)),
            ('DOWN', time(13, 0, 0), time(16, 0, 0))
        ]
        
        exported_files = {}
        label_distribution = {}
        
        for period_name, start_time, end_time in time_periods:
            # 过滤该时段的快照索引
            period_indices = []
            for i, snapshot in enumerate(snapshots):
                ts = snapshot['timestamp']
                if ts and start_time <= ts.time() <= end_time:
                    period_indices.append(i)
            
            if len(period_indices) == 0:
                logger.warning(f"No data found for period {period_name}")
                continue
            
            # 提取该时段的特征和标签
            period_features = {}
            for feature_name, feature_values in features.items():
                period_features[feature_name] = feature_values[period_indices]
            
            period_labels = labels[period_indices]
            
            # 构建DataFrame
            df = self.build_dataframe(period_features, period_labels)
            
            # 构建文件名
            filename = f"orderbook_{symbol}_{date_str}_{period_name}.csv"
            filepath = os.path.join(self.output_dir, filename)
            
            # 保存CSV
            df.to_csv(filepath, index=False)
            exported_files[period_name] = filepath
            
            # 记录标签分布
            label_0_count = int(np.sum(period_labels == 0))
            label_1_count = int(np.sum(period_labels == 1))
            label_distribution[f"{date_str}_{period_name}"] = {
                "0": label_0_count,
                "1": label_1_count
            }
            
            logger.info(f"Exported {period_name}: {filepath} (shape={df.shape})")
        
        # 保存元数据
        if self.save_metadata:
            metadata = {
                "symbol": symbol,
                "dates": [date_str],
                "feature_count": 64,
                "label_distribution": label_distribution,
                "generation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            metadata_path = os.path.join(self.output_dir, "metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Metadata saved: {metadata_path}")
        
        return exported_files
    
    def export_full_day(self, features: Dict[str, np.ndarray],
                        labels: np.ndarray,
                        symbol: str,
                        date_str: str) -> str:
        """
        导出全天数据（不分时段）
        
        Args:
            features: 特征字典
            labels: 标签数组
            symbol: 股票代码
            date_str: 日期字符串（YYYYMMDD）
        
        Returns:
            导出的文件路径
        """
        logger.info(f"Exporting full day data for {symbol} on {date_str}...")
        
        # 构建DataFrame
        df = self.build_dataframe(features, labels)
        
        # 构建文件名
        filename = f"orderbook_{symbol}_{date_str}_FULL.csv"
        filepath = os.path.join(self.output_dir, filename)
        
        # 保存CSV
        df.to_csv(filepath, index=False)
        
        logger.info(f"Exported full day data: {filepath} (shape={df.shape})")
        return filepath
