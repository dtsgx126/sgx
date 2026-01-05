"""
数据完整性验证器 (DataValidator)

验证生成的特征数据是否完整、合理,检测潜在的数据质量问题
"""

import logging
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List

logger = logging.getLogger(__name__)


class DataValidator:
    """数据完整性验证器"""
    
    def __init__(self, output_dir: str = "./output"):
        """
        初始化验证器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        logger.info(f"DataValidator初始化: output_dir={output_dir}")
    
    def validate(self, csv_filepath: str, expected_interval_ms: int = 1000) -> Dict:
        """
        验证CSV文件的数据完整性
        
        Args:
            csv_filepath: CSV文件路径
            expected_interval_ms: 期望的采样间隔(毫秒)
        
        Returns:
            验证报告字典
        """
        logger.info(f"开始验证数据: {csv_filepath}")
        
        # 加载CSV文件
        try:
            df = pd.read_csv(csv_filepath)
        except Exception as e:
            logger.error(f"加载CSV文件失败: {e}")
            return self._generate_error_report(csv_filepath, str(e))
        
        # 执行各项检查
        report = {
            'validation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_file': os.path.basename(csv_filepath),
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'checks': {}
        }
        
        # 基础完整性检查
        report['checks']['timestamp_continuity'] = self._check_timestamp_continuity(
            df, expected_interval_ms
        )
        report['checks']['missing_values'] = self._check_missing_values(df)
        report['checks']['price_validity'] = self._check_price_validity(df)
        report['checks']['volume_nonnegativity'] = self._check_volume_nonnegativity(df)
        report['checks']['label_completeness'] = self._check_label_completeness(df)
        
        # 数据分布检查
        report['checks']['label_distribution'] = self._check_label_distribution(df)
        report['checks']['zero_value_ratio'] = self._check_zero_value_ratio(df)
        report['checks']['price_jump_anomaly'] = self._check_price_jump_anomaly(df)
        
        # 逻辑一致性检查
        report['checks']['consistency_checks'] = self._check_consistency(df)
        
        # 汇总状态
        report['overall_status'], report['warnings'], report['errors'] = \
            self._summarize_status(report['checks'])
        
        # 保存验证报告
        self._save_report(report)
        
        # 输出摘要
        self._print_summary(report)
        
        logger.info(f"验证完成: {report['overall_status']}")
        
        return report
    
    def _check_timestamp_continuity(self, df: pd.DataFrame,
                                   expected_interval_ms: int) -> Dict:
        """检查时间戳连续性"""
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            time_diffs = df['timestamp'].diff()[1:].dt.total_seconds() * 1000
            
            mean_interval = time_diffs.mean()
            std_interval = time_diffs.std()
            max_deviation_pct = abs(mean_interval - expected_interval_ms) / expected_interval_ms * 100
            
            status = 'PASS' if max_deviation_pct <= 5.0 else 'WARNING'
            
            return {
                'status': status,
                'expected_interval_ms': expected_interval_ms,
                'actual_mean_interval_ms': float(mean_interval),
                'interval_std_ms': float(std_interval),
                'max_deviation_pct': float(max_deviation_pct)
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_missing_values(self, df: pd.DataFrame) -> Dict:
        """检查缺失值"""
        try:
            missing_count = df.isnull().sum().sum()
            total_values = df.shape[0] * df.shape[1]
            missing_rate = missing_count / total_values if total_values > 0 else 0
            
            status = 'PASS' if missing_rate < 0.01 else 'ERROR'
            
            return {
                'status': status,
                'missing_count': int(missing_count),
                'missing_rate': float(missing_rate),
                'columns_with_missing': df.columns[df.isnull().any()].tolist()
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_price_validity(self, df: pd.DataFrame) -> Dict:
        """检查价格合理性"""
        try:
            violations = 0
            total_rows = len(df)
            violation_indices = []
            
            for idx, row in df.iterrows():
                bid_price_1 = row.get('bid_price_1', 0)
                ask_price_1 = row.get('ask_price_1', 0)
                
                if bid_price_1 > 0 and ask_price_1 > 0 and bid_price_1 >= ask_price_1:
                    violations += 1
                    if len(violation_indices) < 10:  # 只记录前10个
                        violation_indices.append(int(idx))
            
            violation_rate = violations / total_rows if total_rows > 0 else 0
            status = 'PASS' if violation_rate < 0.001 else 'WARNING'
            
            return {
                'status': status,
                'bid_ask_violations': violations,
                'violation_rate': float(violation_rate),
                'violation_indices': violation_indices
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_volume_nonnegativity(self, df: pd.DataFrame) -> Dict:
        """检查挂单量非负性"""
        try:
            volume_cols = [col for col in df.columns if 'volume' in col.lower()]
            negative_count = 0
            
            for col in volume_cols:
                negative_count += (df[col] < 0).sum()
            
            status = 'PASS' if negative_count == 0 else 'ERROR'
            
            return {
                'status': status,
                'negative_count': int(negative_count),
                'columns_checked': len(volume_cols)
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_label_completeness(self, df: pd.DataFrame) -> Dict:
        """检查标签完整性"""
        try:
            valid_labels = {-1, 0, 1}
            unique_labels = set(df['label'].unique())
            invalid_count = df[~df['label'].isin(valid_labels)].shape[0]
            
            status = 'PASS' if invalid_count == 0 else 'ERROR'
            
            return {
                'status': status,
                'invalid_label_count': invalid_count,
                'label_values': sorted(list(unique_labels))
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_label_distribution(self, df: pd.DataFrame) -> Dict:
        """检查标签分布"""
        try:
            total = len(df)
            label_counts = df['label'].value_counts()
            
            count_down = label_counts.get(-1, 0)
            count_neutral = label_counts.get(0, 0)
            count_up = label_counts.get(1, 0)
            
            pct_down = count_down / total * 100 if total > 0 else 0
            pct_neutral = count_neutral / total * 100 if total > 0 else 0
            pct_up = count_up / total * 100 if total > 0 else 0
            
            # 检查是否有标签占比过低
            status = 'PASS'
            if pct_down < 5 or pct_up < 5:
                status = 'WARNING'
            
            return {
                'status': status,
                'label_-1': int(count_down),
                'label_0': int(count_neutral),
                'label_1': int(count_up),
                'label_-1_pct': float(pct_down),
                'label_0_pct': float(pct_neutral),
                'label_1_pct': float(pct_up)
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_zero_value_ratio(self, df: pd.DataFrame) -> Dict:
        """检查零值比例"""
        try:
            # 检查订单簿档位零值
            orderbook_cols = [col for col in df.columns 
                            if 'price' in col or 'volume' in col]
            orderbook_zero_ratio = (df[orderbook_cols] == 0).sum().sum() / \
                                  (df[orderbook_cols].shape[0] * df[orderbook_cols].shape[1]) * 100
            
            # 检查事件统计零值
            event_cols = [col for col in df.columns 
                        if 'active' in col or 'cancel' in col]
            event_zero_ratio = (df[event_cols] == 0).sum().sum() / \
                              (df[event_cols].shape[0] * df[event_cols].shape[1]) * 100 \
                              if len(event_cols) > 0 else 0
            
            status = 'PASS'
            if orderbook_zero_ratio > 20:
                status = 'WARNING'
            
            return {
                'status': status,
                'orderbook_zero_ratio': float(orderbook_zero_ratio),
                'event_zero_ratio': float(event_zero_ratio)
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_price_jump_anomaly(self, df: pd.DataFrame) -> Dict:
        """检查价格跳动异常"""
        try:
            bid_price_1 = df['bid_price_1']
            price_changes = bid_price_1.pct_change().abs()
            anomaly_count = (price_changes > 0.05).sum()
            anomaly_rate = anomaly_count / len(df) if len(df) > 0 else 0
            
            status = 'PASS' if anomaly_rate < 0.01 else 'WARNING'
            
            return {
                'status': status,
                'anomaly_count': int(anomaly_count),
                'anomaly_rate': float(anomaly_rate),
                'threshold_pct': 5.0
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _check_consistency(self, df: pd.DataFrame) -> Dict:
        """检查逻辑一致性"""
        try:
            total = len(df)
            
            # 检查买卖价差
            bid_ask_spread_violations = ((df['ask_price_1'] - df['bid_price_1']) <= 0).sum()
            
            # 检查成交额一致性
            amount_volume_violations = (
                ((df['active_buy_amount'] > 0) & (df['active_buy_volume'] == 0)) |
                ((df['active_sell_amount'] > 0) & (df['active_sell_volume'] == 0))
            ).sum()
            
            status = 'PASS' if (bid_ask_spread_violations == 0 and 
                              amount_volume_violations == 0) else 'WARNING'
            
            return {
                'status': status,
                'bid_ask_spread': {
                    'violations': int(bid_ask_spread_violations),
                    'violation_rate': float(bid_ask_spread_violations / total) if total > 0 else 0
                },
                'amount_volume_consistency': {
                    'violations': int(amount_volume_violations),
                    'violation_rate': float(amount_volume_violations / total) if total > 0 else 0
                }
            }
        except Exception as e:
            return {'status': 'ERROR', 'error': str(e)}
    
    def _summarize_status(self, checks: Dict) -> tuple:
        """汇总验证状态"""
        warnings = []
        errors = []
        
        for check_name, check_result in checks.items():
            status = check_result.get('status', 'UNKNOWN')
            
            if status == 'WARNING':
                warnings.append(f"{check_name}: {check_result}")
            elif status == 'ERROR':
                errors.append(f"{check_name}: {check_result}")
        
        if len(errors) > 0:
            overall_status = 'FAIL'
        elif len(warnings) > 0:
            overall_status = 'PASS_WITH_WARNINGS'
        else:
            overall_status = 'PASS'
        
        return overall_status, warnings, errors
    
    def _generate_error_report(self, filepath: str, error_msg: str) -> Dict:
        """生成错误报告"""
        return {
            'validation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_file': os.path.basename(filepath),
            'overall_status': 'FAIL',
            'errors': [f"无法加载文件: {error_msg}"]
        }
    
    def _convert_to_python_types(self, obj):
        """将numpy类型转换为Python原生类型以支持JSON序列化"""
        import numpy as np
        
        if isinstance(obj, dict):
            return {key: self._convert_to_python_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_python_types(item) for item in obj]
        elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return self._convert_to_python_types(obj.tolist())
        else:
            return obj
    
    def _save_report(self, report: Dict) -> None:
        """保存验证报告"""
        report_path = os.path.join(self.output_dir, 'validation_report.json')
        
        # 转换numpy类型为Python原生类型
        report_converted = self._convert_to_python_types(report)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_converted, f, indent=2, ensure_ascii=False)
        
        logger.info(f"验证报告已保存: {report_path}")
    
    def _print_summary(self, report: Dict) -> None:
        """打印验证摘要"""
        print("\n" + "="*60)
        print("数据完整性验证报告")
        print("="*60)
        print(f"文件: {report['data_file']}")
        print(f"总行数: {report['total_rows']}")
        print(f"总列数: {report['total_columns']}")
        print(f"验证状态: {report['overall_status']}")
        
        if report.get('warnings'):
            print(f"\n警告({len(report['warnings'])}个):")
            for warning in report['warnings'][:5]:  # 只显示前5个
                print(f"  - {warning}")
        
        if report.get('errors'):
            print(f"\n错误({len(report['errors'])}个):")
            for error in report['errors'][:5]:  # 只显示前5个
                print(f"  - {error}")
        
        print("="*60 + "\n")
