"""
主流程整合脚本

功能: 端到端订单簿数据处理和机器学习交易策略流程
- 从数据库获取历史逐笔数据
- 事件驱动订单簿重构和采样
- 特征工程和标签生成
- 滚动窗口训练和模型选择
- P&L回测和性能分析
"""

import sys
import os
import argparse
import logging
from datetime import datetime, date, time as dt_time
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
import warnings

warnings.filterwarnings('ignore')

# 添加modules目录到路径
SCRIPT_DIR = Path(__file__).parent
MODULES_DIR = SCRIPT_DIR / 'modules'
sys.path.insert(0, str(MODULES_DIR))

# 导入自定义模块
from modules.snapshot_sampler import SnapshotSampler
from modules.feature_engineering import FeatureEngineer
from modules.label_generator import LabelGenerator
from modules.model_trainer import ModelTrainer
from modules.pnl_backtest import PnLBacktester

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('integrated_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class IntegratedPipeline:
    """
    端到端整合流程类
    
    根据设计文档第8节"端到端整合架构"实现完整流程
    """
    
    def __init__(
        self,
        orderbook_depth: int = 3,
        sampling_interval: int = 1,
        traded_time: int = 10,
        latest_sec: int = 1800,
        pred_sec: int = 10,
        cv_folds: int = 5,
        output_dir: str = 'output'
    ):
        """
        初始化整合流程
        
        Args:
            orderbook_depth: 订单簿深度档数,默认3
            sampling_interval: 采样间隔(秒),默认1
            traded_time: 预测时间窗口(秒),默认10
            latest_sec: 训练窗口长度(秒),默认1800
            pred_sec: 滚动预测窗口(秒),默认10
            cv_folds: 交叉验证折数,默认5
            output_dir: 输出目录
        """
        self.orderbook_depth = orderbook_depth
        self.sampling_interval = sampling_interval
        self.traded_time = traded_time
        self.latest_sec = latest_sec
        self.pred_sec = pred_sec
        self.cv_folds = cv_folds
        self.output_dir = Path(output_dir)
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化模块
        self.snapshot_sampler = None
        self.feature_engineer = None
        self.label_generator = None
        self.model_trainer = None
        self.pnl_backtester = None
        
        logger.info("=" * 80)
        logger.info("整合流程初始化")
        logger.info("=" * 80)
        logger.info(f"订单簿深度: {orderbook_depth}档")
        logger.info(f"采样间隔: {sampling_interval}秒")
        logger.info(f"预测窗口: {traded_time}秒")
        logger.info(f"训练窗口: {latest_sec}秒")
        logger.info(f"输出目录: {output_dir}")
        logger.info("=" * 80)
    
    def run_full_pipeline(
        self,
        snapshots_df: pd.DataFrame,
        run_training: bool = True,
        run_backtest: bool = True
    ) -> Dict[str, Any]:
        """
        运行完整流程
        
        Args:
            snapshots_df: 订单簿快照DataFrame
            run_training: 是否运行训练,默认True
            run_backtest: 是否运行回测,默认True
        
        Returns:
            results: 完整流程结果字典
        """
        results = {}
        
        try:
            # 阶段1: 特征工程
            logger.info("\n" + "=" * 80)
            logger.info("阶段1: 特征工程")
            logger.info("=" * 80)
            features_df = self._run_feature_engineering(snapshots_df)
            results['features_df'] = features_df
            
            # 保存特征矩阵
            features_path = self.output_dir / f'features_{self.orderbook_depth}depth.csv'
            features_df.to_csv(features_path, index=False)
            logger.info(f"特征矩阵已保存至: {features_path}")
            
            # 阶段2: 模型训练
            if run_training:
                logger.info("\n" + "=" * 80)
                logger.info("阶段2: 滚动窗口训练")
                logger.info("=" * 80)
                training_results = self._run_model_training(features_df)
                results['training_results'] = training_results
                
                # 保存训练摘要
                if training_results:
                    summary_path = self.output_dir / f'training_summary_{self.orderbook_depth}depth.csv'
                    summary_df = self.model_trainer.generate_summary_report(training_results)
                    summary_df.to_csv(summary_path, index=False)
                    logger.info(f"训练摘要已保存至: {summary_path}")
            
            # 阶段3: P&L回测
            if run_backtest and run_training and 'training_results' in results:
                logger.info("\n" + "=" * 80)
                logger.info("阶段3: P&L回测")
                logger.info("=" * 80)
                backtest_results = self._run_backtest(
                    training_results=results['training_results'],
                    features_df=features_df
                )
                results['backtest_results'] = backtest_results
                
                # 保存回测报告
                if backtest_results:
                    pnl_path = self.output_dir / f'pnl_report_{self.orderbook_depth}depth.csv'
                    pnl_df = self.pnl_backtester.generate_pnl_report(
                        backtest_results,
                        output_path=str(pnl_path)
                    )
                    logger.info(f"P&L报告已保存至: {pnl_path}")
            
            logger.info("\n" + "=" * 80)
            logger.info("完整流程执行成功!")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error(f"流程执行失败: {str(e)}", exc_info=True)
            raise
        
        return results
    
    def _run_feature_engineering(self, snapshots_df: pd.DataFrame) -> pd.DataFrame:
        """
        执行特征工程
        
        Args:
            snapshots_df: 订单簿快照DataFrame
        
        Returns:
            features_df: 特征DataFrame(包含标签)
        """
        # 初始化特征工程器
        self.feature_engineer = FeatureEngineer(orderbook_depth=self.orderbook_depth)
        
        # 如果DataFrame没有timestamp列,添加一个(基于time_second_basic)
        if 'timestamp' not in snapshots_df.columns and 'time_second_basic' in snapshots_df.columns:
            base_time = pd.Timestamp('2025-01-01 09:45:00')
            snapshots_df['timestamp'] = base_time + pd.to_timedelta(snapshots_df['time_second_basic'], unit='s')
        
        # 计算特征
        features_df = self.feature_engineer.extract_features(snapshots_df)
        
        # 初始化标签生成器
        self.label_generator = LabelGenerator(traded_time=self.traded_time)
        
        # 生成标签
        labels = self.label_generator.generate_labels_with_time_filter(
            df=snapshots_df,
            bid_price_col='bid_price_1',
            ask_price_col='ask_price_1',
            time_col='time_second_basic'
        )
        
        # 添加标签和价格列到特征DataFrame
        features_df['label'] = labels.values
        features_df['bid_price_1'] = snapshots_df['bid_price_1'].values
        features_df['ask_price_1'] = snapshots_df['ask_price_1'].values
        
        logger.info(f"特征工程完成:")
        logger.info(f"  样本数: {len(features_df)}")
        logger.info(f"  特征维度: {len(features_df.columns) - 3}")  # 排除标签和价格列
        logger.info(f"  标签分布: Label=0: {np.sum(labels==0)}, Label=1: {np.sum(labels==1)}")
        
        return features_df
    
    def _run_model_training(self, features_df: pd.DataFrame) -> list:
        """
        执行滚动窗口训练
        
        Args:
            features_df: 特征DataFrame
        
        Returns:
            training_results: 训练结果列表
        """
        # 初始化训练器
        self.model_trainer = ModelTrainer(
            latest_sec=self.latest_sec,
            pred_sec=self.pred_sec,
            cv_folds=self.cv_folds
        )
        
        # 滚动窗口训练
        training_results = self.model_trainer.rolling_window_train(
            features_df=features_df,
            label_col='label'
        )
        
        return training_results
    
    def _run_backtest(
        self,
        training_results: list,
        features_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        执行P&L回测
        
        Args:
            training_results: 训练结果列表
            features_df: 特征DataFrame
        
        Returns:
            backtest_results: 回测结果字典
        """
        # 初始化回测器
        self.pnl_backtester = PnLBacktester(traded_time=self.traded_time)
        
        # 提取价格和标签数组
        bid_price_1 = features_df['bid_price_1'].values if 'bid_price_1' in features_df.columns else None
        ask_price_1 = features_df['ask_price_1'].values if 'ask_price_1' in features_df.columns else None
        true_labels = features_df['label'].values
        
        if bid_price_1 is None or ask_price_1 is None:
            logger.error("特征DataFrame缺少价格列")
            return {}
        
        # 回测滚动窗口
        backtest_results = self.pnl_backtester.backtest_rolling_windows(
            rolling_results=training_results,
            bid_price_1=bid_price_1,
            ask_price_1=ask_price_1,
            true_labels=true_labels
        )
        
        return backtest_results


def create_sample_data(
    n_samples: int = 3000,
    orderbook_depth: int = 3
) -> pd.DataFrame:
    """
    创建示例数据用于测试
    
    Args:
        n_samples: 样本数
        orderbook_depth: 订单簿深度
    
    Returns:
        snapshots_df: 示例订单簿快照DataFrame
    """
    logger.info(f"创建示例数据: {n_samples}个样本, {orderbook_depth}档")
    
    np.random.seed(42)
    
    # 时间序列(从0开始,每秒一个)
    time_second_basic = np.arange(n_samples)
    
    # 模拟价格序列
    base_price = 100.0
    price_walk = np.cumsum(np.random.randn(n_samples) * 0.1)
    
    data = {
        'time_second_basic': time_second_basic
    }
    
    # 生成N档买卖盘数据
    for i in range(1, orderbook_depth + 1):
        # 买价(递减)
        data[f'bid_price_{i}'] = base_price + price_walk - i * 0.1
        data[f'bid_quantity_{i}'] = np.random.uniform(100, 1000, n_samples)
        
        # 卖价(递增)
        data[f'ask_price_{i}'] = base_price + price_walk + i * 0.1
        data[f'ask_quantity_{i}'] = np.random.uniform(100, 1000, n_samples)
    
    df = pd.DataFrame(data)
    
    logger.info(f"示例数据创建完成:")
    logger.info(f"  样本数: {len(df)}")
    logger.info(f"  列数: {len(df.columns)}")
    logger.info(f"  时间范围: {df['time_second_basic'].min()} - {df['time_second_basic'].max()}秒")
    
    return df


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='订单簿数据整合流程')
    parser.add_argument('--orderbook_depth', type=int, default=3, help='订单簿深度档数')
    parser.add_argument('--sampling_interval', type=int, default=1, help='采样间隔(秒)')
    parser.add_argument('--traded_time', type=int, default=10, help='预测窗口(秒)')
    parser.add_argument('--latest_sec', type=int, default=1800, help='训练窗口(秒)')
    parser.add_argument('--pred_sec', type=int, default=10, help='滚动预测窗口(秒)')
    parser.add_argument('--cv_folds', type=int, default=5, help='交叉验证折数')
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录')
    parser.add_argument('--test_mode', action='store_true', default=True, help='测试模式(使用示例数据)')
    parser.add_argument('--input_csv', type=str, help='输入快照CSV文件路径')
    
    args = parser.parse_args()
    
    logger.info("\n" + "=" * 80)
    logger.info("订单簿数据整合流程启动")
    logger.info("=" * 80)
    logger.info(f"参数配置:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")
    logger.info("=" * 80)
    
    # 初始化流程
    pipeline = IntegratedPipeline(
        orderbook_depth=args.orderbook_depth,
        sampling_interval=args.sampling_interval,
        traded_time=args.traded_time,
        latest_sec=args.latest_sec,
        pred_sec=args.pred_sec,
        cv_folds=args.cv_folds,
        output_dir=args.output_dir
    )
    
    # 获取数据
    if args.test_mode:
        logger.info("\n测试模式: 使用示例数据")
        snapshots_df = create_sample_data(
            n_samples=3000,
            orderbook_depth=args.orderbook_depth
        )
    elif args.input_csv:
        logger.info(f"\n从CSV加载数据: {args.input_csv}")
        snapshots_df = pd.read_csv(args.input_csv)
        logger.info(f"数据加载完成: {len(snapshots_df)}个样本")
    else:
        logger.error("请指定--test_mode或--input_csv参数")
        return
    
    # 运行完整流程
    results = pipeline.run_full_pipeline(
        snapshots_df=snapshots_df,
        run_training=True,
        run_backtest=True
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("流程执行完成!")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
