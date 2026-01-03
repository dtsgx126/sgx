"""
P&L回测模块

功能: 计算盈亏和性能指标
- 基于模型预测信号计算单次交易盈亏
- 累计盈亏曲线
- 性能指标统计
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PnLBacktester:
    """
    P&L回测器类
    
    根据设计文档第7节"P&L回测模块":
    - 交易信号: 1表示交易,0表示不交易
    - 预测窗口: 10秒
    - 盈亏计算: 基于价差和预测准确性
    """
    
    def __init__(self, traded_time: int = 10):
        """
        初始化回测器
        
        Args:
            traded_time: 预测时间窗口(秒),默认10秒
        """
        self.traded_time = traded_time
        logger.info(f"PnLBacktester初始化: traded_time={traded_time}秒")
    
    def calculate_single_trade_pnl(
        self,
        prediction: int,
        true_label: int,
        bid_price: float,
        ask_price: float,
        future_bid_price: float,
        spread_multiplier: float = 0.2
    ) -> float:
        """
        计算单次交易盈亏
        
        Args:
            prediction: 模型预测(0或1)
            true_label: 真实标签(0或1)
            bid_price: 当前买一价
            ask_price: 当前卖一价
            future_bid_price: 未来买一价(t+traded_time时刻)
            spread_multiplier: 价差乘数,默认0.2
        
        Returns:
            pnl: 单次交易盈亏
        
        盈亏逻辑(根据设计文档第7.2节):
        - 预测为0: 不交易, pnl=0
        - 预测为1且正确: pnl = spread_multiplier * ask_price
        - 预测为1但错误: pnl = spread_multiplier * (bid_price - future_bid_price)
        """
        if prediction == 0:
            # 不交易
            return 0.0
        
        if prediction == 1:
            if true_label == 1:
                # 预测正确,获利
                pnl = spread_multiplier * ask_price
            else:
                # 预测错误,损失
                pnl = spread_multiplier * (bid_price - future_bid_price)
            
            return pnl
        
        return 0.0
    
    def backtest(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        bid_price_1: np.ndarray,
        ask_price_1: np.ndarray,
        time_second_basic: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        执行回测
        
        Args:
            predictions: 预测数组
            true_labels: 真实标签数组
            bid_price_1: 买一价数组
            ask_price_1: 卖一价数组
            time_second_basic: 时间基准数组(可选)
        
        Returns:
            backtest_results: 回测结果字典
        """
        n_samples = len(predictions)
        
        # 输入验证
        if not (len(true_labels) == len(bid_price_1) == len(ask_price_1) == n_samples):
            raise ValueError("输入数组长度不一致")
        
        if n_samples == 0:
            logger.warning("输入数组为空")
            return self._empty_results()
        
        logger.info(f"\n开始回测:")
        logger.info(f"  样本数: {n_samples}")
        logger.info(f"  预测窗口: {self.traded_time}秒")
        
        # 初始化结果数组
        pnl_array = np.zeros(n_samples)
        cumulative_pnl = np.zeros(n_samples)
        
        # 计算每个时刻的盈亏
        for t in range(n_samples - self.traded_time):
            # 未来买一价
            future_idx = min(t + self.traded_time, n_samples - 1)
            future_bid = bid_price_1[future_idx]
            
            # 计算单次盈亏
            pnl = self.calculate_single_trade_pnl(
                prediction=predictions[t],
                true_label=true_labels[t],
                bid_price=bid_price_1[t],
                ask_price=ask_price_1[t],
                future_bid_price=future_bid
            )
            
            pnl_array[t] = pnl
        
        # 计算累计盈亏
        cumulative_pnl = np.cumsum(pnl_array)
        
        # 性能指标
        results = self._calculate_metrics(
            predictions=predictions,
            true_labels=true_labels,
            pnl_array=pnl_array,
            cumulative_pnl=cumulative_pnl
        )
        
        # 添加详细数据
        results['pnl_array'] = pnl_array
        results['cumulative_pnl'] = cumulative_pnl
        results['predictions'] = predictions
        results['true_labels'] = true_labels
        
        # 日志输出
        logger.info(f"\n回测结果:")
        logger.info(f"  总盈亏: {results['total_pnl']:.4f}")
        logger.info(f"  平均盈亏: {results['mean_pnl']:.4f}")
        logger.info(f"  最大回撤: {results['max_drawdown']:.4f}")
        logger.info(f"  准确率: {results['accuracy']:.4f}")
        logger.info(f"  交易次数: {results['trade_count']}")
        logger.info(f"  盈利次数: {results['profitable_trades']}")
        logger.info(f"  胜率: {results['win_rate']:.4f}")
        
        return results
    
    def _calculate_metrics(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        pnl_array: np.ndarray,
        cumulative_pnl: np.ndarray
    ) -> Dict[str, Any]:
        """
        计算性能指标
        
        Args:
            predictions: 预测数组
            true_labels: 真实标签数组
            pnl_array: 盈亏数组
            cumulative_pnl: 累计盈亏数组
        
        Returns:
            metrics: 性能指标字典
        """
        n_samples = len(predictions)
        
        # 准确率
        accuracy = np.mean(predictions == true_labels)
        
        # 交易统计
        trade_mask = predictions == 1
        trade_count = np.sum(trade_mask)
        profitable_trades = np.sum(pnl_array > 0)
        losing_trades = np.sum(pnl_array < 0)
        win_rate = profitable_trades / trade_count if trade_count > 0 else 0.0
        
        # 盈亏统计
        total_pnl = np.sum(pnl_array)
        mean_pnl = np.mean(pnl_array[pnl_array != 0]) if np.any(pnl_array != 0) else 0.0
        max_pnl = np.max(pnl_array)
        min_pnl = np.min(pnl_array)
        
        # 最大回撤
        cumulative_max = np.maximum.accumulate(cumulative_pnl)
        drawdown = cumulative_max - cumulative_pnl
        max_drawdown = np.max(drawdown)
        
        # 夏普比率(简化计算,假设无风险利率为0)
        pnl_returns = pnl_array[pnl_array != 0]
        sharpe_ratio = (
            np.mean(pnl_returns) / np.std(pnl_returns)
            if len(pnl_returns) > 0 and np.std(pnl_returns) > 0
            else 0.0
        )
        
        metrics = {
            'accuracy': accuracy,
            'trade_count': int(trade_count),
            'profitable_trades': int(profitable_trades),
            'losing_trades': int(losing_trades),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'mean_pnl': mean_pnl,
            'max_pnl': max_pnl,
            'min_pnl': min_pnl,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'final_cumulative_pnl': cumulative_pnl[-1] if len(cumulative_pnl) > 0 else 0.0
        }
        
        return metrics
    
    def _empty_results(self) -> Dict[str, Any]:
        """返回空结果字典"""
        return {
            'accuracy': 0.0,
            'trade_count': 0,
            'profitable_trades': 0,
            'losing_trades': 0,
            'win_rate': 0.0,
            'total_pnl': 0.0,
            'mean_pnl': 0.0,
            'max_pnl': 0.0,
            'min_pnl': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
            'final_cumulative_pnl': 0.0,
            'pnl_array': np.array([]),
            'cumulative_pnl': np.array([]),
            'predictions': np.array([]),
            'true_labels': np.array([])
        }
    
    def backtest_rolling_windows(
        self,
        rolling_results: List[Dict[str, Any]],
        bid_price_1: np.ndarray,
        ask_price_1: np.ndarray,
        true_labels: np.ndarray
    ) -> Dict[str, Any]:
        """
        回测多个滚动窗口的结果
        
        Args:
            rolling_results: 滚动窗口训练结果列表
            bid_price_1: 买一价数组(全部数据)
            ask_price_1: 卖一价数组(全部数据)
            true_labels: 真实标签数组(全部数据)
        
        Returns:
            aggregated_results: 聚合回测结果
        """
        if not rolling_results:
            logger.warning("没有滚动窗口结果")
            return self._empty_results()
        
        logger.info(f"\n回测{len(rolling_results)}个滚动窗口...")
        
        # 合并所有窗口的预测
        all_predictions = []
        all_test_indices = []
        
        for result in rolling_results:
            test_start = result['test_start_idx']
            test_end = result['test_end_idx']
            predictions = result['predictions']
            
            all_predictions.extend(predictions)
            all_test_indices.extend(range(test_start, test_end))
        
        # 转换为数组
        all_predictions = np.array(all_predictions)
        all_test_indices = np.array(all_test_indices)
        
        # 提取对应的价格和标签
        test_bid_prices = bid_price_1[all_test_indices]
        test_ask_prices = ask_price_1[all_test_indices]
        test_labels = true_labels[all_test_indices]
        
        # 执行回测
        results = self.backtest(
            predictions=all_predictions,
            true_labels=test_labels,
            bid_price_1=test_bid_prices,
            ask_price_1=test_ask_prices
        )
        
        return results
    
    def generate_pnl_report(
        self,
        backtest_results: Dict[str, Any],
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        生成P&L详细报告
        
        Args:
            backtest_results: 回测结果字典
            output_path: 输出CSV路径(可选)
        
        Returns:
            report_df: 报告DataFrame
        """
        if not backtest_results or 'pnl_array' not in backtest_results:
            logger.warning("回测结果为空")
            return pd.DataFrame()
        
        # 构造报告DataFrame
        report_data = {
            'time_idx': np.arange(len(backtest_results['pnl_array'])),
            'prediction': backtest_results['predictions'],
            'true_label': backtest_results['true_labels'],
            'pnl': backtest_results['pnl_array'],
            'cumulative_pnl': backtest_results['cumulative_pnl']
        }
        
        report_df = pd.DataFrame(report_data)
        
        # 保存到CSV
        if output_path:
            report_df.to_csv(output_path, index=False)
            logger.info(f"P&L报告已保存至: {output_path}")
        
        return report_df


if __name__ == '__main__':
    # 测试代码
    print("=" * 60)
    print("P&L回测模块测试")
    print("=" * 60)
    
    # 构造测试数据
    np.random.seed(42)
    n_samples = 200
    
    # 模拟价格序列
    bid_prices = np.random.uniform(100, 110, n_samples)
    ask_prices = bid_prices + np.random.uniform(0.1, 0.5, n_samples)
    
    # 模拟标签和预测
    true_labels = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    predictions = true_labels.copy()
    
    # 添加一些错误预测(20%错误率)
    error_mask = np.random.random(n_samples) < 0.2
    predictions[error_mask] = 1 - predictions[error_mask]
    
    time_second = np.arange(n_samples)
    
    # 测试1: 基本回测
    print("\n测试1: 基本回测")
    backtester = PnLBacktester(traded_time=10)
    results = backtester.backtest(
        predictions=predictions,
        true_labels=true_labels,
        bid_price_1=bid_prices,
        ask_price_1=ask_prices,
        time_second_basic=time_second
    )
    
    print(f"\n回测指标:")
    print(f"  总盈亏: {results['total_pnl']:.4f}")
    print(f"  准确率: {results['accuracy']:.4f}")
    print(f"  交易次数: {results['trade_count']}")
    print(f"  胜率: {results['win_rate']:.4f}")
    
    # 测试2: 生成报告
    print("\n测试2: 生成P&L报告")
    report_df = backtester.generate_pnl_report(results)
    print(f"\n报告DataFrame(前10行):")
    print(report_df.head(10))
    
    print(f"\n报告统计:")
    print(report_df.describe())
    
    # 测试3: 滚动窗口回测
    print("\n测试3: 滚动窗口回测")
    
    # 模拟滚动窗口结果
    rolling_results = []
    window_size = 50
    pred_window = 10
    
    for i in range(0, n_samples - window_size - pred_window, pred_window):
        test_start = i + window_size
        test_end = test_start + pred_window
        
        rolling_results.append({
            'window_idx': len(rolling_results),
            'test_start_idx': test_start,
            'test_end_idx': test_end,
            'predictions': predictions[test_start:test_end]
        })
    
    aggregated_results = backtester.backtest_rolling_windows(
        rolling_results=rolling_results,
        bid_price_1=bid_prices,
        ask_price_1=ask_prices,
        true_labels=true_labels
    )
    
    print(f"\n滚动窗口回测结果:")
    print(f"  窗口数: {len(rolling_results)}")
    print(f"  总盈亏: {aggregated_results['total_pnl']:.4f}")
    print(f"  准确率: {aggregated_results['accuracy']:.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
