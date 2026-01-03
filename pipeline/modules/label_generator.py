"""
标签生成器模块

功能: 根据未来价格走势生成交易标签
- 基于10秒预测窗口判断是否存在套利机会
- 标签逻辑: 如果当前买一价在未来10秒内能被卖一价击穿,则label=1
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LabelGenerator:
    """
    标签生成器类
    
    根据设计文档第5.4节"标签生成逻辑":
    - 预测窗口: traded_time = 10秒
    - 标签逻辑: if bid_price_1[t] > min(ask_price_1[t:t+10]) → label=1
    - 边界处理: 最后10秒与终盘价格比较或剔除
    """
    
    def __init__(self, traded_time: int = 10):
        """
        初始化标签生成器
        
        Args:
            traded_time: 预测时间窗口(秒),默认10秒
        """
        self.traded_time = traded_time
        logger.info(f"LabelGenerator初始化: traded_time={traded_time}秒")
    
    def generate_labels(
        self,
        bid_price_1: np.ndarray,
        ask_price_1: np.ndarray,
        time_second_basic: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        生成交易标签
        
        Args:
            bid_price_1: 买一价数组 (shape: [N,])
            ask_price_1: 卖一价数组 (shape: [N,])
            time_second_basic: 时间基准数组(可选,用于日志输出)
        
        Returns:
            labels: 标签数组 (shape: [N,]), 取值0或1
            
        标签逻辑:
        - label=1: 存在套利机会,bid_price_1[t] > min(ask_price_1[t:t+traded_time])
        - label=0: 不存在套利机会
        
        边界处理:
        - 最后traded_time秒的样本标签设为0(无法预测未来)
        """
        n_samples = len(bid_price_1)
        
        # 输入验证
        if len(ask_price_1) != n_samples:
            raise ValueError(
                f"bid_price_1和ask_price_1长度不一致: "
                f"{n_samples} vs {len(ask_price_1)}"
            )
        
        if n_samples == 0:
            logger.warning("输入数组为空,返回空标签数组")
            return np.array([])
        
        # 初始化标签数组
        labels = np.zeros(n_samples, dtype=int)
        
        # 计算有效样本数(排除最后traded_time秒)
        valid_samples = max(0, n_samples - self.traded_time)
        
        if valid_samples == 0:
            logger.warning(
                f"数据长度({n_samples})不足以生成标签"
                f"(需要>{self.traded_time}秒)"
            )
            return labels
        
        # 生成标签
        label_1_count = 0
        label_0_count = 0
        
        for t in range(valid_samples):
            # 获取未来traded_time秒内的最低ask价
            future_window_end = min(t + self.traded_time, n_samples)
            future_ask_prices = ask_price_1[t:future_window_end]
            
            # 处理空窗口或全为0/NaN的情况
            valid_future_prices = future_ask_prices[
                (future_ask_prices > 0) & (~np.isnan(future_ask_prices))
            ]
            
            if len(valid_future_prices) == 0:
                # 无有效未来价格,标签为0
                labels[t] = 0
                label_0_count += 1
                continue
            
            min_future_ask = np.min(valid_future_prices)
            current_bid = bid_price_1[t]
            
            # 判断是否存在套利机会
            # 如果当前买一价 > 未来最低卖一价,则存在套利空间
            if current_bid > min_future_ask:
                labels[t] = 1
                label_1_count += 1
            else:
                labels[t] = 0
                label_0_count += 1
        
        # 最后traded_time秒的标签保持为0
        boundary_samples = n_samples - valid_samples
        
        # 统计信息
        logger.info(f"标签生成完成:")
        logger.info(f"  总样本数: {n_samples}")
        logger.info(f"  有效样本数: {valid_samples}")
        logger.info(f"  边界样本数(label=0): {boundary_samples}")
        logger.info(f"  Label=1: {label_1_count} ({label_1_count/valid_samples*100:.2f}%)")
        logger.info(f"  Label=0: {label_0_count} ({label_0_count/valid_samples*100:.2f}%)")
        
        return labels
    
    def generate_labels_with_time_filter(
        self,
        df: pd.DataFrame,
        bid_price_col: str = 'bid_price_1',
        ask_price_col: str = 'ask_price_1',
        time_col: str = 'time_second_basic'
    ) -> pd.Series:
        """
        从DataFrame生成标签(带时间过滤)
        
        Args:
            df: 包含价格和时间信息的DataFrame
            bid_price_col: 买一价列名
            ask_price_col: 卖一价列名
            time_col: 时间基准列名
        
        Returns:
            labels: 标签Series
        """
        if df.empty:
            logger.warning("输入DataFrame为空")
            return pd.Series([], dtype=int)
        
        # 验证列存在
        required_cols = [bid_price_col, ask_price_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"DataFrame缺少列: {missing_cols}")
        
        # 提取数组
        bid_price_1 = df[bid_price_col].values
        ask_price_1 = df[ask_price_col].values
        time_second_basic = df[time_col].values if time_col in df.columns else None
        
        # 生成标签
        labels = self.generate_labels(
            bid_price_1=bid_price_1,
            ask_price_1=ask_price_1,
            time_second_basic=time_second_basic
        )
        
        return pd.Series(labels, index=df.index, name='label')
    
    def validate_labels(
        self,
        labels: np.ndarray,
        bid_price_1: np.ndarray,
        ask_price_1: np.ndarray
    ) -> dict:
        """
        验证标签质量
        
        Args:
            labels: 标签数组
            bid_price_1: 买一价数组
            ask_price_1: 卖一价数组
        
        Returns:
            validation_report: 验证报告字典
        """
        report = {
            'total_samples': len(labels),
            'label_1_count': np.sum(labels == 1),
            'label_0_count': np.sum(labels == 0),
            'label_distribution': {},
            'price_spread_stats': {},
            'validation_passed': True,
            'issues': []
        }
        
        # 标签分布
        unique_labels, counts = np.unique(labels, return_counts=True)
        report['label_distribution'] = dict(zip(unique_labels.tolist(), counts.tolist()))
        
        # 检查标签值是否仅为0或1
        if not np.all(np.isin(labels, [0, 1])):
            report['validation_passed'] = False
            report['issues'].append("标签包含0和1以外的值")
        
        # 价差统计
        valid_indices = (bid_price_1 > 0) & (ask_price_1 > 0)
        if np.any(valid_indices):
            spreads = ask_price_1[valid_indices] - bid_price_1[valid_indices]
            report['price_spread_stats'] = {
                'mean': float(np.mean(spreads)),
                'median': float(np.median(spreads)),
                'std': float(np.std(spreads)),
                'min': float(np.min(spreads)),
                'max': float(np.max(spreads))
            }
            
            # 检查是否存在负价差(异常情况)
            if np.any(spreads < 0):
                report['validation_passed'] = False
                report['issues'].append(
                    f"存在{np.sum(spreads < 0)}个负价差样本(买价>卖价)"
                )
        
        # 检查标签不平衡
        if report['label_1_count'] > 0:
            label_ratio = report['label_1_count'] / report['total_samples']
            if label_ratio < 0.01 or label_ratio > 0.99:
                report['issues'].append(
                    f"标签严重不平衡: label=1占比{label_ratio*100:.2f}%"
                )
        
        logger.info(f"标签验证完成: {report}")
        
        return report


# 便捷函数
def generate_traded_label(
    bid_price_1: np.ndarray,
    ask_price_1: np.ndarray,
    time_second_basic: Optional[np.ndarray] = None,
    traded_time: int = 10
) -> np.ndarray:
    """
    便捷函数: 生成traded_label
    
    与原项目Trade_Test_Builder.ipynb中的traded_label函数兼容
    
    Args:
        bid_price_1: 买一价数组
        ask_price_1: 卖一价数组
        time_second_basic: 时间基准数组(可选)
        traded_time: 预测时间窗口(秒),默认10
    
    Returns:
        labels: 标签数组
    """
    generator = LabelGenerator(traded_time=traded_time)
    return generator.generate_labels(
        bid_price_1=bid_price_1,
        ask_price_1=ask_price_1,
        time_second_basic=time_second_basic
    )


if __name__ == '__main__':
    # 测试代码
    print("=" * 60)
    print("标签生成器模块测试")
    print("=" * 60)
    
    # 构造测试数据
    n_samples = 100
    np.random.seed(42)
    
    # 模拟价格序列(卖价略高于买价)
    bid_prices = np.random.uniform(100, 110, n_samples)
    ask_prices = bid_prices + np.random.uniform(0.1, 0.5, n_samples)
    
    # 人为制造一些套利机会(未来价格下跌)
    for i in range(0, n_samples - 20, 20):
        ask_prices[i+5:i+15] = ask_prices[i] - 0.3
    
    time_second = np.arange(n_samples)
    
    # 测试1: 基本标签生成
    print("\n测试1: 基本标签生成(traded_time=10)")
    generator = LabelGenerator(traded_time=10)
    labels = generator.generate_labels(bid_prices, ask_prices, time_second)
    
    print(f"\n标签统计:")
    print(f"  Label=1: {np.sum(labels == 1)}")
    print(f"  Label=0: {np.sum(labels == 0)}")
    print(f"  前20个标签: {labels[:20]}")
    
    # 测试2: DataFrame输入
    print("\n测试2: DataFrame输入")
    df = pd.DataFrame({
        'bid_price_1': bid_prices,
        'ask_price_1': ask_prices,
        'time_second_basic': time_second
    })
    labels_series = generator.generate_labels_with_time_filter(df)
    print(f"  生成标签数: {len(labels_series)}")
    
    # 测试3: 标签验证
    print("\n测试3: 标签验证")
    validation_report = generator.validate_labels(labels, bid_prices, ask_prices)
    print(f"  验证通过: {validation_report['validation_passed']}")
    print(f"  价差统计: {validation_report['price_spread_stats']}")
    
    # 测试4: 边界情况
    print("\n测试4: 边界情况(短序列)")
    short_bid = np.array([100.5, 100.6, 100.7])
    short_ask = np.array([101.0, 101.1, 101.2])
    short_labels = generator.generate_labels(short_bid, short_ask)
    print(f"  短序列标签: {short_labels}")
    
    # 测试5: 便捷函数
    print("\n测试5: 便捷函数")
    labels_func = generate_traded_label(
        bid_prices[:50],
        ask_prices[:50],
        traded_time=10
    )
    print(f"  便捷函数生成标签数: {len(labels_func)}")
    print(f"  Label=1占比: {np.sum(labels_func == 1) / len(labels_func) * 100:.2f}%")
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
