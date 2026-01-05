"""
可视化器 - 生成各类分析图表
按照开源项目的可视化逻辑实现
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
from typing import Dict, List
from datetime import datetime

logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """
    可视化器类
    生成特征分布、标签平衡性、时间序列趋势等分析图表
    """
    
    def __init__(self, output_dir: str = "./output/visualizations"):
        """
        初始化可视化器
        
        Args:
            output_dir: 可视化输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置绘图风格
        sns.set_style("whitegrid")
        
        logger.info(f"Visualizer initialized with output_dir={output_dir}")
    
    def plot_snapshot_frequency(self, snapshots: List[Dict]):
        """
        绘制快照统计图
        显示每分钟的快照生成频率
        """
        logger.info("Generating snapshot frequency plot...")
        
        if len(snapshots) == 0:
            logger.warning("No snapshots to plot")
            return
        
        # 提取时间戳
        timestamps = [s['timestamp'] for s in snapshots if s['timestamp']]
        
        if len(timestamps) == 0:
            return
        
        # 按分钟聚合
        minute_counts = {}
        for ts in timestamps:
            minute_key = ts.replace(second=0, microsecond=0)
            minute_counts[minute_key] = minute_counts.get(minute_key, 0) + 1
        
        # 转换为列表
        minutes = sorted(minute_counts.keys())
        counts = [minute_counts[m] for m in minutes]
        
        # 绘图
        plt.figure(figsize=(18, 6))
        plt.plot(range(len(minutes)), counts, '-o', markersize=2, linewidth=1)
        plt.xlabel('Time Index', fontsize=15)
        plt.ylabel('Snapshots per Minute', fontsize=15)
        plt.title('Snapshot Frequency Over Time', fontsize=16)
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, 'snapshot_frequency.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Snapshot frequency plot saved: {filepath}")
    
    def plot_label_distribution(self, labels: np.ndarray):
        """
        绘制标签分布图（饼图 + 柱状图）
        """
        logger.info("Generating label distribution plot...")
        
        if len(labels) == 0:
            logger.warning("No labels to plot")
            return
        
        label_0_count = np.sum(labels == 0)
        label_1_count = np.sum(labels == 1)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 饼图
        labels_text = ['Label 0 (Not Tradable)', 'Label 1 (Tradable)']
        sizes = [label_0_count, label_1_count]
        colors = ['#ff9999', '#66b3ff']
        explode = (0.05, 0.05)
        
        ax1.pie(sizes, explode=explode, labels=labels_text, colors=colors,
                autopct='%1.1f%%', shadow=True, startangle=90)
        ax1.set_title('Label Distribution (Pie Chart)', fontsize=14)
        
        # 柱状图
        ax2.bar(['Label 0', 'Label 1'], sizes, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Count', fontsize=13)
        ax2.set_title('Label Distribution (Bar Chart)', fontsize=14)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, v in enumerate(sizes):
            ax2.text(i, v + max(sizes)*0.01, str(v), ha='center', va='bottom', fontsize=11)
        
        filepath = os.path.join(self.output_dir, 'label_distribution.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Label distribution plot saved: {filepath}")
    
    def plot_price_trend_features(self, features: Dict[str, np.ndarray], 
                                   sample_indices: List[int] = [0, 9, 14, 19, 24, 29]):
        """
        绘制涨跌特征趋势图
        选取若干代表性时间窗口进行可视化
        """
        logger.info("Generating price trend features plot...")
        
        plt.figure(figsize=(18, 6))
        
        colors = ['r', 'orange', 'y', 'g', 'b', 'purple']
        
        for idx, feature_idx in enumerate(sample_indices):
            feature_name = f'rise_ratio_ask_{feature_idx+1}'
            if feature_name in features:
                values = features[feature_name]
                # 只绘制前1000个点以避免过于密集
                plot_values = values[:min(1000, len(values))]
                plt.plot(plot_values, label=f'Window {feature_idx+1}', 
                        color=colors[idx % len(colors)], linewidth=1, alpha=0.7)
        
        plt.xlabel('Time Index', fontsize=15)
        plt.ylabel('Price Change Ratio (%)', fontsize=15)
        plt.title('Price Rise/Fall Features Trend', fontsize=16)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, 'price_trend_features.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Price trend features plot saved: {filepath}")
    
    def plot_feature_correlation(self, features: Dict[str, np.ndarray], labels: np.ndarray):
        """
        绘制特征相关性矩阵（热力图）
        """
        logger.info("Generating feature correlation matrix...")
        
        # 构建特征DataFrame
        feature_df = pd.DataFrame(features)
        
        # 只绘制前30个特征（涨跌特征），避免矩阵过大
        if len(feature_df.columns) > 30:
            feature_df = feature_df.iloc[:, :30]
        
        # 计算相关性矩阵
        corr_matrix = feature_df.corr()
        
        # 绘制热力图
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix (Price Features)', fontsize=16)
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, 'feature_correlation.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Feature correlation matrix saved: {filepath}")
    
    def plot_feature_label_correlation(self, features: Dict[str, np.ndarray], labels: np.ndarray):
        """
        绘制特征与标签的相关性（柱状图）
        """
        logger.info("Generating feature-label correlation plot...")
        
        correlations = []
        feature_names = []
        
        # 计算每个特征与标签的相关系数
        for feature_name, feature_values in list(features.items())[:30]:  # 只取前30个
            if len(feature_values) == len(labels):
                corr = np.corrcoef(feature_values, labels)[0, 1]
                correlations.append(corr)
                feature_names.append(feature_name.replace('rise_ratio_ask_', 'F'))
        
        # 绘图
        plt.figure(figsize=(18, 6))
        x_pos = np.arange(len(feature_names))
        colors = ['r' if c < 0 else 'g' for c in correlations]
        
        plt.bar(x_pos, correlations, color=colors, alpha=0.6, edgecolor='black')
        plt.xlabel('Feature Index', fontsize=15)
        plt.ylabel('Correlation with Label', fontsize=15)
        plt.title('Feature-Label Correlation', fontsize=16)
        plt.xticks(x_pos[::2], feature_names[::2], rotation=45)
        plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        plt.grid(True, alpha=0.3, axis='y')
        
        filepath = os.path.join(self.output_dir, 'feature_label_correlation.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Feature-label correlation plot saved: {filepath}")
    
    def generate_all_plots(self, snapshots: List[Dict], 
                           features: Dict[str, np.ndarray], 
                           labels: np.ndarray):
        """
        生成所有可视化图表
        """
        logger.info("Generating all visualization plots...")
        
        self.plot_snapshot_frequency(snapshots)
        self.plot_label_distribution(labels)
        self.plot_price_trend_features(features)
        self.plot_feature_correlation(features, labels)
        self.plot_feature_label_correlation(features, labels)
        
        logger.info("All visualization plots generated successfully")
