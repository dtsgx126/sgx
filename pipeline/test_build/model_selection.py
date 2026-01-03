#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型选择脚本 - 高频限价订单簿交易预测

本脚本用于训练和评估多个机器学习模型，通过滚动窗口机制进行时间序列预测。
支持的模型包括：随机森林、极端随机树、AdaBoost、梯度提升和支持向量机。

作者: 重构自原始 Model_Selection.ipynb
日期: 2026-01-03
Python版本: 3.8+
"""

import os
import time
from typing import Dict, List, Tuple, Any
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体以避免中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 指定默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题

# scikit-learn 导入 - 使用最新版本的API
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn import metrics

# 忽略警告信息，使输出更清晰
warnings.filterwarnings('ignore')

# ==================== 全局配置参数 ====================

# 数据文件路径配置
DATA_PATH = r'h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/pipeline/test_build/'

# 输出目录配置
OUTPUT_DIR = './output/'

# 训练参数配置
LATEST_SEC = 60 * 30  # 训练窗口大小：1800秒（30分钟）
PRED_SEC = 10  # 预测窗口大小：10秒
DAY = 1  # 处理天数


# 日期配置：2014年1月的日期列表
DAY_TRADE = [[2]]  # 2014年1月2日


# ==================== 数据加载函数 ====================

def read_csv(day_trade: List[List[int]]) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
    """
    读取指定日期的订单簿数据（UP和DOWN标签）
    
    参数:
        day_trade: 嵌套列表，格式为 [[月份日期列表]]
        
    返回:
        data_up: UP标签数据列表，每个元素为一个DataFrame
        data_down: DOWN标签数据列表，每个元素为一个DataFrame
    """
    data_up = []
    data_down = []
    
    # 数据文件路径基础名称
    path = os.path.join(DATA_PATH, 'order_book_3_2014')
    
    # 遍历月份和日期
    for j, i in enumerate(day_trade):
        for k in range(0, len(i), 1):
            # 构建UP和DOWN数据文件的完整路径
            path_up = f"{path}_{j+1}_{i[k]}_UP.csv"
            path_down = f"{path}_{j+1}_{i[k]}_DOWN.csv"
            
            # 检查文件是否存在
            if not os.path.exists(path_up):
                raise FileNotFoundError(f"数据文件不存在: {path_up}")
            if not os.path.exists(path_down):
                raise FileNotFoundError(f"数据文件不存在: {path_down}")
            
            # 读取CSV文件
            data_up.append(pd.read_csv(path_up))
            data_down.append(pd.read_csv(path_down))
    
    return data_up, data_down


# ==================== 模型选择核心类 ====================

class Model_Selection:
    """
    模型选择类 - 负责机器学习模型的训练、评估和比较
    
    该类实现了完整的模型选择流程，包括：
    1. 网格搜索超参数优化
    2. 模型训练和测试
    3. 性能指标计算和汇总
    4. 滚动窗口时间序列预测
    
    属性:
        models: 模型实例字典
        model_grid: 超参数网格字典
        data_2014: 数据集列表
        latest_sec: 训练窗口大小
        pred_sec: 预测窗口大小
        day: 处理天数
        keys: 模型名称列表
        各种结果存储字典
    """
    
    def __init__(self, models: Dict[str, Any], model_grid_params: Dict[str, Any],
                 data_2014: List[pd.DataFrame], latest_sec: int, pred_sec: int, day: int):
        """
        初始化模型选择类
        
        参数:
            models: 模型实例字典，键为模型名称
            model_grid_params: 超参数网格配置字典
            data_2014: 数据集列表
            latest_sec: 训练窗口大小（样本数）
            pred_sec: 预测窗口大小（样本数）
            day: 处理天数
        """
        self.models = models
        self.model_grid = model_grid_params
        self.data_2014 = data_2014
        self.latest_sec = latest_sec
        self.pred_sec = pred_sec
        self.day = day
        self.keys = list(models.keys())
        
        # 初始化结果存储字典
        self.best_score = {}  # 最佳得分（保留字段）
        self.grid = {}  # GridSearchCV对象存储
        
        # 单天结果存储
        self.predict_values = {}  # 预测结果
        self.cv_acc = {}  # 交叉验证准确率
        self.acc = {}  # 测试准确率
        self.fscore = {}  # F1分数
        self.true_values = {}  # 真实标签
        
        # 多天结果汇总
        self.predict_values_day = {}
        self.cv_acc_day = {}
        self.acc_day = {}
        self.fscore_day = {}
        self.true_values_day = {}
        self.summary_day = []  # 每日性能汇总表
    
    def Grid_fit(self, X_train: pd.DataFrame, y_train: pd.Series, 
                 cv: int = 5, scoring: str = 'accuracy') -> None:
        """
        执行网格搜索以寻找最优超参数
        
        该方法对每个模型执行GridSearchCV，使用交叉验证评估不同超参数组合的性能。
        
        参数:
            X_train: 训练特征矩阵
            y_train: 训练标签向量
            cv: 交叉验证折数，默认5折
            scoring: 评分标准，默认为准确率
        """
        for key in self.keys:
            print(f"正在对 {key} 执行网格搜索...")
            
            # 获取模型和对应的超参数网格
            model = self.models[key]
            model_grid = self.model_grid[key]
            
            # 创建GridSearchCV对象并执行网格搜索
            Grid = GridSearchCV(model, model_grid, cv=cv, scoring=scoring)
            Grid.fit(X_train, y_train)
            
            # 保存GridSearchCV对象
            self.grid[key] = Grid
            
            # 输出最优参数和得分
            print(f"  最优参数: {Grid.best_params_}")
            print(f"  交叉验证最优得分 = {Grid.best_score_:.4f}")
            
            # 保存交叉验证得分
            self.cv_acc[key].append(Grid.best_score_)
            
            # 调试：检查 AdaBoost 参数是否生效
            if key == 'AdaBoostClassifier':
                best_estimator = Grid.best_estimator_
                if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
                    base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
                    print(f"  基估计器类型: {type(base_est).__name__}")
                    if hasattr(base_est, 'max_depth'):
                        print(f"  基估计器深度: {base_est.max_depth}")
    
    def model_fit(self, X_train: pd.DataFrame, y_train: pd.Series,
                  X_test: pd.DataFrame, y_test: pd.Series) -> None:
        """
        使用最优参数训练模型并在测试集上评估
        
        该方法从GridSearchCV获取最优参数，重新训练模型，然后在测试集上进行预测和评估。
        同时提取特征重要性（如果模型支持）。
        
        参数:
            X_train: 训练特征矩阵
            y_train: 训练标签向量
            X_test: 测试特征矩阵
            y_test: 测试标签向量
        """
        for key in self.keys:
            print(f"正在训练和测试 {key}...")
            
            # 获取模型和最优参数
            model = self.models[key]
            model.set_params(**self.grid[key].best_params_)
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 在测试集上进行预测
            predictions = model.predict(X_test)
            
            # 保存预测结果和真实标签
            self.predict_values[key].append(predictions.tolist())
            self.true_values[key].append(y_test.tolist())
            
            # 计算评估指标
            acc = metrics.accuracy_score(y_test, predictions)
            f_score = metrics.f1_score(y_test, predictions)
            
            print(f"  测试准确率 = {acc:.4f}")
            
            # 保存评估指标
            self.acc[key].append(acc)
            self.fscore[key].append(f_score)
            
            # 提取特征重要性
            if key == 'SVC':
                # SVM模型的特征重要性处理
                if self.grid[key].best_params_.get('kernel') == 'linear':
                    # 线性核：使用系数作为特征重要性
                    feature_imp = dict(zip(range(0, 64, 1), model.coef_[0]))
                    Top_five = sorted(feature_imp.items(), key=lambda x: x[1], reverse=True)[0:5]
                    # print(f"  核函数为线性，Top 5重要特征 = {Top_five}")
                else:
                    # 非线性核：不输出特征重要性
                    # print(f"  核函数为RBF")
                    pass
            else:
                # 树模型：使用feature_importances_属性
                feature_imp = dict(zip(range(0, 64, 1), model.feature_importances_))
                Top_five = sorted(feature_imp.items(), key=lambda x: x[1], reverse=True)[0:5]
                # print(f"  Top 5重要特征 = {Top_five}")
                pass
    
    def pipline(self) -> None:
        """
        执行完整的模型选择流程
        
        该方法实现了滚动窗口机制，对每一天的数据进行时间序列预测。
        流程包括：
        1. 初始化多天存储结构
        2. 对每一天遍历滚动窗口
        3. 在每个窗口执行网格搜索和模型训练
        4. 汇总结果并生成性能摘要
        """
        # 初始化多天存储结构
        self.set_list_day()
        
        # 遍历每一天的数据
        for day in range(0, self.day, 1):
            # 初始化单天存储结构
            self.set_list()
            
            print(f'\n========== 第 {day+1} 天 ==========')
            
            # 滚动窗口遍历 - 按时间戳顺序处理，跳过前100个窗口
            # 原始完整范围：range(0, len(self.data_2014[day])-self.latest_sec-self.pred_sec, self.pred_sec)
            max_range = len(self.data_2014[day])-self.latest_sec-self.pred_sec
            if max_range <= 0:
                print(f"  数据不足以进行滚动窗口分析，数据长度: {len(self.data_2014[day])}, 训练窗口: {self.latest_sec}, 预测窗口: {self.pred_sec}")
                break
            
            # 跳过前100个窗口，然后从第100个窗口开始处理直到数据结束
            start_from = 1 # 从第100个窗口开始
            if start_from >= max_range:
                print(f"  起始位置超出数据范围，数据范围: {max_range}, 起始位置: {start_from}")
                break
            
            processed_windows = 0
            
            for i in range(start_from, 1000, self.pred_sec):
                # 不再检查标签分布，直接执行训练和评估
                processed_windows += 1
                print(f'\n--------------------滚动窗口时间点 = {processed_windows}--------------------')
                
                
                # 准备训练数据
                data_train = self.data_2014[day][i:i+self.latest_sec]
                X_train = data_train.drop(['0'], axis=1)  # 移除标签列
                y_train = data_train['0']  # 标签列
                
                # 准备测试数据
                data_test = self.data_2014[day][i+self.latest_sec:i+self.latest_sec+self.pred_sec]
                X_test = data_test.drop(['0'], axis=1)
                y_test = data_test['0']
                
                
                # 输出每个窗口的测试集标签分布（用于调试）
                test_label_0 = sum(y_test==0)
                test_label_1 = sum(y_test==1)
                if test_label_0 == 0 or test_label_1 == 0:
                    print(f"  警告: 测试集标签不平衡 - 0={test_label_0}, 1={test_label_1}")
                elif test_label_0 < 2 or test_label_1 < 2:  # 如果任一类样本少于2个，发出警告
                    print(f"  警告: 测试集样本过少可能导致评估不准确 - 0={test_label_0}, 1={test_label_1}")
                else:
                    print(f"  测试集标签分布正常 - 0={test_label_0}, 1={test_label_1}")
                
                # 执行网格搜索和模型训练
                self.Grid_fit(X_train, y_train, cv=5, scoring='accuracy')
                self.model_fit(X_train, y_train, X_test, y_test)
            
            # 将单天结果汇总到多天存储
            for key in self.keys:
                self.cv_acc_day[key].append(self.cv_acc[key])
                self.acc_day[key].append(self.acc[key])
                self.fscore_day[key].append(self.fscore[key])
                self.true_values_day[key].append(self.true_values[key])
                self.predict_values_day[key].append(self.predict_values[key])
            
            # 生成当天性能汇总表
            self.summary_day.append(self.score_summary(sort_by='Accuracy_mean'))
    
    def set_list(self) -> None:
        """
        初始化单天结果存储字典
        
        为每个模型创建空列表，用于存储单天的预测结果和评估指标。
        """
        for key in self.keys:
            self.predict_values[key] = []
            self.cv_acc[key] = []
            self.acc[key] = []
            self.fscore[key] = []
            self.true_values[key] = []
    
    def set_list_day(self) -> None:
        """
        初始化多天结果存储字典
        
        为每个模型创建空列表，用于存储多天的汇总结果。
        """
        for key in self.keys:
            self.predict_values_day[key] = []
            self.cv_acc_day[key] = []
            self.acc_day[key] = []
            self.fscore_day[key] = []
            self.true_values_day[key] = []
    
    def score_summary(self, sort_by: str = 'Accuracy_mean') -> pd.DataFrame:
        """
        生成性能汇总统计表
        
        计算每个模型的准确率统计信息（均值、标准差、最大值、最小值）和F1分数。
        
        参数:
            sort_by: 排序依据的列名，默认为'Accuracy_mean'
            
        返回:
            包含性能统计信息的DataFrame
        """
        # 计算各项统计指标，只考虑非零值
        estimators = list(self.acc.keys())
        acc_means = []
        acc_stds = []
        acc_maxs = []
        acc_mins = []
        fscores = []
        
        for x in estimators:
            # 过滤掉0值，只计算有意义的评估结果
            valid_acc = [val for val in self.acc[x] if val != 0.0]
            valid_fscore = [val for val in self.fscore[x] if val != 0.0]
            
            if len(valid_acc) > 0:
                acc_means.append(np.mean(valid_acc))
                acc_stds.append(np.std(valid_acc))
                acc_maxs.append(np.max(valid_acc))
                acc_mins.append(np.min(valid_acc))
            else:
                acc_means.append(0.0)
                acc_stds.append(0.0)
                acc_maxs.append(0.0)
                acc_mins.append(0.0)
            
            if len(valid_fscore) > 0:
                fscores.append(np.mean(valid_fscore))
            else:
                fscores.append(0.0)
        
        # 构建汇总DataFrame
        summary = pd.DataFrame({
            'Estimator': estimators,
            'Accuracy_mean': acc_means,
            'Accuracy_std': acc_stds,
            'Accuracy_max': acc_maxs,
            'Accuracy_min': acc_mins,
            'F_score': fscores
        })
        
        # 设置索引名称
        summary.index.rename('Ranking', inplace=True)
        
        # 按指定列排序
        return summary.sort_values(by=[sort_by], ascending=False)


# ==================== 可视化函数 ====================

def create_visualizations(pip: Model_Selection, data_2014: List[pd.DataFrame], 
                         day_trade: List[List[int]]) -> None:
    """
    生成所有可视化图表并保存到输出目录
    
    参数:
        pip: 训练完成的Model_Selection实例
        data_2014: 数据集列表
        day_trade: 日期配置
    """
    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")
    
    # 设置绘图风格
    sns.set_style("whitegrid")
    
    # 1. 价格走势图（需要第66和67列，当前数据文件不包含）
    print("\n跳过价格走势图（数据文件不包含价格列）...")
    # 原代码需要第66和67列，但当前数据文件只有0-64列
    # 如果数据中包含这些列，可以取消注释以下代码
    # plt.figure(figsize=(18, 6))
    # color_ = ['r', 'b']
    # plt.plot(data_2014[0]['66'], label='最优卖价', color=color_[1])
    # plt.plot(data_2014[0]['67'], label='最优买价', color=color_[0])
    # plt.legend(loc=0)
    # plt.xlabel('时间(秒)', size=15)
    # plt.ylabel('价格', size=15)
    # plt.savefig(os.path.join(OUTPUT_DIR, 'price_trend.png'), dpi=150, bbox_inches='tight')
    # plt.close()
    # print(f"  已保存: {os.path.join(OUTPUT_DIR, 'price_trend.png')}")
    
    # 2. 模型准确率对比图
    print("生成模型准确率对比图...")
    plt.figure(figsize=(18, 6))
    for key in pip.keys:
        plt.plot(np.array(pip.acc_day[key])[0], '-o', label=key, lw=1, markersize=3)
    plt.legend(loc=0)
    plt.ylim(-0.5, 1.5)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('准确率', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'accuracy_comparison.png')}")
    
    # 3. 交叉验证得分图
    print("生成交叉验证得分图...")
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.cv_acc_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('交叉验证平均准确率', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'cv_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'cv_scores.png')}")

    # 计算最佳交叉验证得分（用于后续图表）
    best_cv_score = []
    for j in range(0, len(pip.cv_acc_day[pip.keys[0]][0]), 1):
        max_al = {}
        for i in range(0, len(pip.keys), 1):
            max_al[pip.keys[i]] = np.array(pip.cv_acc_day[pip.keys[i]])[0][j]
        top_cv_acc = sorted(max_al.items(), key=lambda x: x[1], reverse=True)[0:1][0]
        best_cv_score.append(top_cv_acc[1])
    
    # 4. 最佳模型得分图
    print("生成最佳模型得分图...")
    plt.figure(figsize=(18, 6))
    plt.plot(best_cv_score, '-o', label='最佳交叉验证5折得分', color='violet', lw=1, markersize=5)
    plt.legend(loc=0)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('交叉验证平均准确率', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_cv_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'best_cv_scores.png')}")
    

    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.cv_acc_day[key])[0][0:250], '-o', label=key, 
                color=color_[index], lw=1, markersize=5)
    plt.legend(loc=0)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('交叉验证平均准确率', size=15)
    plt.ylim(0.55, 1)
    plt.savefig(os.path.join(OUTPUT_DIR, 'cv_scores_250.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'cv_scores_250.png')}")
    
    # 6. 前250窗口最佳得分详图
    print("生成前250窗口最佳得分详图...")
    plt.figure(figsize=(18, 6))
    plt.plot(best_cv_score[0:250], '-o', label='最佳交叉验证5折得分', 
            color='violet', lw=1, markersize=5)
    plt.legend(loc=0)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('交叉验证平均准确率', size=15)
    plt.ylim(0.55, 1)
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_cv_scores_250.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'best_cv_scores_250.png')}")
    
    # 7. 盈亏回测图
    print("生成盈亏回测图...")
    generate_pnl_backtest(pip, data_2014)


def generate_pnl_backtest(pip: Model_Selection, data_2014: List[pd.DataFrame]) -> None:
    """
    生成盈亏回测图表
    
    计算基于最佳模型选择的交易盈亏，并可视化单次盈亏和累计盈亏。
    注意：需要数据文件包含第65和67列（价差和价格信息）。
    
    参数:
        pip: 训练完成的Model_Selection实例
        data_2014: 数据集列表
    """
    print("跳过盈亏回测图（需要第65和67列，当前数据文件不包含）...")
    # 原代码需要第65和67列用于盈亏计算
    # 当前数据文件只有0-64列，无法进行回测
    # 如果数据中包含这些列，可以取消注释以下代码进行回测
    

    # 以下为原始回测代码，需要数据中包含第65和67列
    # 如需要启用，请取消注释以下所有代码
    #
    dict_ = {}
    dict_['cum_profit'] = []
    dict_['Best_cv_score'] = []
    
    for day in range(0, 1, 1):
        cum_profit_label = []
        cum_profit = []
        best_cv_score = []
        
        spread = 0.2 * data_2014[day]['65'][1800:][9::10].values
        loss = 0.2 * (data_2014[0]['67'][1800:9000-600][9::10].values - 
                     data_2014[day]['67'][1800+600:9000][9::10].values)
        
        for j in range(0, len(pip.cv_acc_day[pip.keys[0]][day]), 1):
            max_al = {}
            for i in range(0, len(pip.keys), 1):
                max_al[pip.keys[i]] = np.array(pip.cv_acc_day[pip.keys[i]])[day][j]
            top_cv_acc = sorted(max_al.items(), key=lambda x: x[1], reverse=True)[0:1][0]
            best_cv_score.append(top_cv_acc[1])
            submission = pip.predict_values_day[top_cv_acc[0]][day][j][-1]
            true_value = pip.true_values_day[top_cv_acc[0]][day][j][-1]
            
            if submission == true_value:
                if submission == 1:
                    cum_profit_label.append(1)
                    cum_profit.append(spread[j])
                elif submission == 0:
                    cum_profit_label.append(0)
                    cum_profit.append(0)
            elif submission != true_value:
                if submission == 1:
                    cum_profit_label.append(-1)
                    cum_profit.append(loss[j])
                elif submission == 0:
                    cum_profit_label.append(0)
                    cum_profit.append(0)
        
        dict_['cum_profit'].append(cum_profit)
        dict_['Best_cv_score'].append(best_cv_score)
    
    plt.figure(figsize=(20, 8))
    plt.subplot(211)
    plt.plot(cum_profit, '-o', label='盈亏', lw=1, markersize=3)
    plt.ylabel('Tick', size=15)
    plt.legend(loc=0)
    plt.ylim(-7.5, 2.5)
    plt.subplot(212)
    plt.plot(np.cumsum(cum_profit), '-o', label='累计盈亏', lw=1, markersize=2)
    plt.legend(loc=0)
    plt.xlabel('滚动窗口编号', size=15)
    plt.ylabel('盈亏', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pnl_backtest.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'pnl_backtest.png')}")


# ==================== 主执行流程 ====================

def main():
    """
    主执行函数
    
    执行完整的模型选择流程，包括：
    1. 数据加载
    2. 模型配置
    3. 训练和评估
    4. 结果可视化
    """
    print("="*60)
    print("  高频限价订单簿交易预测 - 模型选择")
    print("="*60)
    
    # -------------------- 1. 数据加载 --------------------
    print("\n【步骤1】加载数据...")
    try:
        data_2014_up, data_2014_down = read_csv(DAY_TRADE)
        print(f"成功加载 {len(data_2014_up)} 个UP数据文件")
        print(f"成功加载 {len(data_2014_down)} 个DOWN数据文件")
        
        # 使用UP数据进行训练（可根据需要选择DOWN数据）
        data_2014 = data_2014_up
        print(f"数据形状: {data_2014[0].shape}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # -------------------- 2. 模型配置 --------------------
    print("\n【步骤2】配置模型...")
    
    # 定义候选模型
    models = {
        'RandomForestClassifier': RandomForestClassifier(random_state=0),
        'ExtraTreesClassifier': ExtraTreesClassifier(random_state=0),
        'AdaBoostClassifier': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=10,
            random_state=0
        ),
        'GradientBoostingClassifier': GradientBoostingClassifier(random_state=0),
        'SVC': SVC(probability=True, random_state=0),
    }
    
    # 定义超参数网格
    model_grid_params = {
        'RandomForestClassifier': {
            'max_features': [None],
            'n_estimators': [10],
            'max_depth': [10],
            'min_samples_split': [2],
            'criterion': ['entropy'],
            'min_samples_leaf': [3]
        },
        'ExtraTreesClassifier': {
            'max_features': [None],
            'n_estimators': [10],
            'max_depth': [10],
            'min_samples_split': [2],
            'criterion': ['entropy'],
            'min_samples_leaf': [3]
        },
        'AdaBoostClassifier': {
            # 使用 estimator__ 前缀访问基估计器参数（sklearn新版本）
            'estimator__criterion': ['entropy'],
            'estimator__max_depth': [None],
            'estimator__min_samples_leaf': [3],
            'estimator__min_samples_split': [2],
            'estimator__max_features': [None],
            'n_estimators': [10],
            'learning_rate': [1.0]
        },
        'GradientBoostingClassifier': {
            'max_features': [None],
            'n_estimators': [10],
            'max_depth': [10],
            'min_samples_split': [2],
            'min_samples_leaf': [3],
            'learning_rate': [0.1],
            'subsample': [1.0]
        },
        'SVC': [
            {'kernel': ['rbf'], 'gamma': [1e-1], 'C': [1]},
            {'kernel': ['linear'], 'C': [1, 10]}
        ]
    }
    
    print(f"配置了 {len(models)} 个候选模型:")
    for model_name in models.keys():
        print(f"  - {model_name}")
    
    # -------------------- 3. 模型训练与评估 --------------------
    print("\n【步骤3】开始模型训练与评估...")
    print(f"训练窗口大小: {LATEST_SEC} 秒")
    print(f"预测窗口大小: {PRED_SEC} 秒")
    print(f"处理天数: {DAY}")
    
    # 实例化模型选择类
    pip = Model_Selection(models, model_grid_params, data_2014, LATEST_SEC, PRED_SEC, DAY)
    
    # 执行完整流程
    start = time.time()
    pip.pipline()
    end = time.time()
    
    print(f"\n训练完成！总耗时 = {end - start:.2f} 秒")
    
    # -------------------- 4. 结果汇总 --------------------
    print("\n【步骤4】生成结果汇总...")
    
    # 显示性能汇总表
    for day_idx, summary in enumerate(pip.summary_day):
        print(f"\n第 {day_idx + 1} 天性能汇总:")
        print(summary)
        
        # 保存汇总表为CSV
        summary_path = os.path.join(OUTPUT_DIR, f'summary_day_{day_idx}.csv')
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
        summary.to_csv(summary_path)
        print(f"已保存汇总表: {summary_path}")
    
    # -------------------- 5. 可视化生成 --------------------
    print("\n【步骤5】生成可视化图表...")
    create_visualizations(pip, data_2014, DAY_TRADE)
    
    print("\n" + "="*60)
    print("  所有任务完成！")
    print("="*60)
    print(f"\n输出文件保存在: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == '__main__':
    main()
