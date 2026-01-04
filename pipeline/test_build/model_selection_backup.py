#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型选择脚本 - 高频限价订单簿交易预测（优化版）

本脚本用于训练和评估多个机器学习模型，通过滚动窗口机制进行时间序列预测。
支持的模型包括：随机森林、极端随机树、AdaBoost、梯度提升和支持向量机。

优化特性：
- 模型训练并行化
- 网格搜索并行化
- 滚动窗口并行处理
- 内存优化（使用float32）
- 多CPU核心利用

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
from joblib import Parallel, delayed
import multiprocessing as mp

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

# 并行处理参数配置
N_JOBS = -1  # 使用所有可用的CPU核心，可根据需要调整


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
            
            # 读取CSV文件并优化内存使用
            data_up.append(pd.read_csv(path_up, dtype=np.float32))  # 使用float32减少内存使用
            data_down.append(pd.read_csv(path_down, dtype=np.float32))  # 使用float32减少内存使用
    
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
        self.precision_1 = {}  # 预测为1时真正为1的准确率
        self.precision_0 = {}  # 预测为0时真正为0的准确率
        self.pred_count_1 = {}  # 预测为1的个数
        self.pred_count_0 = {}  # 预测为0的个数
        
        # 多天结果汇总
        self.predict_values_day = {}
        self.cv_acc_day = {}
        self.acc_day = {}
        self.fscore_day = {}
        self.true_values_day = {}
        self.precision_1_day = {}
        self.precision_0_day = {}
        self.pred_count_1_day = {}
        self.pred_count_0_day = {}
        self.summary_day = []  # 每日性能汇总表
        
        # 初始化所有模型的存储列表
        for key in self.keys:
            self.predict_values[key] = []
            self.cv_acc[key] = []
            self.acc[key] = []
            self.fscore[key] = []
            self.true_values[key] = []
            self.precision_1[key] = []
            self.precision_0[key] = []
            self.pred_count_1[key] = []
            self.pred_count_0[key] = []
    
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
        # 并行执行网格搜索
        def grid_search_single_model(key):
            print(f"正在对 {key} 执行网格搜索...")
            
            # 获取模型和对应的超参数网格
            model = self.models[key]
            model_grid = self.model_grid[key]
            
            # 创建GridSearchCV对象并执行网格搜索
            Grid = GridSearchCV(model, model_grid, cv=cv, scoring=scoring, n_jobs=N_JOBS)  # 使用配置的CPU核心数
            Grid.fit(X_train, y_train)
            
            # 输出最优参数和得分
            print(f"  最优参数: {Grid.best_params_}")
            print(f"  交叉验证最优得分 = {Grid.best_score_:.4f}")
            
            # 调试：检查 AdaBoost 参数是否生效
            if key == 'AdaBoostClassifier':
                best_estimator = Grid.best_estimator_
                if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
                    base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
                    print(f"  基估计器类型: {type(base_est).__name__}")
                    if hasattr(base_est, 'max_depth'):
                        print(f"  基估计器深度: {base_est.max_depth}")
            
            return key, Grid
        
        # 使用并行处理执行网格搜索
        results = Parallel(n_jobs=N_JOBS)(delayed(grid_search_single_model)(key) for key in self.keys)
        
        # 收集结果
        for key, grid in results:
            self.grid[key] = grid
            # 保存交叉验证得分
            self.cv_acc[key].append(grid.best_score_)
    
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
        # 并行执行模型训练和评估
        def train_and_evaluate_single_model(key):
            print(f"正在训练和测试 {key}...")
            
            # 获取模型和最优参数
            model = self.models[key]
            model.set_params(**self.grid[key].best_params_)
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 在测试集上进行预测
            predictions = model.predict(X_test)
            
            # 计算评估指标
            acc = metrics.accuracy_score(y_test, predictions)
            
            # 计算F1分数，处理可能的警告
            try:
                f_score = metrics.f1_score(y_test, predictions, zero_division=0)
            except ValueError:
                # 如果y_test和predictions长度不一致，设置为0
                f_score = 0.0
            
            # 计算预测为1时真正为1的准确率（Precision for 1）
            pred_1_mask = predictions == 1
            if np.sum(pred_1_mask) > 0:
                precision_1 = np.mean(y_test[pred_1_mask] == 1)
            else:
                precision_1 = 0.0  # 如果没有预测为1的样本，则精度为0
            
            # 计算预测为0时真正为0的准确率（Precision for 0）
            pred_0_mask = predictions == 0
            if np.sum(pred_0_mask) > 0:
                precision_0 = np.mean(y_test[pred_0_mask] == 0)
            else:
                precision_0 = 0.0  # 如果没有预测为0的样本，则精度为0
            
            # 计算预测为1和预测为0的个数
            pred_count_1 = np.sum(predictions == 1)
            pred_count_0 = np.sum(predictions == 0)
            
            print(f"  测试准确率 = {acc:.4f}")
            print(f"  预测为1时真正为1的准确率 = {precision_1:.4f}")
            print(f"  预测为0时真正为0的准确率 = {precision_0:.4f}")
            print(f"  预测为1的个数 = {pred_count_1}")
            print(f"  预测为0的个数 = {pred_count_0}")
            
            # 提取特征重要性
            feature_importance = None
            if key == 'SVC':
                # SVM模型的特征重要性处理
                if self.grid[key].best_params_.get('kernel') == 'linear':
                    # 线性核：使用系数作为特征重要性
                    feature_importance = dict(zip(range(0, 64, 1), model.coef_[0]))
            else:
                # 树模型：使用feature_importances_属性
                feature_importance = dict(zip(range(0, 64, 1), model.feature_importances_))
            
            return key, predictions.tolist(), y_test.tolist(), acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feature_importance
        
        # 使用并行处理执行模型训练和评估
        results = Parallel(n_jobs=N_JOBS)(delayed(train_and_evaluate_single_model)(key) for key in self.keys)
        
        # 收集结果
        for key, predictions, y_true, acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feat_imp in results:
            # 保存预测结果和真实标签
            self.predict_values[key].append(predictions)
            self.true_values[key].append(y_true)
            
            # 保存评估指标
            self.acc[key].append(acc)
            self.fscore[key].append(f_score)
            self.precision_1[key].append(precision_1)
            self.precision_0[key].append(precision_0)
            self.pred_count_1[key].append(pred_count_1)
            self.pred_count_0[key].append(pred_count_0)
    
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
            
            # 滚动窗口遍历 - 按时间戳顺序处理
            # 根据原始Notebook注释，完整范围应该是：range(0, 9000-self.latest_sec-600, self.pred_sec)
            # 但为了适应实际数据长度，使用动态范围
            max_range = len(self.data_2014[day])-self.latest_sec-self.pred_sec
            if max_range <= 0:
                print(f"  数据不足以进行滚动窗口分析，数据长度: {len(self.data_2014[day])}, 训练窗口: {self.latest_sec}, 预测窗口: {self.pred_sec}")
                break
            
            processed_windows = 0
            
            # 定义单个窗口的处理函数
            def process_single_window(i):
                window_idx = i // self.pred_sec + 1
                print(f'\n--------------------滚动窗口时间点 = {window_idx}--------------------')
                
                start_time = time.time()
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
                
                # 为每个窗口创建独立的模型副本以避免冲突
                temp_models = {}
                for key in self.keys:
                    # 重新创建模型实例以避免并行处理时的冲突
                    original_model = self.models[key]
                    model_class = original_model.__class__
                    
                    # 获取原始参数并过滤掉可能不兼容的参数
                    original_params = original_model.get_params()
                    
                    # 对于 AdaBoostClassifier，需要特别处理参数
                    if key == 'AdaBoostClassifier':
                        # 过滤掉 AdaBoost 不支持的参数
                        filtered_params = {}
                        for param_name, param_value in original_params.items():
                            # AdaBoost 不接受 estimator 的子参数，需要单独处理
                            if not param_name.startswith('estimator__'):
                                filtered_params[param_name] = param_value
                        temp_models[key] = model_class(**filtered_params)
                    else:
                        temp_models[key] = model_class(**original_params)
                
                # 直接使用原始的模型网格配置
                temp_model_grid = self.model_grid
                
                # 执行网格搜索和模型训练
                temp_grid = {}
                temp_cv_acc = {}
                temp_acc = {}
                temp_fscore = {}
                temp_precision_1 = {}
                temp_precision_0 = {}
                temp_pred_count_1 = {}
                temp_pred_count_0 = {}
                temp_predict_values = {}
                temp_true_values = {}
                
                for key in self.keys:
                    temp_cv_acc[key] = []
                    temp_acc[key] = []
                    temp_fscore[key] = []
                    temp_precision_1[key] = []
                    temp_precision_0[key] = []
                    temp_pred_count_1[key] = []
                    temp_pred_count_0[key] = []
                    temp_predict_values[key] = []
                    temp_true_values[key] = []
                
                # 执行网格搜索
                def grid_search_single_model(key):
                    print(f"正在对 {key} 执行网格搜索...")
                    
                    # 获取模型和对应的超参数网格
                    model = temp_models[key]
                    model_grid = temp_model_grid[key]
                    
                    # 创建GridSearchCV对象并执行网格搜索
                    Grid = GridSearchCV(model, model_grid, cv=5, scoring='accuracy', n_jobs=N_JOBS)  # 使用配置的CPU核心数
                    Grid.fit(X_train, y_train)
                    
                    # 输出最优参数和得分
                    print(f"  最优参数: {Grid.best_params_}")
                    print(f"  交叉验证最优得分 = {Grid.best_score_:.4f}")
                    
                    # 调试：检查 AdaBoost 参数是否生效
                    if key == 'AdaBoostClassifier':
                        best_estimator = Grid.best_estimator_
                        if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
                            base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
                            print(f"  基估计器类型: {type(base_est).__name__}")
                            if hasattr(base_est, 'max_depth'):
                                print(f"  基估计器深度: {base_est.max_depth}")
                    
                    return key, Grid
                
                # 使用并行处理执行网格搜索
                grid_results = Parallel(n_jobs=N_JOBS)(delayed(grid_search_single_model)(key) for key in self.keys)
                
                # 收集网格搜索结果
                for key, grid in grid_results:
                    temp_grid[key] = grid
                    temp_cv_acc[key].append(grid.best_score_)
                
                # 并行执行模型训练和评估
                def train_and_evaluate_single_model(key):
                    print(f"正在训练和测试 {key}...")
                    
                    # 获取模型和最优参数
                    model = temp_models[key]
                    model.set_params(**temp_grid[key].best_params_)
                    
                    # 训练模型
                    model.fit(X_train, y_train)
                    
                    # 在测试集上进行预测
                    predictions = model.predict(X_test)
                    
                    # 计算评估指标
                    acc = metrics.accuracy_score(y_test, predictions)
                    
                    # 计算F1分数，处理可能的警告
                    try:
                        f_score = metrics.f1_score(y_test, predictions, zero_division=0)
                    except ValueError:
                        # 如果y_test和predictions长度不一致，设置为0
                        f_score = 0.0
                    
                    # 计算预测为1时真正为1的准确率（Precision for 1）
                    pred_1_mask = predictions == 1
                    if np.sum(pred_1_mask) > 0:
                        precision_1 = np.mean(y_test[pred_1_mask] == 1)
                    else:
                        precision_1 = 0.0  # 如果没有预测为1的样本，则精度为0
                    
                    # 计算预测为0时真正为0的准确率（Precision for 0）
                    pred_0_mask = predictions == 0
                    if np.sum(pred_0_mask) > 0:
                        precision_0 = np.mean(y_test[pred_0_mask] == 0)
                    else:
                        precision_0 = 0.0  # 如果没有预测为0的样本，则精度为0
                    
                    # 计算预测为1和预测为0的个数
                    pred_count_1 = np.sum(predictions == 1)
                    pred_count_0 = np.sum(predictions == 0)
                    
                    print(f"  测试准确率 = {acc:.4f}")
                    print(f"  预测为1时真正为1的准确率 = {precision_1:.4f}")
                    print(f"  预测为0时真正为0的准确率 = {precision_0:.4f}")
                    print(f"  预测为1的个数 = {pred_count_1}")
                    print(f"  预测为0的个数 = {pred_count_0}")
                    
                    # 提取特征重要性
                    feature_importance = None
                    if key == 'SVC':
                        # SVM模型的特征重要性处理
                        if temp_grid[key].best_params_.get('kernel') == 'linear':
                            # 线性核：使用系数作为特征重要性
                            feature_importance = dict(zip(range(0, 64, 1), model.coef_[0]))
                    else:
                        # 树模型：使用feature_importances_属性
                        feature_importance = dict(zip(range(0, 64, 1), model.feature_importances_))
                    
                    return key, predictions.tolist(), y_test.tolist(), acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feature_importance
                
                # 使用并行处理执行模型训练和评估
                model_results = Parallel(n_jobs=N_JOBS)(delayed(train_and_evaluate_single_model)(key) for key in self.keys)
                
                # 收集模型训练结果
                for key, predictions, y_true, acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feat_imp in model_results:
                    temp_predict_values[key].append(predictions)
                    temp_true_values[key].append(y_true)
                    temp_acc[key].append(acc)
                    temp_fscore[key].append(f_score)
                    temp_precision_1[key].append(precision_1)
                    temp_precision_0[key].append(precision_0)
                    temp_pred_count_1[key].append(pred_count_1)
                    temp_pred_count_0[key].append(pred_count_0)
                
                end_time = time.time()
                print(f"  滚动窗口 {window_idx} 训练和评估耗时: {end_time - start_time:.2f}秒")
                
                # 返回当前窗口的所有结果
                return {
                    'cv_acc': temp_cv_acc,
                    'acc': temp_acc,
                    'fscore': temp_fscore,
                    'precision_1': temp_precision_1,
                    'precision_0': temp_precision_0,
                    'pred_count_1': temp_pred_count_1,
                    'pred_count_0': temp_pred_count_0,
                    'predict_values': temp_predict_values,
                    'true_values': temp_true_values
                }
            
            # 获取所有窗口的索引
            window_indices = list(range(0, max_range, self.pred_sec))
            
            # 使用并行处理执行所有滚动窗口
            all_window_results = Parallel(n_jobs=N_JOBS)(delayed(process_single_window)(i) for i in window_indices)
            
            # 将结果收集到实例变量中
            for key in self.keys:
                for result in all_window_results:
                    self.cv_acc[key].extend(result['cv_acc'][key])
                    self.acc[key].extend(result['acc'][key])
                    self.fscore[key].extend(result['fscore'][key])
                    self.precision_1[key].extend(result['precision_1'][key])
                    self.precision_0[key].extend(result['precision_0'][key])
                    self.pred_count_1[key].extend(result['pred_count_1'][key])
                    self.pred_count_0[key].extend(result['pred_count_0'][key])
                    self.predict_values[key].extend(result['predict_values'][key])
                    self.true_values[key].extend(result['true_values'][key])
            
            # 将单天结果汇总到多天存储
            for key in self.keys:
                self.cv_acc_day[key].append(self.cv_acc[key])
                self.acc_day[key].append(self.acc[key])
                self.fscore_day[key].append(self.fscore[key])
                self.precision_1_day[key].append(self.precision_1[key])
                self.precision_0_day[key].append(self.precision_0[key])
                self.pred_count_1_day[key].append(self.pred_count_1[key])
                self.pred_count_0_day[key].append(self.pred_count_0[key])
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
            self.precision_1[key] = []
            self.precision_0[key] = []
            self.pred_count_1[key] = []
            self.pred_count_0[key] = []
    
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
            self.precision_1_day[key] = []
            self.precision_0_day[key] = []
            self.pred_count_1_day[key] = []
            self.pred_count_0_day[key] = []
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
        # 计算各项统计指标
        estimators = list(self.acc.keys())
        acc_means = []
        acc_stds = []
        acc_maxs = []
        acc_mins = []
        fscores = []
        precision_1_means = []
        precision_0_means = []
        pred_count_1_means = []
        pred_count_0_means = []
        
        for x in estimators:
            # 直接计算所有值的统计量，与原始Notebook保持一致
            acc_vals = self.acc[x]
            fscore_vals = self.fscore[x]
            precision_1_vals = self.precision_1[x]
            precision_0_vals = self.precision_0[x]
            pred_count_1_vals = self.pred_count_1[x]
            pred_count_0_vals = self.pred_count_0[x]
            
            acc_means.append(np.mean(acc_vals))
            acc_stds.append(np.std(acc_vals))
            acc_maxs.append(np.max(acc_vals))
            acc_mins.append(np.min(acc_vals))
            fscores.append(np.mean(fscore_vals))
            precision_1_means.append(np.mean(precision_1_vals))
            precision_0_means.append(np.mean(precision_0_vals))
            pred_count_1_means.append(np.mean(pred_count_1_vals))
            pred_count_0_means.append(np.mean(pred_count_0_vals))
        
        # 构建汇总DataFrame
        summary = pd.DataFrame({
            'Estimator': estimators,
            'Accuracy_mean': acc_means,
            'Accuracy_std': acc_stds,
            'Accuracy_max': acc_maxs,
            'Accuracy_min': acc_mins,
            'F_score': fscores,
            'Precision_1_mean': precision_1_means,  # 预测为1时真正为1的准确率均值
            'Precision_0_mean': precision_0_means,  # 预测为0时真正为0的准确率均值
            'Pred_Count_1_mean': pred_count_1_means,  # 预测为1的平均个数
            'Pred_Count_0_mean': pred_count_0_means   # 预测为0的平均个数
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
    print("Generating model accuracy comparison chart...")
    plt.figure(figsize=(18, 6))
    for key in pip.keys:
        plt.plot(np.array(pip.acc_day[key])[0], '-o', label=key, lw=1, markersize=3)
    plt.legend(loc=0)
    plt.ylim(-0.5, 1.5)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Accuracy', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'accuracy_comparison.png')}")
    
    # 3. 交叉验证得分图
    print("Generating cross-validation score chart...")
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.cv_acc_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Cross-Validation Average Accuracy', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'cv_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'cv_scores.png')}")

    # 计算最佳交叉验证得分（用于后续图表）
    best_cv_score = []
    for j in range(0, len(pip.cv_acc_day[pip.keys[0]][0]), 1):
        max_al = {}
        for i in range(0, len(pip.keys), 1):
            max_al[pip.keys[i]] = np.array(pip.cv_acc_day[pip.keys[i]])[0][j]
        top_cv_acc = sorted(max_al.items(), key=lambda x: x[1], reverse=True)[0:1][0]
        best_cv_score.append(top_cv_acc[1])
    
    # 4. 最佳模型得分图
    print("Generating best model score chart...")
    plt.figure(figsize=(18, 6))
    plt.plot(best_cv_score, '-o', label='Best Cross-Validation 5-Fold Score', color='violet', lw=1, markersize=5)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Cross-Validation Average Accuracy', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_cv_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'best_cv_scores.png')}")
    
    
    # 7. 盈亏回测图
    print("Generating P&L backtest chart...")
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
    print("Skipping P&L backtest chart (requires columns 65 and 67, not present in current data files)...")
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
        # 循环每次滚动训练窗口的结果来判定一次是否成交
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
    plt.plot(cum_profit, '-o', label='P&L', lw=1, markersize=3)
    plt.ylabel('Tick', size=15)
    plt.legend(loc=0)
    plt.ylim(-7.5, 2.5)
    plt.subplot(212)
    plt.plot(np.cumsum(cum_profit), '-o', label='Cumulative P&L', lw=1, markersize=2)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('P&L', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pnl_backtest.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'pnl_backtest.png')}")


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
    print("  High-Frequency Limit Order Book Trading Prediction - Model Selection")
    print("="*60)
    
    # -------------------- 1. 数据加载 --------------------
    print("\n[Step 1] Loading data...")
    try:
        data_2014_up, data_2014_down = read_csv(DAY_TRADE)
        print(f"Successfully loaded {len(data_2014_up)} UP data files")
        print(f"Successfully loaded {len(data_2014_down)} DOWN data files")
        
        # 使用UP数据进行训练（可根据需要选择DOWN数据）
        data_2014 = data_2014_up
        print(f"Data shape: {data_2014[0].shape}")
    except Exception as e:
        print(f"Data loading failed: {e}")
        return
    
    # -------------------- 2. 模型配置 --------------------
    print("\n[Step 2] Configuring models...")
    
    # 定义候选模型 - 优化参数以提高性能
    models = {
        'RandomForestClassifier': RandomForestClassifier(random_state=0, n_jobs=-1),  # 使用所有CPU核心
        'ExtraTreesClassifier': ExtraTreesClassifier(random_state=0, n_jobs=-1),  # 使用所有CPU核心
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
            # 使用 estimator__ 前缀访问基估计器参数（新版本sklearn）
            'estimator__criterion': ['entropy'],
            'estimator__max_depth': [None],
            'estimator__min_samples_leaf': [3],
            'estimator__min_samples_split': [2],
            'estimator__max_features': [None],
            'n_estimators': [10]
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
    
    print(f"Configured {len(models)} candidate models:")
    for model_name in models.keys():
        print(f"  - {model_name}")
    
    # -------------------- 3. 模型训练与评估 --------------------
    print("\n[Step 3] Starting model training and evaluation...")
    print(f"Training window size: {LATEST_SEC} seconds")
    print(f"Prediction window size: {PRED_SEC} seconds")
    print(f"Processing days: {DAY}")
    
    # 实例化模型选择类
    pip = Model_Selection(models, model_grid_params, data_2014, LATEST_SEC, PRED_SEC, DAY)
    
    # 执行完整流程
    start = time.time()
    pip.pipline()
    end = time.time()
    
    print(f"\nTraining completed! Total time = {end - start:.2f} seconds")
    
    # -------------------- 4. 结果汇总 --------------------
    print("\n[Step 4] Generating result summary...")
    
    # 显示性能汇总表
    for day_idx, summary in enumerate(pip.summary_day):
        print(f"\nDay {day_idx + 1} Performance Summary:")
        print(summary)
        
        # 保存汇总表为CSV
        summary_path = os.path.join(OUTPUT_DIR, f'summary_day_{day_idx}.csv')
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
        summary.to_csv(summary_path)
        print(f"Summary saved: {summary_path}")
    
    # -------------------- 5. 可视化生成 --------------------
    print("\n[Step 5] Generating visualization charts...")
    create_visualizations(pip, data_2014, DAY_TRADE)
    
    # -------------------- 6. 生成额外图表和保存结果 --------------------
    print("\n[Step 6] Generating additional charts and saving results...")
    generate_precision_1_chart(pip)
    save_model_results_to_csv(pip)
    
    print("\n" + "="*60)
    print("  All tasks completed!")
    print("="*60)
    print(f"\nOutput files saved at: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == '__main__':
    main()


def generate_precision_1_chart(pip: Model_Selection) -> None:
    """
    ����Ԥ��Ϊ1ʱ����Ϊ1��׼ȷ��ͼ��
    
    ����:
        pip: ѵ����ɵ�Model_Selectionʵ��
    """
    # ȷ�����Ŀ¼����
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"�������Ŀ¼: {OUTPUT_DIR}")
    
    # ���û�ͼ���
    sns.set_style("whitegrid")
    
    # ����Ԥ��Ϊ1ʱ����Ϊ1��׼ȷ��ͼ
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 1', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'precision_1_chart.png')}")
    
    # ����Ԥ��Ϊ0ʱ����Ϊ0��׼ȷ��ͼ
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 0', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'precision_0_chart.png')}")
    
    # ����Ԥ��Ϊ1�ĸ���ͼ
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 1', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png')}")
    
    # ����Ԥ��Ϊ0�ĸ���ͼ
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 0', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png')}")


def save_model_results_to_csv(pip: Model_Selection) -> None:
    """
    ����ģ�����н����CSV�ļ�
    
    ����:
        pip: ѵ����ɵ�Model_Selectionʵ��
    """
    # ȷ�����Ŀ¼����
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"�������Ŀ¼: {OUTPUT_DIR}")
    
    # ����ÿ��ģ�͵���ϸ���
    for key in pip.keys:
        # ����DataFrame�洢ÿ��ģ�͵Ĺ������ڽ��
        results_df = pd.DataFrame({
            'Rolling_Window_Index': range(len(pip.precision_1_day[key][0])),
            'CV_Accuracy': np.array(pip.cv_acc_day[key])[0],
            'Test_Accuracy': np.array(pip.acc_day[key])[0],
            'F1_Score': np.array(pip.fscore_day[key])[0],
            'Precision_1': np.array(pip.precision_1_day[key])[0],
            'Precision_0': np.array(pip.precision_0_day[key])[0],
            'Pred_Count_1': np.array(pip.pred_count_1_day[key])[0],
            'Pred_Count_0': np.array(pip.pred_count_0_day[key])[0]
        })
        
        # ���浽CSV�ļ�
        csv_path = os.path.join(OUTPUT_DIR, f'{key}_detailed_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"  ���� {key} ��ϸ���: {csv_path}")
    
    # ��������ģ�͵Ļ��ܽ��
    all_results = []
    for key in pip.keys:
        model_results = {
            'Model': key,
            'CV_Accuracy_Mean': np.mean(pip.cv_acc_day[key][0]),
            'Test_Accuracy_Mean': np.mean(pip.acc_day[key][0]),
            'F1_Score_Mean': np.mean(pip.fscore_day[key][0]),
            'Precision_1_Mean': np.mean(pip.precision_1_day[key][0]),
            'Precision_0_Mean': np.mean(pip.precision_0_day[key][0]),
            'Pred_Count_1_Mean': np.mean(pip.pred_count_1_day[key][0]),
            'Pred_Count_0_Mean': np.mean(pip.pred_count_0_day[key][0])
        }
        all_results.append(model_results)
    
    all_results_df = pd.DataFrame(all_results)
    all_results_path = os.path.join(OUTPUT_DIR, 'all_models_summary.csv')
    all_results_df.to_csv(all_results_path, index=False)
    print(f"  ��������ģ�ͻ��ܽ��: {all_results_path}")
    
    # ���������Ĺ�����������
    for key in pip.keys:
        # ���������Ĺ�����������
        window_data = []
        for i in range(len(pip.precision_1_day[key][0])):
            window_data.append({
                'Rolling_Window': i,
                'Model': key,
                'CV_Accuracy': pip.cv_acc_day[key][0][i],
                'Test_Accuracy': pip.acc_day[key][0][i],
                'F1_Score': pip.fscore_day[key][0][i],
                'Precision_1': pip.precision_1_day[key][0][i],
                'Precision_0': pip.precision_0_day[key][0][i],
                'Pred_Count_1': pip.pred_count_1_day[key][0][i],
                'Pred_Count_0': pip.pred_count_0_day[key][0][i]
            })
        
        window_df = pd.DataFrame(window_data)
        window_path = os.path.join(OUTPUT_DIR, f'{key}_rolling_window_data.csv')
        window_df.to_csv(window_path, index=False)
        print(f"  ���� {key} ������������: {window_path}")


def plot_from_csv(csv_file_path: str, output_dir: str = './output/', model_name: str = 'Model') -> None:
    """
    ��CSV�ļ����ƽ��ͼ
    
    ����:
        csv_file_path: CSV�ļ�·��
        output_dir: ���Ŀ¼
        model_name: ģ������
    """
    # ȷ�����Ŀ¼����
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"�������Ŀ¼: {output_dir}")
    
    # ��ȡCSV�ļ�
    df = pd.read_csv(csv_file_path)
    
    # ���û�ͼ���
    sns.set_style("whitegrid")
    
    # ����Ԥ��Ϊ1ʱ����Ϊ1��׼ȷ��ͼ
    if 'Precision_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 1', size=15)
        plt.title(f'Precision for 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV���ɾ���1ͼ��: {os.path.join(output_dir, f'{model_name}_precision_1_chart.png')}")
    
    # ����Ԥ��Ϊ0ʱ����Ϊ0��׼ȷ��ͼ
    if 'Precision_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 0', size=15)
        plt.title(f'Precision for 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV���ɾ���0ͼ��: {os.path.join(output_dir, f'{model_name}_precision_0_chart.png')}")
    
    # ����Ԥ��Ϊ1�ĸ���ͼ
    if 'Pred_Count_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 1', size=15)
        plt.title(f'Predicted Count 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV����Ԥ��Ϊ1����ͼ��: {os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png')}")
    
    # ����Ԥ��Ϊ0�ĸ���ͼ
    if 'Pred_Count_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 0', size=15)
        plt.title(f'Predicted Count 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV����Ԥ��Ϊ0����ͼ��: {os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png')}")
    
    # ����׼ȷ��ͼ
    if 'Test_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Test_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Test Accuracy', size=15)
        plt.title(f'Test Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV����׼ȷ��ͼ��: {os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png')}")
    
    # ����F1����ͼ
    if 'F1_Score' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['F1_Score'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('F1 Score', size=15)
        plt.title(f'F1 Score - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_f1_score_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV����F1����ͼ��: {os.path.join(output_dir, f'{model_name}_f1_score_chart.png')}")
    
    # ���ɽ�����֤׼ȷ��ͼ
    if 'CV_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['CV_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('CV Accuracy', size=15)
        plt.title(f'CV Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ��CSV����CV׼ȷ��ͼ��: {os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png')}")


def plot_all_models_from_csv(detailed_results_dir: str = './output/', output_dir: str = './output/') -> None:
    """
    ������ģ�͵�CSV�ļ������ۺϽ��ͼ
    
    ����:
        detailed_results_dir: ������ϸ���CSV�ļ���Ŀ¼
        output_dir: ���Ŀ¼
    """
    # ȷ�����Ŀ¼����
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"�������Ŀ¼: {output_dir}")
    
    # ��������ģ�͵���ϸ���CSV�ļ�
    import glob
    csv_files = glob.glob(os.path.join(detailed_results_dir, '*_detailed_results.csv'))
    
    if not csv_files:
        print(f"δ�ҵ���ϸ���CSV�ļ���Ŀ¼: {detailed_results_dir}")
        return
    
    # ���û�ͼ���
    sns.set_style("whitegrid")
    
    # ��ȡ����ģ�����ݲ������ۺ�ͼ
    model_data = {}
    for csv_file in csv_files:
        model_name = os.path.basename(csv_file).replace('_detailed_results.csv', '')
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    # ����Ԥ��Ϊ1ʱ����Ϊ1��׼ȷ�ʶԱ�ͼ
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b', 'purple', 'pink', 'gray', 'olive', 'cyan']
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Precision_1'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 1', size=15)
    plt.title('Precision for 1 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_precision_1_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ�;���1�Ա�ͼ: {os.path.join(output_dir, 'all_models_precision_1_comparison.png')}")
    
    # ����Ԥ��Ϊ0ʱ����Ϊ0��׼ȷ�ʶԱ�ͼ
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Precision_0'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 0', size=15)
    plt.title('Precision for 0 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_precision_0_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ�;���0�Ա�ͼ: {os.path.join(output_dir, 'all_models_precision_0_comparison.png')}")
    
    # ����Ԥ��Ϊ1�ĸ����Ա�ͼ
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Pred_Count_1'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 1', size=15)
    plt.title('Predicted Count 1 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_pred_count_1_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ��Ԥ��Ϊ1�����Ա�ͼ: {os.path.join(output_dir, 'all_models_pred_count_1_comparison.png')}")
    
    # ����Ԥ��Ϊ0�ĸ����Ա�ͼ
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Pred_Count_0'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 0', size=15)
    plt.title('Predicted Count 0 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_pred_count_0_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ��Ԥ��Ϊ0�����Ա�ͼ: {os.path.join(output_dir, 'all_models_pred_count_0_comparison.png')}")
    
    # ����׼ȷ�ʶԱ�ͼ
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Test_Accuracy'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Test Accuracy', size=15)
    plt.title('Test Accuracy - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_test_accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ��׼ȷ�ʶԱ�ͼ: {os.path.join(output_dir, 'all_models_test_accuracy_comparison.png')}")
    
    # ����F1�����Ա�ͼ
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['F1_Score'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('F1 Score', size=15)
    plt.title('F1 Score - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_f1_score_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ��������ģ��F1�����Ա�ͼ: {os.path.join(output_dir, 'all_models_f1_score_comparison.png')}")

