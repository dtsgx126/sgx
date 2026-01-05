#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model Selection Script - High-Frequency Limit Order Book Trading Prediction (Optimized Version)

This script trains and evaluates multiple machine learning models using a rolling window mechanism for time series prediction.
Supported models include: Random Forest, Extra Trees, AdaBoost, Gradient Boosting, and Support Vector Machine.

Optimization features:
- Model training parallelization
- Grid search parallelization
- Rolling window parallel processing
- Memory optimization (using float32)
- Multi-CPU core utilization

Author: Refactored from original Model_Selection.ipynb
Date: 2026-01-03
Python version: 3.8+
"""

import os
import time
from typing import Dict, List, Tuple, Any
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend, suitable for server environment
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
import multiprocessing as mp

# Set font to avoid Chinese character issues
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # Specify default font
plt.rcParams['axes.unicode_minus'] = False  # Solve the problem of negative sign '-' being displayed as a square when saving images

# scikit-learn imports - Use latest version APIs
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

# Ignore warning messages to make output cleaner
warnings.filterwarnings('ignore')

# ==================== Global Configuration Parameters ====================

# Data file path configuration
DATA_PATH = r'h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/pipeline/test_build/'

# Output directory configuration
OUTPUT_DIR = './output/'

# Training parameter configuration
LATEST_SEC = 60 * 30  # Training window size: 1800 seconds (30 minutes)
PRED_SEC = 10  # Prediction window size: 10 seconds
DAY = 1  # Number of days to process

# Parallel processing parameter configuration
N_JOBS = -1  # Use all available CPU cores, can be adjusted as needed


# Date configuration: Date list for January 2014
DAY_TRADE = [[2]]  # January 2, 2014


# ==================== Data Loading Functions ====================

def read_csv(day_trade: List[List[int]]) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
    """
    Read order book data for specified dates (UP and DOWN labels)
    
    Args:
        day_trade: Nested list, format is [[month date list]]
        
    Returns:
        data_up: UP label data list, each element is a DataFrame
        data_down: DOWN label data list, each element is a DataFrame
    """
    data_up = []
    data_down = []
    
    # Data file path base name
    path = os.path.join(DATA_PATH, 'order_book_3_2014')
    
    # Iterate through months and dates
    for j, i in enumerate(day_trade):
        for k in range(0, len(i), 1):
            # Build full paths for UP and DOWN data files
            path_up = f"{path}_{j+1}_{i[k]}_UP.csv"
            path_down = f"{path}_{j+1}_{i[k]}_DOWN.csv"
            
            # Check if file exists
            if not os.path.exists(path_up):
                raise FileNotFoundError(f"Data file does not exist: {path_up}")
            if not os.path.exists(path_down):
                raise FileNotFoundError(f"Data file does not exist: {path_down}")
            
            # Read CSV files and optimize memory usage
            data_up.append(pd.read_csv(path_up, dtype=np.float32))  # Use float32 to reduce memory usage
            data_down.append(pd.read_csv(path_down, dtype=np.float32))  # Use float32 to reduce memory usage
    
    return data_up, data_down


# ==================== Model Selection Core Class ====================

class Model_Selection:
    """
    Model Selection Class - Responsible for training, evaluating, and comparing machine learning models
    
    This class implements the complete model selection process, including:
    1. Grid search hyperparameter optimization
    2. Model training and testing
    3. Performance metric calculation and summary
    4. Rolling window time series prediction
    
    Attributes:
        models: Model instance dictionary
        model_grid: Hyperparameter grid dictionary
        data_2014: Dataset list
        latest_sec: Training window size
        pred_sec: Prediction window size
        day: Number of days to process
        keys: Model name list
        Various result storage dictionaries
    """
    
    def __init__(self, models: Dict[str, Any], model_grid_params: Dict[str, Any],
                 data_2014: List[pd.DataFrame], latest_sec: int, pred_sec: int, day: int):
        """
        Initialize model selection class
        
        Args:
            models: Model instance dictionary, key is model name
            model_grid_params: Hyperparameter grid configuration dictionary
            data_2014: Dataset list
            latest_sec: Training window size (number of samples)
            pred_sec: Prediction window size (number of samples)
            day: Number of days to process
        """
        self.models = models
        self.model_grid = model_grid_params
        self.data_2014 = data_2014
        self.latest_sec = latest_sec
        self.pred_sec = pred_sec
        self.day = day
        self.keys = list(models.keys())
        
        # Initialize result storage dictionary
        self.best_score = {}  # Best score (reserved field)
        self.grid = {}  # GridSearchCV object storage
        
        # Single day result storage
        self.predict_values = {}  # Prediction results
        self.cv_acc = {}  # Cross-validation accuracy
        self.acc = {}  # Test accuracy
        self.fscore = {}  # F1 score
        self.true_values = {}  # True labels
        self.precision_1 = {}  # Precision when predicting 1 (when model predicts 1, how often is it actually 1)
        self.precision_0 = {}  # Precision when predicting 0 (when model predicts 0, how often is it actually 0)
        self.pred_count_1 = {}  # Count of predictions that are 1
        self.pred_count_0 = {}  # Count of predictions that are 0
        
        # Multi-day result summary
        self.predict_values_day = {}
        self.cv_acc_day = {}
        self.acc_day = {}
        self.fscore_day = {}
        self.true_values_day = {}
        self.precision_1_day = {}
        self.precision_0_day = {}
        self.pred_count_1_day = {}
        self.pred_count_0_day = {}
        self.summary_day = []  # Daily performance summary table
        
        # Initialize storage lists for all models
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
        Perform grid search to find optimal hyperparameters
        
        This method performs GridSearchCV for each model, using cross-validation to evaluate the performance of different hyperparameter combinations.
        
        Args:
            X_train: Training feature matrix
            y_train: Training label vector
            cv: Number of cross-validation folds, default 5-fold
            scoring: Scoring standard, default is accuracy
        """
        # Parallel grid search execution
        def grid_search_single_model(key):
            print(f"正在为 {key} 执行网格搜索...")
            
            # Get model and corresponding hyperparameter grid
            model = self.models[key]
            model_grid = self.model_grid[key]
            
            # Create GridSearchCV object and perform grid search
            Grid = GridSearchCV(model, model_grid, cv=cv, scoring=scoring, n_jobs=N_JOBS)  # Use configured CPU cores
            Grid.fit(X_train, y_train)
            
            # 输出最佳参数和得分
            print(f"  最佳参数: {Grid.best_params_}")
            print(f"  最佳交叉验证得分 = {Grid.best_score_:.4f}")
            
            # 调试: 检查AdaBoost参数是否有效
            if key == 'AdaBoostClassifier':
                best_estimator = Grid.best_estimator_
                if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
                    base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
                    print(f"  基估计器类型: {type(base_est).__name__}")
                    if hasattr(base_est, 'max_depth'):
                        print(f"  基估计器深度: {base_est.max_depth}")
            
            return key, Grid
        
        # Use parallel processing to perform grid search
        results = Parallel(n_jobs=N_JOBS)(delayed(grid_search_single_model)(key) for key in self.keys)
        
        # Collect results
        for key, grid in results:
            self.grid[key] = grid
            # Save cross-validation scores
            self.cv_acc[key].append(grid.best_score_)
    
    def model_fit(self, X_train: pd.DataFrame, y_train: pd.Series,
                  X_test: pd.DataFrame, y_test: pd.Series) -> None:
        """
        Train model with optimal parameters and evaluate on test set
        
        This method retrieves optimal parameters from GridSearchCV, re-trains the model, and then performs prediction and evaluation on the test set.
        It also extracts feature importance (if the model supports it).
        
        Args:
            X_train: Training feature matrix
            y_train: Training label vector
            X_test: Test feature matrix
            y_test: Test label vector
        """
        # Parallel model training and evaluation
        def train_and_evaluate_single_model(key):
            print(f"正在训练和测试 {key}...")
            
            # Get model and optimal parameters
            model = self.models[key]
            model.set_params(**self.grid[key].best_params_)
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predict on test set
            predictions = model.predict(X_test)
            
            # Calculate evaluation metrics
            acc = metrics.accuracy_score(y_test, predictions)
            
            # Calculate F1 score, handle possible warnings
            try:
                f_score = metrics.f1_score(y_test, predictions, zero_division=0)
            except ValueError:
                # If y_test and predictions have different lengths, set to 0
                f_score = 0.0
            
            # Calculate precision when predicting 1 (Precision for 1)
            pred_1_mask = predictions == 1
            if np.sum(pred_1_mask) > 0:
                precision_1 = np.mean(y_test[pred_1_mask] == 1)
            else:
                precision_1 = 0.0  # If no samples predicted as 1, precision is 0
            
            # Calculate precision when predicting 0 (Precision for 0)
            pred_0_mask = predictions == 0
            if np.sum(pred_0_mask) > 0:
                precision_0 = np.mean(y_test[pred_0_mask] == 0)
            else:
                precision_0 = 0.0  # If no samples predicted as 0, precision is 0
            
            # Calculate counts of predictions that are 1 and 0
            pred_count_1 = np.sum(predictions == 1)
            pred_count_0 = np.sum(predictions == 0)
            
            print(f"  测试准确率 = {acc:.4f}")
            print(f"  预测为1时实际为1的精确率 = {precision_1:.4f}")
            print(f"  预测为0时实际为0的精确率 = {precision_0:.4f}")
            print(f"  预测为1的数量 = {pred_count_1}")
            print(f"  预测为0的数量 = {pred_count_0}")
            
            # 提取特征重要性
            feature_importance = None
            if key == 'SVC':
                # Support Vector Machine model feature importance handling
                if self.grid[key].best_params_.get('kernel') == 'linear':
                    # Linear kernel: Use coefficients as feature importance
                    feature_importance = dict(zip(range(0, 64, 1), model.coef_[0]))
            else:
                # Tree models: Use feature_importances_ attribute
                feature_importance = dict(zip(range(0, 64, 1), model.feature_importances_))
            
            return key, predictions.tolist(), y_test.tolist(), acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feature_importance
        
        # Use parallel processing to perform model training and evaluation
        results = Parallel(n_jobs=N_JOBS)(delayed(train_and_evaluate_single_model)(key) for key in self.keys)
        
        # Collect results
        for key, predictions, y_true, acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feat_imp in results:
            # Save prediction results and true labels
            self.predict_values[key].append(predictions)
            self.true_values[key].append(y_true)
            
            # Save evaluation metrics
            self.acc[key].append(acc)
            self.fscore[key].append(f_score)
            self.precision_1[key].append(precision_1)
            self.precision_0[key].append(precision_0)
            self.pred_count_1[key].append(pred_count_1)
            self.pred_count_0[key].append(pred_count_0)
    
    def pipline(self) -> None:
        """
        Execute complete model selection process
        
        This method implements the rolling window mechanism, performing time series prediction on each day's data.
        Process includes:
        1. Initialize multi-day storage structure
        2. Iterate through rolling windows for each day
        3. Perform grid search and model training in each window
        4. Summarize results and generate performance summary
        """
        # Initialize multi-day storage structure
        self.set_list_day()
        
        # Iterate through each day's data
        for day in range(0, self.day, 1):
            # Initialize single day storage structure
            self.set_list()
            
            print(f'\n========== 第 {day+1} 天 ==========')
            
            # Rolling window iteration - process in chronological order
            # According to original Notebook comment, full range should be: range(0, 9000-self.latest_sec-600, self.pred_sec)
            # But to adapt to actual data length, use dynamic range
            # max_range = len(self.data_2014[day])-self.latest_sec-self.pred_sec
            max_range = 100
            if max_range <= 0:
                print(f"  滚动窗口分析数据不足, 数据长度: {len(self.data_2014[day])}, 训练窗口: {self.latest_sec}, 预测窗口: {self.pred_sec}")
                break
            
            processed_windows = 0
            
            # Define single window processing function
            def process_single_window(i):
                window_idx = i // self.pred_sec + 1
                print(f'\n--------------------滚动窗口时间点 = {window_idx}--------------------')
                
                start_time = time.time()
                # Prepare training data
                data_train = self.data_2014[day][i:i+self.latest_sec]
                X_train = data_train.drop(['0'], axis=1)  # Remove label column
                y_train = data_train['0']  # Label column
                
                # Prepare test data
                data_test = self.data_2014[day][i+self.latest_sec:i+self.latest_sec+self.pred_sec]
                X_test = data_test.drop(['0'], axis=1)
                y_test = data_test['0']
                
                # Output test set label distribution for each window (for debugging)
                test_label_0 = sum(y_test==0)
                test_label_1 = sum(y_test==1)
                if test_label_0 == 0 or test_label_1 == 0:
                    print(f"  警告: 测试集标签不平衡 - 0={test_label_0}, 1={test_label_1}")
                elif test_label_0 < 2 or test_label_1 < 2:  # If any class has fewer than 2 samples, issue warning
                    print(f"  警告: 测试集样本可能过少导致评估不准确 - 0={test_label_0}, 1={test_label_1}")
                else:
                    print(f"  测试集标签分布正常 - 0={test_label_0}, 1={test_label_1}")
                
                # Create independent model copies for each window to avoid conflicts
                temp_models = {}
                for key in self.keys:
                    # Recreate model instances to avoid conflicts during parallel processing
                    original_model = self.models[key]
                    model_class = original_model.__class__
                    
                    # Get original parameters and filter out possibly incompatible parameters
                    original_params = original_model.get_params()
                    
                    # For AdaBoostClassifier, special parameter handling is needed
                    if key == 'AdaBoostClassifier':
                        # Filter out parameters not supported by AdaBoost
                        filtered_params = {}
                        for param_name, param_value in original_params.items():
                            # AdaBoost doesn't accept sub-parameters of estimator, need to handle separately
                            if not param_name.startswith('estimator__'):
                                filtered_params[param_name] = param_value
                        temp_models[key] = model_class(**filtered_params)
                    else:
                        temp_models[key] = model_class(**original_params)
                
                # Directly use original model grid configuration
                temp_model_grid = self.model_grid
                
                # Perform grid search and model training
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
                
                # Perform grid search
                def grid_search_single_model(key):
                    print(f"正在为 {key} 执行网格搜索...")
                    
                    # Get model and corresponding hyperparameter grid
                    model = temp_models[key]
                    model_grid = temp_model_grid[key]
                    
                    # Create GridSearchCV object and perform grid search
                    Grid = GridSearchCV(model, model_grid, cv=5, scoring='accuracy', n_jobs=N_JOBS)  # Use configured CPU cores
                    Grid.fit(X_train, y_train)
                    
                    # 输出最佳参数和得分
                    print(f"  最佳参数: {Grid.best_params_}")
                    print(f"  最佳交叉验证得分 = {Grid.best_score_:.4f}")
                    
                    # 调试: 检查AdaBoost参数是否有效
                    if key == 'AdaBoostClassifier':
                        best_estimator = Grid.best_estimator_
                        if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
                            base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
                            print(f"  基估计器类型: {type(base_est).__name__}")
                            if hasattr(base_est, 'max_depth'):
                                print(f"  基估计器深度: {base_est.max_depth}")
                    
                    return key, Grid
                
                # Use parallel processing to perform grid search
                grid_results = Parallel(n_jobs=N_JOBS)(delayed(grid_search_single_model)(key) for key in self.keys)
                
                # Collect grid search results
                for key, grid in grid_results:
                    temp_grid[key] = grid
                    temp_cv_acc[key].append(grid.best_score_)
                
                # Parallel model training and evaluation
                def train_and_evaluate_single_model(key):
                    print(f"正在训练和测试 {key}...")
                    
                    # Get model and optimal parameters
                    model = temp_models[key]
                    model.set_params(**temp_grid[key].best_params_)
                    
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predict on test set
                    predictions = model.predict(X_test)
                    
                    # Calculate evaluation metrics
                    acc = metrics.accuracy_score(y_test, predictions)
                    
                    # Calculate F1 score, handle possible warnings
                    try:
                        f_score = metrics.f1_score(y_test, predictions, zero_division=0)
                    except ValueError:
                        # If y_test and predictions have different lengths, set to 0
                        f_score = 0.0
                    
                    # Calculate precision when predicting 1 (Precision for 1)
                    pred_1_mask = predictions == 1
                    if np.sum(pred_1_mask) > 0:
                        precision_1 = np.mean(y_test[pred_1_mask] == 1)
                    else:
                        precision_1 = 0.0  # If no samples predicted as 1, precision is 0
                    
                    # Calculate precision when predicting 0 (Precision for 0)
                    pred_0_mask = predictions == 0
                    if np.sum(pred_0_mask) > 0:
                        precision_0 = np.mean(y_test[pred_0_mask] == 0)
                    else:
                        precision_0 = 0.0  # If no samples predicted as 0, precision is 0
                    
                    # Calculate counts of predictions that are 1 and 0
                    pred_count_1 = np.sum(predictions == 1)
                    pred_count_0 = np.sum(predictions == 0)
                    
                    print(f"  测试准确率 = {acc:.4f}")
                    print(f"  预测为1时实际为1的精确率 = {precision_1:.4f}")
                    print(f"  预测为0时实际为0的精确率 = {precision_0:.4f}")
                    print(f"  预测为1的数量 = {pred_count_1}")
                    print(f"  预测为0的数量 = {pred_count_0}")
                    
                    # 提取特征重要性
                    feature_importance = None
                    if key == 'SVC':
                        # Support Vector Machine model feature importance handling
                        if temp_grid[key].best_params_.get('kernel') == 'linear':
                            # Linear kernel: Use coefficients as feature importance
                            feature_importance = dict(zip(range(0, 64, 1), model.coef_[0]))
                    else:
                        # Tree models: Use feature_importances_ attribute
                        feature_importance = dict(zip(range(0, 64, 1), model.feature_importances_))
                    
                    return key, predictions.tolist(), y_test.tolist(), acc, f_score, precision_1, precision_0, pred_count_1, pred_count_0, feature_importance
                
                # Use parallel processing to perform model training and evaluation
                model_results = Parallel(n_jobs=N_JOBS)(delayed(train_and_evaluate_single_model)(key) for key in self.keys)
                
                # Collect model training results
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
                print(f"  滚动窗口 {window_idx} 训练和评估耗时: {end_time - start_time:.2f} 秒")
                
                # Return all results for current window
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
            
            # Get all window indices
            window_indices = list(range(0, max_range, self.pred_sec))
            
            # Use parallel processing to execute all rolling windows
            all_window_results = Parallel(n_jobs=N_JOBS)(delayed(process_single_window)(i) for i in window_indices)
            
            # Collect results to instance variables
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
            
            # Summarize single day results to multi-day storage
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
            
            # Generate daily performance summary table
            self.summary_day.append(self.score_summary(sort_by='Accuracy_mean'))
    
    def set_list(self) -> None:
        """
        Initialize single day result storage dictionary
        
        Create empty lists for each model to store single day prediction results and evaluation metrics.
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
        Initialize multi-day result storage dictionary
        
        Create empty lists for each model to store multi-day summary results.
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
        Generate performance summary statistics table
        
        Calculate accuracy statistics (mean, std, max, min) and F1 scores for each model.
        
        Args:
            sort_by: Column name to sort by, default is 'Accuracy_mean'
            
        Returns:
            DataFrame containing performance statistics
        """
        # Calculate all statistical indicators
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
            # Directly calculate statistics for all values, consistent with original Notebook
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
        
        # Build summary DataFrame
        summary = pd.DataFrame({
            'Estimator': estimators,
            'Accuracy_mean': acc_means,
            'Accuracy_std': acc_stds,
            'Accuracy_max': acc_maxs,
            'Accuracy_min': acc_mins,
            'F_score': fscores,
            'Precision_1_mean': precision_1_means,  # Mean of precision when predicting 1
            'Precision_0_mean': precision_0_means,  # Mean of precision when predicting 0
            'Pred_Count_1_mean': pred_count_1_means,  # Mean count of predictions that are 1
            'Pred_Count_0_mean': pred_count_0_means   # Mean count of predictions that are 0
        })
        
        # Set index name
        summary.index.rename('Ranking', inplace=True)
        
        # Sort by specified column
        return summary.sort_values(by=[sort_by], ascending=False)


# ==================== Visualization Functions ====================

def create_visualizations(pip: Model_Selection, data_2014: List[pd.DataFrame], 
                         day_trade: List[List[int]]) -> None:
    """
    Generate all visualization charts and save to output directory
    
    Args:
        pip: Trained Model_Selection instance
        data_2014: Dataset list
        day_trade: Date configuration
    """
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")
    
    # Set plot style
    sns.set_style("whitegrid")
    
    # 1. Price trend chart (requires columns 66 and 67, not available in current data files)
    print("\n跳过价格趋势图 (数据文件不包含价格列)...")
    # Original code requires columns 66 and 67, but current data files only have 0-64 columns
    # If data contains these columns, uncomment the following code
    # plt.figure(figsize=(18, 6))
    # color_ = ['r', 'b']
    # plt.plot(data_2014[0]['66'], label='Best ask price', color=color_[1])
    # plt.plot(data_2014[0]['67'], label='Best bid price', color=color_[0])
    # plt.legend(loc=0)
    # plt.xlabel('Time(seconds)', size=15)
    # plt.ylabel('Price', size=15)
    # plt.savefig(os.path.join(OUTPUT_DIR, 'price_trend.png'), dpi=150, bbox_inches='tight')
    # plt.close()
    # print(f"  Saved: {os.path.join(OUTPUT_DIR, 'price_trend.png')}")
    
    # 2. Model accuracy comparison chart
    print("正在生成模型准确率比较图...")
    plt.figure(figsize=(18, 6))
    for key in pip.keys:
        plt.plot(np.array(pip.acc_day[key])[0], '-o', label=key, lw=1, markersize=3)
    plt.legend(loc=0)
    plt.ylim(-0.5, 1.5)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Accuracy', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'accuracy_comparison.png')}")
    
    # 3. Cross-validation score chart
    print("正在生成交叉验证得分图...")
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
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'cv_scores.png')}")

    # Calculate best cross-validation scores (for subsequent charts)
    best_cv_score = []
    for j in range(0, len(pip.cv_acc_day[pip.keys[0]][0]), 1):
        max_al = {}
        for i in range(0, len(pip.keys), 1):
            max_al[pip.keys[i]] = np.array(pip.cv_acc_day[pip.keys[i]])[0][j]
        top_cv_acc = sorted(max_al.items(), key=lambda x: x[1], reverse=True)[0:1][0]
        best_cv_score.append(top_cv_acc[1])
    
    # 4. Best model score chart
    print("正在生成最佳模型得分图...")
    plt.figure(figsize=(18, 6))
    plt.plot(best_cv_score, '-o', label='Best Cross-Validation 5-Fold Score', color='violet', lw=1, markersize=5)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Cross-Validation Average Accuracy', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_cv_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'best_cv_scores.png')}")
    
    generate_precision_1_chart(pip)
    save_model_results_to_csv(pip)
    # 7. P&L backtest chart
    print("正在生成盈亏回测图...")
    generate_pnl_backtest(pip, data_2014)

    # Note: Precision when predicting 1 chart is generated in step 6 to avoid duplication


def generate_pnl_backtest(pip: Model_Selection, data_2014: List[pd.DataFrame]) -> None:
    """
    Generate P&L backtest chart
    
    Calculate trading P&L based on best model selection, and visualize single P&L and cumulative P&L.
    Note: Requires data files to contain columns 65 and 67 (spread and price information).
    
    Args:
        pip: Trained Model_Selection instance
        data_2014: Dataset list
    """
    # Enable P&L backtest functionality
    dict_ = {}
    dict_['cum_profit'] = []
    dict_['Best_cv_score'] = []
    
    for day in range(0, 1, 1):
        cum_profit_label = []
        cum_profit = []
        best_cv_score = []
        
        # Check if required columns exist in the data
        if '65' not in data_2014[day].columns or '67' not in data_2014[day].columns:
            print(f"  数据文件中缺少列65或67，无法执行回测。请确保数据包含spread和价格信息。")
            return
        
        spread = 0.2 * data_2014[day]['65'][1800:][9::10].values
        loss = 0.2 * (data_2014[0]['67'][1800:9000-600][9::10].values - 
                     data_2014[day]['67'][1800+600:9000][9::10].values)
        # Loop through each rolling training window result to determine if a trade occurs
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
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'pnl_backtest.png')}")


# ==================== Additional Functions for New Metrics and CSV Export ====================

def generate_precision_1_chart(pip: Model_Selection) -> None:
    """
    Generate charts for precision when predicting 1 (precision for 1: when model predicts 1, how often is it actually 1)
    
    Args:
        pip: Trained Model_Selection instance
    """
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")
    
    # Set plot style
    sns.set_style("whitegrid")
    
    # Generate chart for precision when predicting 1 (each rolling window test set)
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 1 (Predicted=1, Actual=1)', size=15)
    plt.title('Precision for 1 in Each Rolling Window Test Set', size=16)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'precision_1_chart.png')}")
    
    # Generate chart for precision when predicting 0 (each rolling window test set)
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 0 (Predicted=0, Actual=0)', size=15)
    plt.title('Precision for 0 in Each Rolling Window Test Set', size=16)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'precision_0_chart.png')}")
    
    # Generate chart for predicted count 1 (each rolling window test set)
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 1', size=15)
    plt.title('Predicted Count 1 in Each Rolling Window Test Set', size=16)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png')}")
    
    # Generate chart for predicted count 0 (each rolling window test set)
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 0', size=15)
    plt.title('Predicted Count 0 in Each Rolling Window Test Set', size=16)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png')}")


def save_model_results_to_csv(pip: Model_Selection) -> None:
    """
    Save all model results to CSV files
    
    Args:
        pip: Trained Model_Selection instance
    """
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")
    
    # Save detailed results for each model
    for key in pip.keys:
        # Create DataFrame to store each model's detailed results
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
        
        # Save to CSV file
        csv_path = os.path.join(OUTPUT_DIR, f'{key}_detailed_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"  已保存 {key} 详细结果: {csv_path}")
    
    # Save summary of all models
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
    print(f"  已保存所有模型汇总: {all_results_path}")
    
    # Save rolling window data for all models
    for key in pip.keys:
        # Create rolling window data for each model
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
        print(f"  已保存 {key} 滚动窗口数据: {window_path}")
    
    # Save predict_values_day data for P&L backtesting
    save_predict_values_day(pip)


def save_predict_values_day(pip: Model_Selection) -> None:
    """
    Save predict_values_day data to allow separate P&L backtesting
    
    Args:
        pip: Trained Model_Selection instance
    """
    import pickle
    
    # Save predict_values_day data
    predict_values_path = os.path.join(OUTPUT_DIR, 'predict_values_day.pkl')
    with open(predict_values_path, 'wb') as f:
        pickle.dump(pip.predict_values_day, f)
    print(f"  已保存预测值数据: {predict_values_path}")
    
    # Save true_values_day data
    true_values_path = os.path.join(OUTPUT_DIR, 'true_values_day.pkl')
    with open(true_values_path, 'wb') as f:
        pickle.dump(pip.true_values_day, f)
    print(f"  已保存真实值数据: {true_values_path}")
    
    # Save cv_acc_day data
    cv_acc_path = os.path.join(OUTPUT_DIR, 'cv_acc_day.pkl')
    with open(cv_acc_path, 'wb') as f:
        pickle.dump(pip.cv_acc_day, f)
    print(f"  已保存交叉验证准确率数据: {cv_acc_path}")
    
    # Save model keys
    keys_path = os.path.join(OUTPUT_DIR, 'model_keys.pkl')
    with open(keys_path, 'wb') as f:
        pickle.dump(pip.keys, f)
    print(f"  已保存模型键: {keys_path}")


def load_and_run_pnl_backtest(data_2014: List[pd.DataFrame], output_dir: str = OUTPUT_DIR) -> None:
    """
    Load saved prediction data and run P&L backtest separately
    
    Args:
        data_2014: Dataset list
        output_dir: Output directory where prediction data is saved
    """
    import pickle
    
    # Load saved data
    predict_values_path = os.path.join(output_dir, 'predict_values_day.pkl')
    true_values_path = os.path.join(output_dir, 'true_values_day.pkl')
    cv_acc_path = os.path.join(output_dir, 'cv_acc_day.pkl')
    keys_path = os.path.join(output_dir, 'model_keys.pkl')
    
    if not all(os.path.exists(path) for path in [predict_values_path, true_values_path, cv_acc_path, keys_path]):
        print(f"  错误: 找不到预测数据文件，请先运行完整模型训练流程。")
        return
    
    with open(predict_values_path, 'rb') as f:
        predict_values_day = pickle.load(f)
    
    with open(true_values_path, 'rb') as f:
        true_values_day = pickle.load(f)
    
    with open(cv_acc_path, 'rb') as f:
        cv_acc_day = pickle.load(f)
    
    with open(keys_path, 'rb') as f:
        keys = pickle.load(f)
    
    # Create a temporary pip object with loaded data
    class TempPip:
        def __init__(self, predict_values_day, true_values_day, cv_acc_day, keys):
            self.predict_values_day = predict_values_day
            self.true_values_day = true_values_day
            self.cv_acc_day = cv_acc_day
            self.keys = keys
    
    temp_pip = TempPip(predict_values_day, true_values_day, cv_acc_day, keys)
    
    # Run P&L backtest
    generate_pnl_backtest(temp_pip, data_2014)
    print(f"  P&L回测完成")


def plot_from_csv(csv_file_path: str, output_dir: str = './output/', model_name: str = 'Model') -> None:
    """
    Plot charts from CSV file
    
    Args:
        csv_file_path: CSV file path
        output_dir: Output directory
        model_name: Model name
    """
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")
    
    # 读取CSV文件
    df = pd.read_csv(csv_file_path)
    
    # Set plot style
    sns.set_style("whitegrid")
    
    # Generate chart for precision when predicting 1
    if 'Precision_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 1', size=15)
        plt.title(f'Precision for 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成精确率1图表: {os.path.join(output_dir, f'{model_name}_precision_1_chart.png')}")
    
    # Generate chart for precision when predicting 0
    if 'Precision_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 0', size=15)
        plt.title(f'Precision for 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成精确率0图表: {os.path.join(output_dir, f'{model_name}_precision_0_chart.png')}")
    
    # Generate chart for predicted count 1
    if 'Pred_Count_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 1', size=15)
        plt.title(f'Predicted Count 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成预测计数1图表: {os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png')}")
    
    # Generate chart for predicted count 0
    if 'Pred_Count_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 0', size=15)
        plt.title(f'Predicted Count 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成预测计数0图表: {os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png')}")
    
    # Generate accuracy chart
    if 'Test_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Test_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Test Accuracy', size=15)
        plt.title(f'Test Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成准确率图表: {os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png')}")
    
    # Generate F1 score chart
    if 'F1_Score' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['F1_Score'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('F1 Score', size=15)
        plt.title(f'F1 Score - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_f1_score_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成F1得分图表: {os.path.join(output_dir, f'{model_name}_f1_score_chart.png')}")
    
    # Generate cross-validation accuracy chart
    if 'CV_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['CV_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('CV Accuracy', size=15)
        plt.title(f'CV Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已从CSV生成交叉验证准确率图表: {os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png')}")


def plot_all_models_from_csv(detailed_results_dir: str = './output/', output_dir: str = './output/') -> None:
    """
    Generate comprehensive charts from CSV files of all models
    
    Args:
        detailed_results_dir: Directory containing detailed results CSV files
        output_dir: Output directory
    """
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")
    
    # Find all detailed results CSV files for models
    import glob
    csv_files = glob.glob(os.path.join(detailed_results_dir, '*_detailed_results.csv'))
    
    if not csv_files:
        print(f"在目录中未找到详细结果CSV文件: {detailed_results_dir}")
        return
    
    # Set plot style
    sns.set_style("whitegrid")
    
    # Read data for all models and generate comprehensive charts
    model_data = {}
    for csv_file in csv_files:
        model_name = os.path.basename(csv_file).replace('_detailed_results.csv', '')
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    # Generate comparison chart for precision when predicting 1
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
    print(f"  已生成所有模型精确率1比较图表: {os.path.join(output_dir, 'all_models_precision_1_comparison.png')}")
    
    # Generate comparison chart for precision when predicting 0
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
    print(f"  已生成所有模型精确率0比较图表: {os.path.join(output_dir, 'all_models_precision_0_comparison.png')}")
    
    # Generate comparison chart for predicted count 1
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
    print(f"  已生成所有模型预测计数1比较图表: {os.path.join(output_dir, 'all_models_pred_count_1_comparison.png')}")
    
    # Generate comparison chart for predicted count 0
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
    print(f"  已生成所有模型预测计数0比较图表: {os.path.join(output_dir, 'all_models_pred_count_0_comparison.png')}")
    
    # Generate comparison chart for accuracy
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
    print(f"  已生成所有模型测试准确率比较图表: {os.path.join(output_dir, 'all_models_test_accuracy_comparison.png')}")
    
    # Generate comparison chart for F1 score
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
    print(f"  已生成所有模型F1得分比较图表: {os.path.join(output_dir, 'all_models_f1_score_comparison.png')}")


# ==================== Main Execution Flow ====================

def main():
    """
    Main execution function
    
    Execute the complete model selection process, including:
    1. Data loading
    2. Model configuration
    3. Training and evaluation
    4. Result visualization
    """
    print("="*60)
    print("  高频限价订单簿交易预测 - 模型选择")
    print("="*60)
    
    # -------------------- 1. Data Loading --------------------
    print("\n[步骤 1] 正在加载数据...")
    try:
        data_2014_up, data_2014_down = read_csv(DAY_TRADE)
        print(f"成功加载 {len(data_2014_up)} 个UP数据文件")
        print(f"成功加载 {len(data_2014_down)} 个DOWN数据文件")
        
        # Use UP data for training (can choose DOWN data as needed)
        data_2014 = data_2014_up
        print(f"数据形状: {data_2014[0].shape}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # -------------------- 2. Model Configuration --------------------
    print("\n[步骤 2] 配置模型...")
    
    # Define candidate models - Optimize parameters for better performance
    models = {
        'RandomForestClassifier': RandomForestClassifier(random_state=0, n_jobs=-1),  # Use all CPU cores
        'ExtraTreesClassifier': ExtraTreesClassifier(random_state=0, n_jobs=-1),  # Use all CPU cores
        'AdaBoostClassifier': AdaBoostClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=10,
            random_state=0
        ),
        'GradientBoostingClassifier': GradientBoostingClassifier(random_state=0),
        'SVC': SVC(probability=True, random_state=0),
    }
    
    # Define hyperparameter grid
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
            # Use estimator__ prefix to access base estimator parameters (new sklearn version)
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
    
    print(f"已配置 {len(models)} 个候选模型:")
    for model_name in models.keys():
        print(f"  - {model_name}")
    
    # -------------------- 3. Model Training and Evaluation --------------------
    print("\n[步骤 3] 开始模型训练和评估...")
    print(f"训练窗口大小: {LATEST_SEC} 秒")
    print(f"预测窗口大小: {PRED_SEC} 秒")
    print(f"处理天数: {DAY}")
    
    # Instantiate model selection class
    pip = Model_Selection(models, model_grid_params, data_2014, LATEST_SEC, PRED_SEC, DAY)
    
    # Execute complete process
    start = time.time()
    pip.pipline()
    end = time.time()
    
    print(f"\n训练完成! 总耗时 = {end - start:.2f} 秒")
    
    # -------------------- 4. Result Summary --------------------
    print("\n[步骤 4] 生成结果汇总...")
    
    # Display performance summary table
    for day_idx, summary in enumerate(pip.summary_day):
        print(f"\n第 {day_idx + 1} 天性能汇总:")
        print(summary)
        
        # Save summary table as CSV
        summary_path = os.path.join(OUTPUT_DIR, f'summary_day_{day_idx}.csv')
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
        summary.to_csv(summary_path)
        print(f"汇总已保存: {summary_path}")
    
    # -------------------- 5. Visualization Generation --------------------
    print("\n[步骤 5] 生成可视化图表...")
    create_visualizations(pip, data_2014, DAY_TRADE)
    
    # -------------------- 6. Generate Additional Charts and Save Results --------------------
    print("\n[步骤 6] 生成附加图表并保存结果...")
    # generate_precision_1_chart(pip)
    # save_model_results_to_csv(pip)
    
    print("\n" + "="*60)
    print("  所有任务完成!")
    print("="*60)
    print(f"\n输出文件保存在: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == '__main__':
    main()