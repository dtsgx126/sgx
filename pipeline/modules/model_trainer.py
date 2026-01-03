"""
滚动窗口训练模块

功能: 实现滚动窗口训练框架
- 5折交叉验证选择最优超参数
- 5个机器学习模型并行训练
- 动态选择每个窗口的最优模型
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from datetime import datetime
import logging
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    滚动窗口训练器类
    
    根据设计文档第6.2节"滚动窗口训练框架":
    - 训练窗口: latest_sec秒(默认1800秒 = 30分钟)
    - 预测窗口: pred_sec秒(默认10秒)
    - 5折交叉验证选择最优超参数
    - 动态选择最优模型
    """
    
    def __init__(
        self,
        latest_sec: int = 1800,
        pred_sec: int = 10,
        cv_folds: int = 5,
        n_jobs: int = -1
    ):
        """
        初始化训练器
        
        Args:
            latest_sec: 训练窗口长度(秒),默认1800秒(30分钟)
            pred_sec: 预测窗口长度(秒),默认10秒
            cv_folds: 交叉验证折数,默认5
            n_jobs: 并行任务数,-1表示使用所有CPU核心
        """
        self.latest_sec = latest_sec
        self.pred_sec = pred_sec
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs
        
        # 初始化模型参数网格
        self._init_model_params()
        
        logger.info(f"ModelTrainer初始化:")
        logger.info(f"  训练窗口: {latest_sec}秒")
        logger.info(f"  预测窗口: {pred_sec}秒")
        logger.info(f"  交叉验证折数: {cv_folds}")
        logger.info(f"  并行任务数: {n_jobs}")
    
    def _init_model_params(self):
        """
        初始化模型参数网格
        
        根据设计文档第6.2节定义的模型池和超参数
        """
        self.model_configs = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'ExtraTrees': {
                'model': ExtraTreesClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'AdaBoost': {
                'model': AdaBoostClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 1.0]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.5],
                    'subsample': [0.8, 1.0],
                    'max_depth': [3, 5, 7]
                }
            },
            'SVC': {
                'model': SVC(random_state=42),
                'params': {
                    'kernel': ['rbf', 'linear'],
                    'C': [0.1, 1, 10],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        
        logger.info(f"初始化{len(self.model_configs)}个模型配置")
    
    def train_single_window(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        window_idx: int
    ) -> Dict[str, Any]:
        """
        训练单个时间窗口
        
        Args:
            X_train: 训练特征矩阵
            y_train: 训练标签
            X_test: 测试特征矩阵
            y_test: 测试标签
            window_idx: 窗口索引
        
        Returns:
            results: 训练结果字典,包含所有模型的性能和最优模型
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"训练窗口 #{window_idx}")
        logger.info(f"  训练集大小: {X_train.shape}")
        logger.info(f"  测试集大小: {X_test.shape}")
        logger.info(f"  训练集标签分布: {np.bincount(y_train)}")
        logger.info(f"  测试集标签分布: {np.bincount(y_test)}")
        logger.info(f"{'='*60}")
        
        results = {
            'window_idx': window_idx,
            'train_size': len(y_train),
            'test_size': len(y_test),
            'models': {},
            'best_model_name': None,
            'best_model': None,
            'best_cv_score': -np.inf,
            'predictions': None,
            'test_accuracy': 0.0,
            'test_f1': 0.0
        }
        
        # 训练所有模型
        for model_name, config in self.model_configs.items():
            logger.info(f"\n训练 {model_name}...")
            
            try:
                # GridSearchCV交叉验证
                cv = StratifiedKFold(
                    n_splits=self.cv_folds,
                    shuffle=True,
                    random_state=42
                )
                
                grid_search = GridSearchCV(
                    estimator=config['model'],
                    param_grid=config['params'],
                    cv=cv,
                    scoring='accuracy',
                    n_jobs=self.n_jobs,
                    verbose=0
                )
                
                # 训练
                grid_search.fit(X_train, y_train)
                
                # 测试集预测
                y_pred = grid_search.predict(X_test)
                test_acc = accuracy_score(y_test, y_pred)
                test_f1 = f1_score(y_test, y_pred, average='binary')
                
                # 记录结果
                model_result = {
                    'cv_score': grid_search.best_score_,
                    'best_params': grid_search.best_params_,
                    'test_accuracy': test_acc,
                    'test_f1': test_f1,
                    'predictions': y_pred
                }
                results['models'][model_name] = model_result
                
                logger.info(f"  CV得分: {grid_search.best_score_:.4f}")
                logger.info(f"  测试准确率: {test_acc:.4f}")
                logger.info(f"  测试F1: {test_f1:.4f}")
                logger.info(f"  最优参数: {grid_search.best_params_}")
                
                # 更新最优模型
                if grid_search.best_score_ > results['best_cv_score']:
                    results['best_cv_score'] = grid_search.best_score_
                    results['best_model_name'] = model_name
                    results['best_model'] = grid_search.best_estimator_
                    results['predictions'] = y_pred
                    results['test_accuracy'] = test_acc
                    results['test_f1'] = test_f1
                
            except Exception as e:
                logger.error(f"  训练{model_name}失败: {str(e)}")
                continue
        
        logger.info(f"\n窗口 #{window_idx} 最优模型: {results['best_model_name']}")
        logger.info(f"  CV得分: {results['best_cv_score']:.4f}")
        logger.info(f"  测试准确率: {results['test_accuracy']:.4f}")
        logger.info(f"  测试F1: {results['test_f1']:.4f}")
        
        return results
    
    def rolling_window_train(
        self,
        features_df: pd.DataFrame,
        label_col: str = 'label',
        time_col: Optional[str] = 'time_second_basic'
    ) -> List[Dict[str, Any]]:
        """
        滚动窗口训练
        
        Args:
            features_df: 特征DataFrame,包含标签列
            label_col: 标签列名
            time_col: 时间列名(可选,用于时间序列划分)
        
        Returns:
            all_results: 所有窗口的训练结果列表
        """
        if features_df.empty:
            logger.warning("输入DataFrame为空")
            return []
        
        # 验证列存在
        if label_col not in features_df.columns:
            raise ValueError(f"DataFrame缺少标签列: {label_col}")
        
        # 提取特征和标签
        # 排除标签列和价格列(价格仅用于回测)
        exclude_cols = [label_col, 'bid_price_1', 'ask_price_1', 'time_second_basic']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        X = features_df[feature_cols].values
        y = features_df[label_col].values
        
        total_samples = len(y)
        logger.info(f"\n开始滚动窗口训练:")
        logger.info(f"  总样本数: {total_samples}")
        logger.info(f"  特征维度: {X.shape[1]}")
        logger.info(f"  训练窗口: {self.latest_sec}秒")
        logger.info(f"  预测窗口: {self.pred_sec}秒")
        
        # 计算窗口数量
        max_start_idx = total_samples - self.latest_sec - self.pred_sec
        if max_start_idx <= 0:
            logger.warning(
                f"数据长度不足以进行滚动窗口训练: "
                f"需要至少{self.latest_sec + self.pred_sec}个样本"
            )
            return []
        
        # 滚动窗口训练
        all_results = []
        window_idx = 0
        
        for start_idx in range(0, max_start_idx, self.pred_sec):
            train_start = start_idx
            train_end = start_idx + self.latest_sec
            test_start = train_end
            test_end = min(test_start + self.pred_sec, total_samples)
            
            # 提取训练集和测试集
            X_train = X[train_start:train_end]
            y_train = y[train_start:train_end]
            X_test = X[test_start:test_end]
            y_test = y[test_start:test_end]
            
            # 检查标签分布
            if len(np.unique(y_train)) < 2:
                logger.warning(
                    f"窗口 #{window_idx} 训练集标签单一,跳过"
                )
                window_idx += 1
                continue
            
            if len(np.unique(y_test)) < 2:
                logger.warning(
                    f"窗口 #{window_idx} 测试集标签单一,跳过"
                )
                window_idx += 1
                continue
            
            # 训练单个窗口
            results = self.train_single_window(
                X_train, y_train, X_test, y_test, window_idx
            )
            
            # 添加时间信息
            results['train_start_idx'] = train_start
            results['train_end_idx'] = train_end
            results['test_start_idx'] = test_start
            results['test_end_idx'] = test_end
            
            all_results.append(results)
            window_idx += 1
        
        logger.info(f"\n滚动窗口训练完成,共训练{len(all_results)}个窗口")
        
        return all_results
    
    def generate_summary_report(
        self,
        all_results: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        生成训练摘要报告
        
        Args:
            all_results: 所有窗口的训练结果
        
        Returns:
            summary_df: 摘要报告DataFrame
        """
        if not all_results:
            logger.warning("没有训练结果")
            return pd.DataFrame()
        
        # 构造摘要数据
        summary_data = []
        
        for result in all_results:
            row = {
                'window_idx': result['window_idx'],
                'train_size': result['train_size'],
                'test_size': result['test_size'],
                'best_model': result['best_model_name'],
                'best_cv_score': result['best_cv_score'],
                'test_accuracy': result['test_accuracy'],
                'test_f1': result['test_f1']
            }
            
            # 添加所有模型的CV得分
            for model_name, model_result in result['models'].items():
                row[f'{model_name}_cv'] = model_result['cv_score']
                row[f'{model_name}_acc'] = model_result['test_accuracy']
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # 统计信息
        logger.info(f"\n训练摘要统计:")
        logger.info(f"  总窗口数: {len(summary_df)}")
        logger.info(f"  平均CV得分: {summary_df['best_cv_score'].mean():.4f}")
        logger.info(f"  平均测试准确率: {summary_df['test_accuracy'].mean():.4f}")
        logger.info(f"  平均测试F1: {summary_df['test_f1'].mean():.4f}")
        logger.info(f"  最优模型分布:")
        for model_name, count in summary_df['best_model'].value_counts().items():
            logger.info(f"    {model_name}: {count}次")
        
        return summary_df


if __name__ == '__main__':
    # 测试代码
    print("=" * 60)
    print("模型训练模块测试")
    print("=" * 60)
    
    # 构造测试数据
    np.random.seed(42)
    n_samples = 2400  # 40分钟数据
    n_features = 64   # 3档配置的特征维度
    
    # 模拟特征矩阵
    X = np.random.randn(n_samples, n_features)
    
    # 模拟标签(30%为1)
    y = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    # 构造DataFrame
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols)
    df['label'] = y
    df['time_second_basic'] = np.arange(n_samples)
    
    print(f"\n测试数据:")
    print(f"  样本数: {n_samples}")
    print(f"  特征维度: {n_features}")
    print(f"  标签分布: Label=0: {np.sum(y==0)}, Label=1: {np.sum(y==1)}")
    
    # 测试1: 单窗口训练
    print("\n测试1: 单窗口训练")
    trainer = ModelTrainer(latest_sec=1800, pred_sec=10, cv_folds=3)
    
    X_train = X[:1800]
    y_train = y[:1800]
    X_test = X[1800:1810]
    y_test = y[1800:1810]
    
    result = trainer.train_single_window(X_train, y_train, X_test, y_test, 0)
    print(f"\n窗口0结果:")
    print(f"  最优模型: {result['best_model_name']}")
    print(f"  CV得分: {result['best_cv_score']:.4f}")
    print(f"  测试准确率: {result['test_accuracy']:.4f}")
    
    # 测试2: 滚动窗口训练(小规模)
    print("\n测试2: 滚动窗口训练")
    trainer_small = ModelTrainer(latest_sec=600, pred_sec=60, cv_folds=2)
    all_results = trainer_small.rolling_window_train(df)
    
    print(f"\n滚动窗口训练结果:")
    print(f"  训练窗口数: {len(all_results)}")
    
    # 测试3: 生成摘要报告
    if all_results:
        print("\n测试3: 生成摘要报告")
        summary_df = trainer_small.generate_summary_report(all_results)
        print(f"\n摘要报告(前5行):")
        print(summary_df.head())
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
