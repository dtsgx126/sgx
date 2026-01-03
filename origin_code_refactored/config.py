"""
全局配置文件

功能描述:
    集中管理项目的所有配置参数，包括路径、数据参数、特征工程参数、模型训练参数等
    
配置分类:
    1. 路径配置：项目目录、数据目录、输出目录
    2. 数据参数：订单簿深度、交易时段
    3. 特征工程参数：涨跌幅窗口、深度权重配置
    4. 模型训练参数：滚动窗口配置、超参数网格
    
修订: 2026-01-01 - Python 3.10+配置文件
"""
from pathlib import Path

# ========== 路径配置 ==========
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
LOG_DIR = PROJECT_ROOT / 'logs'

# 数据路径
RAW_DATA_DIR = DATA_DIR / 'raw'
ORDER_BOOK_DIR = OUTPUT_DIR / 'order_books'
FEATURE_DIR = OUTPUT_DIR / 'features'
MODEL_DIR = OUTPUT_DIR / 'models'
REPORT_DIR = OUTPUT_DIR / 'reports'

# ========== 数据参数 ==========
# 订单簿深度档数
ORDERBOOK_DEPTH = 3

# 时间配置
TRADING_START_TIME = '09:00:00'
TRADING_END_TIME = '16:00:00'
MORNING_SESSION = ('09:00:00', '11:30:00')
AFTERNOON_SESSION = ('13:00:00', '16:00:00')

# ========== 特征工程参数 ==========
# 涨跌幅回溯窗口（秒）
RISE_RATIO_WINDOWS = [360 + i * 30 for i in range(30)]  # 6-20.5分钟

# 深度权重配置（3档）
DEPTH_WEIGHT_CONFIGS = {
    '100': [100.0, 0.0, 0.0],
    '010': [0.0, 100.0, 0.0],
    '001': [0.0, 0.0, 100.0],
    '910': [90.0, 10.0, 0.0],
    '820': [80.0, 20.0, 0.0],
    '730': [70.0, 30.0, 0.0],
    '640': [60.0, 40.0, 0.0],
    '550': [50.0, 50.0, 0.0],
    '721': [70.0, 20.0, 10.0],
    '532': [50.0, 30.0, 20.0],
    '111': [1.0, 1.0, 1.0],
    '190': [10.0, 90.0, 0.0],
    '280': [20.0, 80.0, 0.0],
    '370': [30.0, 70.0, 0.0],
    '460': [40.0, 60.0, 0.0],
    '127': [10.0, 20.0, 70.0],
    '235': [20.0, 30.0, 50.0]
}

# ========== 模型训练参数 ==========
# 滚动窗口配置
TRAINING_WINDOW_SEC = 1800  # 30分钟
PREDICTION_WINDOW_SEC = 10  # 10秒
TRADED_TIME_SEC = 600  # 预测标签的时间窗口

# 交叉验证
CV_FOLDS = 5

# 模型超参数网格
MODEL_PARAM_GRIDS = {
    'RandomForestClassifier': {
        'max_features': [None],
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'criterion': ['gini', 'entropy'],
        'min_samples_leaf': [1, 3]
    },
    'ExtraTreesClassifier': {
        'max_features': [None],
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'criterion': ['gini', 'entropy'],
        'min_samples_leaf': [1, 3]
    },
    'AdaBoostClassifier': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0]
    },
    'GradientBoostingClassifier': {
        'max_features': [None],
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 3],
        'learning_rate': [0.01, 0.1, 0.5],
        'subsample': [0.8, 1.0]
    },
    'SVC': [
        {'kernel': ['rbf'], 'gamma': [1e-3, 1e-2, 1e-1], 'C': [1, 10, 100]},
        {'kernel': ['linear'], 'C': [1, 10, 100]}
    ]
}

# ========== 并行计算 ==========
N_JOBS = -1  # -1表示使用所有CPU核心

# ========== 日志配置 ==========
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
