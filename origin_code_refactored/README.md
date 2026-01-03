# Origin Code 代码转译项目

## 项目简介

本项目是对 `origin_code` 目录下Jupyter Notebook代码的Python 3.10+转译版本。主要功能包括：
- 订单簿数据重构
- 特征工程（涨跌幅+深度加权）
- 滚动窗口模型训练
- P&L回测分析

## 主要改进

### ✅ 语法升级
- Python 2 → Python 3.10+
- `print` 语句 → `print()` 函数
- `map(float, ...)` → `.astype(float)` 或列表推导
- `df.sort()` → `df.sort_values()`
- 字符串格式化 → f-string

### ✅ 库版本更新
- pandas >= 2.2.0
- numpy >= 1.26.0  
- scikit-learn >= 1.4.0
- matplotlib >= 3.8.0
- tqdm >= 4.66.0

### ✅ 代码质量提升
- **完整注释**: 每个函数都有详细的docstring
- **中文注释**: 关键计算逻辑添加中文说明
- **类型注解**: 使用Python 3.10+类型提示
- **进度可视化**: 集成tqdm进度条
- **结果保存**: 所有中间结果持久化

### ✅ 架构优化
- **模块化**: Notebook → Python模块
- **配置分离**: 统一配置文件`config.py`
- **日志系统**: 完整的logging支持
- **工具函数**: 公共函数提取到`utils.py`

## 目录结构

```
origin_code_refactored/
├── data_transformation/          # 数据转换模块
│   ├── order_book_transformer.py # 订单簿重构
│   ├── train_test_builder.py     # 特征工程
│   └── utils.py                   # 工具函数
├── feature_selection/             # 特征选择模块（待实现）
│   ├── feature_analyzer.py        # 特征分析
│   └── feature_extractor.py       # 特征提取
├── model_selection/               # 模型选择模块（待实现）
│   ├── rolling_trainer.py         # 滚动窗口训练
│   ├── model_config.py            # 模型配置
│   └── backtest.py                # 回测模块
├── outputs/                       # 输出目录
│   ├── order_books/               # 订单簿快照
│   ├── features/                  # 特征矩阵
│   ├── models/                    # 训练模型
│   └── reports/                   # 训练报告
├── logs/                          # 日志文件
├── config.py                      # 全局配置
├── main_pipeline.py               # 主流程（待实现）
├── requirements.txt               # 依赖清单
└── README.md                      # 本文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 订单簿重构

```python
from data_transformation.order_book_transformer import OrderBookTransformer

# 初始化转换器
transformer = OrderBookTransformer(best_price_number=3)

# 执行转换
output_file = transformer.transform(
    year=2014,
    month=1,
    day=2,
    path='/path/to/data/CN_Futures_',
    series='CNF14'
)

print(f'订单簿快照已保存至: {output_file}')
```

### 2. 特征工程

```python
from data_transformation.train_test_builder import TrainTestBuilder

# 初始化构建器
builder = TrainTestBuilder(orderbook_depth=3, traded_time=600)

# 构建特征
feature_paths = builder.build_features(month=1, day=2)

print(f'上午特征: {feature_paths["UP"]}')
print(f'下午特征: {feature_paths["DOWN"]}')
```

### 3. 模型训练（待实现）

```python
from model_selection.rolling_trainer import RollingWindowTrainer

# 待实现...
```

## 配置说明

所有配置参数集中在 `config.py`:

```python
# 订单簿深度
ORDERBOOK_DEPTH = 3

# 涨跌幅窗口（30个，从6分钟到20.5分钟）
RISE_RATIO_WINDOWS = [360 + i * 30 for i in range(30)]

# 深度权重配置（17组）
DEPTH_WEIGHT_CONFIGS = {
    '100': [100.0, 0.0, 0.0],
    '010': [0.0, 100.0, 0.0],
    # ... 更多配置
}

# 滚动窗口训练参数
TRAINING_WINDOW_SEC = 1800  # 30分钟
PREDICTION_WINDOW_SEC = 10   # 10秒
TRADED_TIME_SEC = 600        # 预测窗口
```

## 核心功能说明

### 订单簿重构

- **输入**: 逐笔委托数据CSV（TimeStamp, Price, QuantityDifference, BidOrAsk等）
- **输出**: 订单簿快照CSV（Bid, Bid_Quantity, Ask, Ask_Quantity）
- **算法**: 事件驱动订单簿维护，按时间戳采样快照

### 特征工程

**涨跌幅特征（30维）**:
- 30个时间窗口：360秒到1230秒（间隔30秒）
- 公式：`(当前价 - 窗口前价) / 窗口前价 * 100`

**深度加权特征（34维）**:
- 17组权重配置 × 2种计算方式（除法比 + 差分比）
- W_AB = Weight_Ask / Weight_Bid
- W_A_B = (Weight_Ask - Weight_Bid) / (Weight_Ask + Weight_Bid)

**交易标签**:
- Label=1: 当前买一价在未来10秒内能击穿卖一价（存在套利机会）
- Label=0: 不存在套利机会

### 模型训练

- **滚动窗口**: 训练窗口1800秒，预测窗口10秒
- **模型池**: RandomForest, ExtraTrees, AdaBoost, GradientBoosting, SVC
- **超参数优化**: GridSearchCV 5折交叉验证
- **模型选择**: 每个窗口选择CV得分最高的模型

## 开发规范

### 代码风格

- 遵循PEP 8规范
- 使用类型注解
- 函数必须有docstring
- 关键逻辑添加中文注释

### 注释模板

```python
def function_name(
    param1: int,
    param2: str
) -> tuple[int, str]:
    """
    函数功能简述
    
    功能:
        详细功能描述
        
    参数:
        param1: 参数1说明
        param2: 参数2说明
        
    返回:
        tuple: 返回值说明
        
    示例:
        >>> result = function_name(1, 'test')
    """
    # 关键逻辑的中文注释
    pass
```

### 进度条使用

```python
from tqdm import tqdm

for item in tqdm(items, desc='处理进度', unit='个'):
    # 处理逻辑
    pass
```

## 已完成功能

- ✅ 项目目录结构
- ✅ requirements.txt
- ✅ config.py（全局配置）
- ✅ data_transformation/utils.py（工具函数）
- ✅ data_transformation/order_book_transformer.py（订单簿重构）
- ✅ data_transformation/train_test_builder.py（特征工程）
- ✅ README.md（本文档）

## 待实现功能

- ⏳ feature_selection/feature_analyzer.py
- ⏳ feature_selection/feature_extractor.py
- ⏳ model_selection/rolling_trainer.py
- ⏳ model_selection/model_config.py
- ⏳ model_selection/backtest.py
- ⏳ main_pipeline.py（端到端流程）

## 对比原始代码

| 特性 | 原始代码 | 转译后代码 |
|------|----------|-----------|
| Python版本 | 2.7 | 3.10+ |
| 代码形式 | Jupyter Notebook | Python模块 |
| 类型注解 | ❌ | ✅ |
| 函数注释 | 部分 | 完整 |
| 中文注释 | 少量 | 关键逻辑全覆盖 |
| 进度可视化 | ❌ | ✅ tqdm |
| 结果保存 | 部分 | 全部持久化 |
| 日志系统 | print | logging |
| 配置管理 | 硬编码 | config.py |

## 注意事项

1. **数据路径**: 需要根据实际情况调整数据文件路径
2. **内存占用**: 处理大文件时注意内存使用
3. **计算时间**: 特征工程和模型训练可能耗时较长
4. **Python版本**: 需要Python 3.10或更高版本

## 许可证

本项目基于原始项目进行转译，保留原作者版权。

## 联系方式

如有问题，请通过项目Issues反馈。
# Origin Code 代码转译项目

## 项目简介

本项目是对 `origin_code` 目录下Jupyter Notebook代码的Python 3.10+转译版本。主要功能包括：
- 订单簿数据重构
- 特征工程（涨跌幅+深度加权）
- 滚动窗口模型训练
- P&L回测分析

## 主要改进

### ✅ 语法升级
- Python 2 → Python 3.10+
- `print` 语句 → `print()` 函数
- `map(float, ...)` → `.astype(float)` 或列表推导
- `df.sort()` → `df.sort_values()`
- 字符串格式化 → f-string

### ✅ 库版本更新
- pandas >= 2.2.0
- numpy >= 1.26.0  
- scikit-learn >= 1.4.0
- matplotlib >= 3.8.0
- tqdm >= 4.66.0

### ✅ 代码质量提升
- **完整注释**: 每个函数都有详细的docstring
- **中文注释**: 关键计算逻辑添加中文说明
- **类型注解**: 使用Python 3.10+类型提示
- **进度可视化**: 集成tqdm进度条
- **结果保存**: 所有中间结果持久化

### ✅ 架构优化
- **模块化**: Notebook → Python模块
- **配置分离**: 统一配置文件`config.py`
- **日志系统**: 完整的logging支持
- **工具函数**: 公共函数提取到`utils.py`

## 目录结构

```
origin_code_refactored/
├── data_transformation/          # 数据转换模块
│   ├── order_book_transformer.py # 订单簿重构
│   ├── train_test_builder.py     # 特征工程
│   └── utils.py                   # 工具函数
├── feature_selection/             # 特征选择模块（待实现）
│   ├── feature_analyzer.py        # 特征分析
│   └── feature_extractor.py       # 特征提取
├── model_selection/               # 模型选择模块（待实现）
│   ├── rolling_trainer.py         # 滚动窗口训练
│   ├── model_config.py            # 模型配置
│   └── backtest.py                # 回测模块
├── outputs/                       # 输出目录
│   ├── order_books/               # 订单簿快照
│   ├── features/                  # 特征矩阵
│   ├── models/                    # 训练模型
│   └── reports/                   # 训练报告
├── logs/                          # 日志文件
├── config.py                      # 全局配置
├── main_pipeline.py               # 主流程（待实现）
├── requirements.txt               # 依赖清单
└── README.md                      # 本文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 订单簿重构

```python
from data_transformation.order_book_transformer import OrderBookTransformer

# 初始化转换器
transformer = OrderBookTransformer(best_price_number=3)

# 执行转换
output_file = transformer.transform(
    year=2014,
    month=1,
    day=2,
    path='/path/to/data/CN_Futures_',
    series='CNF14'
)

print(f'订单簿快照已保存至: {output_file}')
```

### 2. 特征工程

```python
from data_transformation.train_test_builder import TrainTestBuilder

# 初始化构建器
builder = TrainTestBuilder(orderbook_depth=3, traded_time=600)

# 构建特征
feature_paths = builder.build_features(month=1, day=2)

print(f'上午特征: {feature_paths["UP"]}')
print(f'下午特征: {feature_paths["DOWN"]}')
```

### 3. 模型训练（待实现）

```python
from model_selection.rolling_trainer import RollingWindowTrainer

# 待实现...
```

## 配置说明

所有配置参数集中在 `config.py`:

```python
# 订单簿深度
ORDERBOOK_DEPTH = 3

# 涨跌幅窗口（30个，从6分钟到20.5分钟）
RISE_RATIO_WINDOWS = [360 + i * 30 for i in range(30)]

# 深度权重配置（17组）
DEPTH_WEIGHT_CONFIGS = {
    '100': [100.0, 0.0, 0.0],
    '010': [0.0, 100.0, 0.0],
    # ... 更多配置
}

# 滚动窗口训练参数
TRAINING_WINDOW_SEC = 1800  # 30分钟
PREDICTION_WINDOW_SEC = 10   # 10秒
TRADED_TIME_SEC = 600        # 预测窗口
```

## 核心功能说明

### 订单簿重构

- **输入**: 逐笔委托数据CSV（TimeStamp, Price, QuantityDifference, BidOrAsk等）
- **输出**: 订单簿快照CSV（Bid, Bid_Quantity, Ask, Ask_Quantity）
- **算法**: 事件驱动订单簿维护，按时间戳采样快照

### 特征工程

**涨跌幅特征（30维）**:
- 30个时间窗口：360秒到1230秒（间隔30秒）
- 公式：`(当前价 - 窗口前价) / 窗口前价 * 100`

**深度加权特征（34维）**:
- 17组权重配置 × 2种计算方式（除法比 + 差分比）
- W_AB = Weight_Ask / Weight_Bid
- W_A_B = (Weight_Ask - Weight_Bid) / (Weight_Ask + Weight_Bid)

**交易标签**:
- Label=1: 当前买一价在未来10秒内能击穿卖一价（存在套利机会）
- Label=0: 不存在套利机会

### 模型训练

- **滚动窗口**: 训练窗口1800秒，预测窗口10秒
- **模型池**: RandomForest, ExtraTrees, AdaBoost, GradientBoosting, SVC
- **超参数优化**: GridSearchCV 5折交叉验证
- **模型选择**: 每个窗口选择CV得分最高的模型

## 开发规范

### 代码风格

- 遵循PEP 8规范
- 使用类型注解
- 函数必须有docstring
- 关键逻辑添加中文注释

### 注释模板

```python
def function_name(
    param1: int,
    param2: str
) -> tuple[int, str]:
    """
    函数功能简述
    
    功能:
        详细功能描述
        
    参数:
        param1: 参数1说明
        param2: 参数2说明
        
    返回:
        tuple: 返回值说明
        
    示例:
        >>> result = function_name(1, 'test')
    """
    # 关键逻辑的中文注释
    pass
```

### 进度条使用

```python
from tqdm import tqdm

for item in tqdm(items, desc='处理进度', unit='个'):
    # 处理逻辑
    pass
```

## 已完成功能

- ✅ 项目目录结构
- ✅ requirements.txt
- ✅ config.py（全局配置）
- ✅ data_transformation/utils.py（工具函数）
- ✅ data_transformation/order_book_transformer.py（订单簿重构）
- ✅ data_transformation/train_test_builder.py（特征工程）
- ✅ README.md（本文档）

## 待实现功能

- ⏳ feature_selection/feature_analyzer.py
- ⏳ feature_selection/feature_extractor.py
- ⏳ model_selection/rolling_trainer.py
- ⏳ model_selection/model_config.py
- ⏳ model_selection/backtest.py
- ⏳ main_pipeline.py（端到端流程）

## 对比原始代码

| 特性 | 原始代码 | 转译后代码 |
|------|----------|-----------|
| Python版本 | 2.7 | 3.10+ |
| 代码形式 | Jupyter Notebook | Python模块 |
| 类型注解 | ❌ | ✅ |
| 函数注释 | 部分 | 完整 |
| 中文注释 | 少量 | 关键逻辑全覆盖 |
| 进度可视化 | ❌ | ✅ tqdm |
| 结果保存 | 部分 | 全部持久化 |
| 日志系统 | print | logging |
| 配置管理 | 硬编码 | config.py |

## 注意事项

1. **数据路径**: 需要根据实际情况调整数据文件路径
2. **内存占用**: 处理大文件时注意内存使用
3. **计算时间**: 特征工程和模型训练可能耗时较长
4. **Python版本**: 需要Python 3.10或更高版本

## 许可证

本项目基于原始项目进行转译，保留原作者版权。

## 联系方式

如有问题，请通过项目Issues反馈。
