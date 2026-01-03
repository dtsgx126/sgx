# Origin Code 代码转译与注释设计文档

## 1. 项目背景

### 1.1 项目概述
本项目基于新加坡交易所(SGX)的逐笔订单簿数据，使用机器学习方法捕捉高频限价订单簿动态并生成交易信号。原始代码位于`origin_code`目录，包含四个Jupyter Notebook文件，涵盖数据转换、特征选择和模型选择全流程。

### 1.2 任务目标
对`origin_code`文件夹内的代码进行以下改造：

| 改造项 | 具体要求 |
|--------|---------|
| 语法升级 | 转换为Python 3.10+最新语法 |
| 库版本更新 | 使用最新稳定版本的类库(pandas 2.x, scikit-learn 1.4+, numpy 1.26+) |
| 代码注释 | 每个函数添加功能注释，关键计算逻辑添加中文注释 |
| 结果保存 | 保存中间结果(训练指标、模型文件、特征矩阵等) |
| 进度可视化 | 添加进度条(使用tqdm库)展示处理进度 |
| 命名保持 | 保持原有函数命名和业务逻辑不变 |

### 1.3 项目结构
原始代码结构如下：

```
origin_code/
├── Data_Transformation/
│   ├── order book data/
│   │   ├── Data_Transformation_Code.ipynb  # 订单簿重构
│   │   └── order_book_3_2014_1_2.csv
│   ├── Train_Test_Builder/
│   │   └── Train_Test_Builder.ipynb        # 训练测试集构建
│   └── Data_Problem.txt                     # 数据问题记录
├── Feature_Selection/
│   └── Train_Test_Data_Builder_Feature_Rise_Extractor.ipynb  # 特征分析
├── Model_Selection/
│   └── Model_Selection.ipynb               # 模型选择与训练
└── README.md
```

## 2. 原始代码分析

### 2.1 Data_Transformation_Code.ipynb

#### 功能描述
将逐笔委托数据重构为订单簿快照序列。

#### 核心函数

| 函数名 | 功能 | 关键参数 |
|-------|------|---------|
| `order_book_tranform` | 主流程：订单簿重构 | year, month, day, path, best_price_number, series |
| `read_file` | 读取逐笔数据CSV | year, month, day, path, series |
| `insert` | 在订单簿中插入订单 | order_book_data, data_to_insert, ob_position |
| `draw_out` | 从订单簿中移除订单 | order_book_data, ob_position |
| `order_book_to_csv` | 输出当前订单簿快照到CSV | order_book_bid, order_book_ask, data, i |
| `first_order_create` | 建立初始委托簿 | index_, data |

#### 语法问题
- Python 2风格的`print`语句需转为函数
- 使用`map(float, ...)`需转为列表推导或`apply`
- `pd.DataFrame.sort`已废弃，需改为`sort_values`
- CSV写入使用`'wb'`模式（Python 2），需改为`'w'`

### 2.2 Train_Test_Builder.ipynb

#### 功能描述
从订单簿快照构建特征矩阵和标签。

#### 核心函数

| 函数名 | 功能 | 关键参数 |
|-------|------|---------|
| `order_book` | 读取并解析订单簿快照CSV | month, day |
| `time_transform` | 时间戳转换为相对秒数 | timestamp_time |
| `weight_pecentage` | 计算深度加权特征 | w1, w2, w3, ask_quantity, bid_quantity |
| `rise_ask` | 计算价格涨跌幅 | Ask1, timestamp_time_second, before_time |
| `traded_label_one_second` | 生成交易标签 | time1, time2, ..., W_AB, W_A_B |
| `Feature_DataFrame_UP` | 构建上午时段特征DataFrame | traded_time, time_second_basic, ..., W_A_B_235 |
| `Feature_DataFrame_DOWN` | 构建下午时段特征DataFrame | 同上 |

#### 语法问题
- `map(float, ...)`需更新
- 多个嵌套的`rise_ratio_ask`变量命名重复（1-30个窗口）
- `global index`使用不规范
- 字符串拼接方式需优化

### 2.3 Train_Test_Data_Builder_Feature_Rise_Extractor.ipynb

#### 功能描述
特征可视化与分析工具。

#### 核心函数

| 函数名 | 功能 |
|-------|------|
| `order_book` | 同Train_Test_Builder |
| `time_transform` | 时间戳转换 |
| `traded_label_micsecond` | 微秒级标签生成 |
| `rise_ask` | 涨跌幅计算 |
| `weight_pecentage` | 深度加权 |

#### 特点
主要用于可视化，包含大量matplotlib绘图代码。

### 2.4 Model_Selection.ipynb

#### 功能描述
滚动窗口训练和模型选择框架。

#### 核心组件

| 组件 | 功能 |
|------|------|
| `Model_Selection`类 | 封装滚动窗口训练逻辑 |
| `read_csv` | 读取特征CSV文件 |
| `Grid_fit` | GridSearchCV交叉验证 |
| `model_fit` | 模型训练与测试 |
| `pipline` | 滚动窗口主循环 |
| `score_summary` | 生成性能摘要 |

#### 模型池
- RandomForestClassifier
- ExtraTreesClassifier
- AdaBoostClassifier
- GradientBoostingClassifier
- SVC

#### 语法问题
- `sklearn.grid_search`已废弃，需改为`sklearn.model_selection`
- 部分字符串拼接使用`+`，建议f-string

## 3. 转译策略

### 3.1 Python 3.10+语法更新

| 原语法 | 新语法 | 示例 |
|--------|--------|------|
| `print '...'` | `print('...')` | `print(f'timestamp = {timestamp}')` |
| `map(float, list)` | `[float(x) for x in list]` 或 `.astype(float)` | `bid_price_1 = df['Bid'][1::4].astype(float)` |
| `df.sort(['Price'])` | `df.sort_values(by=['Price'])` | `order_book_bid.sort_values('Price', ascending=False)` |
| `'%s' % var` | `f'{var}'` | `f'Day = {day+1}'` |
| CSV模式`'wb'` | CSV模式`'w'` | `open('file.csv', 'w', newline='')` |

### 3.2 类库版本更新

#### 推荐版本
- Python: 3.10+
- pandas: 2.2.0+
- numpy: 1.26.0+
- scikit-learn: 1.4.0+
- matplotlib: 3.8.0+
- tqdm: 4.66.0+

#### 迁移要点

| 库 | 变更 | 对策 |
|----|------|------|
| pandas | `DataFrame.append`废弃 | 使用`pd.concat` |
| pandas | `DataFrame.sort`废弃 | 使用`sort_values` |
| pandas | `inplace`参数将废弃 | 采用链式赋值 |
| scikit-learn | `grid_search`模块废弃 | 从`model_selection`导入 |
| scikit-learn | `GridSearchCV`参数名变化 | 检查`n_jobs`, `verbose`等 |
| numpy | `np.NaN`访问方式 | 使用`np.nan` |

### 3.3 文件转换方案

采用**模块化Python脚本**替代Jupyter Notebook，便于版本控制和自动化执行。

#### 输出结构
```
origin_code_refactored/
├── data_transformation/
│   ├── order_book_transformer.py      # 订单簿重构模块
│   ├── train_test_builder.py          # 训练测试集构建
│   └── utils.py                        # 公共工具函数
├── feature_selection/
│   ├── feature_analyzer.py             # 特征分析与可视化
│   └── feature_extractor.py            # 特征提取器
├── model_selection/
│   ├── rolling_trainer.py              # 滚动窗口训练器
│   ├── model_config.py                 # 模型配置
│   └── backtest.py                     # 回测模块
├── outputs/                            # 输出目录
│   ├── order_books/                    # 订单簿快照
│   ├── features/                       # 特征矩阵
│   ├── models/                         # 训练好的模型
│   └── reports/                        # 训练报告
├── config.py                           # 全局配置
├── main_pipeline.py                    # 主流程脚本
└── requirements.txt                    # 依赖清单
```

## 4. 详细转译规范

### 4.1 通用规范

#### 文件头注释模板
```python
"""
模块名: order_book_transformer.py
功能描述: 
    将逐笔委托数据重构为订单簿快照序列
    支持动态N档深度配置
    
主要功能:
    1. 读取逐笔委托数据
    2. 事件驱动订单簿重构
    3. 按固定间隔采样快照
    4. 输出CSV格式订单簿序列
    
作者: [原作者信息]
修订: [当前日期] - Python 3.10+语法转译与注释
依赖: pandas>=2.2.0, numpy>=1.26.0, tqdm>=4.66.0
"""
```

#### 函数注释模板
```python
def order_book_transform(
    year: int,
    month: int,
    day: int,
    path: str,
    best_price_number: int,
    series: str
) -> tuple:
    """
    订单簿重构主函数
    
    功能:
        从逐笔委托数据重构订单簿快照序列，输出指定深度的买卖盘价格和数量
        
    参数:
        year (int): 年份，如2014
        month (int): 月份，1-12
        day (int): 日期，1-31
        path (str): 数据文件路径前缀
        best_price_number (int): 订单簿深度档数，如3档
        series (str): 合约代码，如'CNF14'
        
    返回:
        tuple: (data, order_book_bid, order_book_ask)
            - data: 原始逐笔数据DataFrame
            - order_book_bid: 最终买盘订单簿DataFrame
            - order_book_ask: 最终卖盘订单簿DataFrame
            
    异常:
        FileNotFoundError: 数据文件不存在
        ValueError: 参数格式错误
        
    示例:
        >>> data, bid, ask = order_book_transform(
        ...     year=2014,
        ...     month=1,
        ...     day=2,
        ...     path='/data/CN_Futures_',
        ...     best_price_number=3,
        ...     series='CNF14'
        ... )
    """
    # 函数实现...
```

#### 关键逻辑注释示例
```python
# 关键计算逻辑：根据委托数量差异更新订单簿
if int(data['QuantityDifference'][i:i+1].values) > 0:
    # 正数表示新增委托或增加数量
    if order_book_bid.Price[0] >= data[i:i+1].Price.iloc[0] and time_second < 32400:
        # 检查是否存在交叉盘口（买价>=卖价），需要进行撮合
        for k in range(len(order_book_bid)):
            # 计算撮合后剩余数量
            diff = order_book_bid.QuantityDifference_[k] - data[i:i+1].QuantityDifference_.iloc[0]
            
            if order_book_bid.Price[k] >= data[i:i+1].Price.iloc[0] and diff >= 0:
                # 买单足以消化卖单，更新买单剩余量
                order_book_bid.QuantityDifference_[k] = diff
                data[i:i+1].QuantityDifference_.iloc[0] = 0
                break
```

### 4.2 进度条集成

#### tqdm使用规范
```python
from tqdm import tqdm

# 单层循环
for i in tqdm(range(index_find + 1, len(data)), desc='处理订单事件', unit='条'):
    # 处理逻辑...
    pass

# 嵌套循环
for day in tqdm(day_list, desc='处理日期', unit='天'):
    for hour in tqdm(range(24), desc=f'日期{day}小时进度', leave=False, unit='小时'):
        # 处理逻辑...
        pass

# 自定义进度条信息
pbar = tqdm(total=len(data), desc='订单簿重构')
for i in range(len(data)):
    # 处理逻辑...
    pbar.set_postfix({'当前时间': data.TimeStamp[i], '已处理': i})
    pbar.update(1)
pbar.close()
```

#### 进度条集成位置

| 模块 | 函数 | 进度条描述 |
|------|------|-----------|
| order_book_transformer | `order_book_transform` | "处理订单事件" |
| train_test_builder | `data` | "计算涨跌幅特征" |
| train_test_builder | `traded_label_one_second` | "生成交易标签" |
| rolling_trainer | `pipline` | "滚动窗口训练" |
| rolling_trainer | `Grid_fit` | "网格搜索超参数" |

### 4.3 结果保存规范

#### 中间结果保存策略

| 阶段 | 保存内容 | 文件格式 | 命名规则 |
|------|---------|---------|---------|
| 订单簿重构 | 快照序列 | CSV | `order_book_{depth}_{year}_{month}_{day}.csv` |
| 特征工程 | 特征矩阵 | CSV/Parquet | `features_{depth}_{year}_{month}_{day}_{period}.csv` |
| 模型训练 | 训练好的模型 | Pickle | `model_{window_idx}_{model_name}.pkl` |
| 模型训练 | 训练指标 | CSV | `training_summary_{depth}depth.csv` |
| 回测 | P&L报告 | CSV | `pnl_report_{depth}depth.csv` |

#### 保存实现示例
```python
import os
import pickle
from pathlib import Path

# 创建输出目录
output_dir = Path('outputs')
output_dir.mkdir(parents=True, exist_ok=True)

# 保存订单簿快照
snapshot_path = output_dir / 'order_books' / f'order_book_3_2014_1_2.csv'
snapshot_path.parent.mkdir(parents=True, exist_ok=True)
order_book_df.to_csv(snapshot_path, index=False)
print(f'订单簿快照已保存至: {snapshot_path}')

# 保存特征矩阵（大文件推荐Parquet格式）
feature_path = output_dir / 'features' / f'features_3_2014_1_2_UP.parquet'
feature_path.parent.mkdir(parents=True, exist_ok=True)
features_df.to_parquet(feature_path, compression='snappy', index=False)

# 保存训练好的模型
model_path = output_dir / 'models' / f'model_0_RandomForest.pkl'
model_path.parent.mkdir(parents=True, exist_ok=True)
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)
print(f'模型已保存至: {model_path}')

# 保存训练摘要
summary_df = pd.DataFrame({
    'window_idx': window_indices,
    'best_model': best_models,
    'cv_score': cv_scores,
    'test_accuracy': test_accuracies
})
summary_path = output_dir / 'reports' / 'training_summary_3depth.csv'
summary_df.to_csv(summary_path, index=False)
print(f'训练摘要已保存至: {summary_path}')
```

#### 日志记录
```python
import logging
from datetime import datetime

# 配置日志
log_dir = Path('logs')
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_dir / f'pipeline_{datetime.now():%Y%m%d_%H%M%S}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 使用日志
logger.info('开始订单簿重构...')
logger.warning(f'检测到异常数据: index={i}, price={price}')
logger.error('文件读取失败', exc_info=True)
```

## 5. 各模块详细转译方案

### 5.1 Data_Transformation_Code.ipynb → order_book_transformer.py

#### 关键转换点

**1. 主函数签名更新**
```python
# 原代码
def order_book_tranform(year,month,day,path,best_price_number,series):
    
# 转译后
def order_book_transform(
    year: int,
    month: int,
    day: int,
    path: str,
    best_price_number: int,
    series: str,
    output_dir: str = 'outputs/order_books'
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
```

**2. CSV写入模式修正**
```python
# 原代码 (Python 2)
with open('order_book_' + str(best_price_number) + '_' + str(year) + '_' + str(month) + '_' + str(day) + '.csv', 'wb') as csvfile:

# 转译后 (Python 3)
output_path = Path(output_dir) / f'order_book_{best_price_number}_{year}_{month}_{day}.csv'
output_path.parent.mkdir(parents=True, exist_ok=True)
with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
```

**3. print语句转函数**
```python
# 原代码
print 'timestamp = %s'%(timestamp)
print 'Some error1(Ask & Q>0 & timestamp not change & 1),position = %d,index = %d'%(position_,i)

# 转译后
print(f'timestamp = {timestamp}')
logger.warning(
    f'Some error1(Ask & Q>0 & timestamp not change & 1): '
    f'position={position_}, index={i}, price={data["Price"][i]}, '
    f'OrderNumber={data["OrderNumber"][i]}'
)
```

**4. DataFrame.sort废弃**
```python
# 原代码
a = bid[0].sort(['Price'], ascending=[False])

# 转译后
a = bid[0].sort_values(by='Price', ascending=False)
```

**5. 添加进度条**
```python
# 原代码
for i in range(index_find + 1, len(data), 1):

# 转译后
for i in tqdm(
    range(index_find + 1, len(data)),
    desc=f'重构订单簿 {year}-{month:02d}-{day:02d}',
    unit='条'
):
```

#### 完整函数转译示例
```python
def read_file(
    year: int,
    month: int,
    day: int,
    path: str,
    series: str
) -> pd.DataFrame:
    """
    读取逐笔委托数据CSV文件
    
    功能:
        根据日期和合约代码读取SGX逐笔数据，并过滤指定合约
        
    参数:
        year: 年份
        month: 月份
        day: 日期
        path: 数据路径前缀
        series: 合约代码（如'CNF14'表示2014年1月交割）
        
    返回:
        DataFrame: 包含该合约所有逐笔委托记录
        
    数据列说明:
        - Series: 合约代码
        - TimeStamp: 时间戳
        - OrderNumber: 订单编号
        - OrderBookPosition: 订单簿位置
        - Price: 价格
        - QuantityDifference: 数量变化（正数为新增/增加，负数为撤单/减少）
        - BidOrAsk: 买卖方向（'B'买/'A'卖）
        - BestPrice: 当前最优价格
        - BestQuantity: 最优价格对应数量
    """
    # 格式化月份和日期为两位数字符串
    month_str = f'{month:02d}'
    day_str = f'{day:02d}'
    
    # 构建文件路径
    datapath = f'{path}{year}.{month_str}.{day_str}.csv'
    
    # 读取CSV文件
    try:
        data = pd.read_csv(datapath)
    except FileNotFoundError:
        raise FileNotFoundError(f'数据文件不存在: {datapath}')
    
    # 过滤指定合约
    data = data[data['Series'] == series].reset_index(drop=True)
    
    if len(data) == 0:
        logger.warning(f'合约 {series} 在 {year}-{month_str}-{day_str} 无数据')
    
    return data
```

### 5.2 Train_Test_Builder.ipynb → train_test_builder.py

#### 关键转换点

**1. map函数更新**
```python
# 原代码
bid_price_1 = np.array(map(float, order_book['Bid'][1::4])) / 100.0

# 转译后
bid_price_1 = order_book['Bid'][1::4].astype(float).values / 100.0
```

**2. isnan函数调用**
```python
# 原代码
bid_quantity_1[isnan(bid_quantity_1)] = 0

# 转译后
bid_quantity_1[np.isnan(bid_quantity_1)] = 0
```

**3. 多窗口涨跌幅计算优化**
```python
# 原代码：硬编码30次调用
before_time = 60.0 * 6
rise_ratio_ask_1 = rise_ask(Ask1, time_second_basic, before_time)
before_time = 60.0 * 6 + 30
rise_ratio_ask_2 = rise_ask(Ask1, time_second_basic, before_time)
# ... 重复28次

# 转译后：使用循环
rise_ratio_features = {}
windows = [360 + i * 30 for i in range(30)]  # [360, 390, ..., 1230]秒

for idx, window in enumerate(tqdm(windows, desc='计算涨跌幅特征', unit='窗口'), start=1):
    rise_ratio_features[f'rise_ratio_{idx}'] = rise_ask(
        Ask1, time_second_basic, window
    )
```

**4. 深度权重配置优化**
```python
# 原代码：硬编码17组配置
w1, w2, w3 = [100.0, 0.0, 0.0]
W_AB_100, W_A_B_100 = weight_pecentage(w1, w2, w3, ...)
# ... 重复16次

# 转译后：使用配置字典
WEIGHT_CONFIGS = {
    '100': [100.0, 0.0, 0.0],
    '010': [0.0, 100.0, 0.0],
    '001': [0.0, 0.0, 100.0],
    '910': [90.0, 10.0, 0.0],
    # ... 其余配置
}

depth_features = {}
for config_name, weights in tqdm(WEIGHT_CONFIGS.items(), desc='计算深度特征', unit='配置'):
    W_AB, W_A_B = weight_percentage(
        weights[0], weights[1], weights[2],
        ask_quantity_1, ask_quantity_2, ask_quantity_3,
        bid_quantity_1, bid_quantity_2, bid_quantity_3
    )
    depth_features[f'W_AB_{config_name}'] = W_AB
    depth_features[f'W_A_B_{config_name}'] = W_A_B
```

**5. 标签生成函数简化**
```python
def generate_trading_labels(
    time_second_basic: np.ndarray,
    bid_price_1: np.ndarray,
    ask_price_1: np.ndarray,
    traded_time: int,
    time_start: int,
    time_end: int
) -> tuple[np.ndarray, list]:
    """
    生成交易标签
    
    功能:
        基于未来价格走势判断是否存在套利机会
        标签逻辑：如果当前买一价在未来traded_time秒内能被卖一价击穿，则label=1
        
    参数:
        time_second_basic: 相对时间基准数组（秒）
        bid_price_1: 买一价数组
        ask_price_1: 卖一价数组
        traded_time: 预测窗口（秒），默认600秒
        time_start: 起始时间（秒）
        time_end: 结束时间（秒）
        
    返回:
        tuple: (labels, index_range)
            - labels: 标签数组，0表示无套利机会，1表示存在套利机会
            - index_range: [起始索引, 结束索引]
    """
    labels = []
    index_range = []
    
    # 找到起始时间对应的索引
    if time_start == 0:
        index_start = np.where(time_second_basic <= 0)[0][-1]
    else:
        index_start = np.where(time_second_basic <= time_start)[0][-1]
    
    # 遍历时间范围内的每一秒
    for t in tqdm(
        range(time_start, time_end),
        desc=f'生成标签 {time_start//60}min-{time_end//60}min',
        unit='秒',
        leave=False
    ):
        # 查找当前秒对应的数据索引
        idx_array = np.where(
            (time_second_basic < t + 1) & (time_second_basic >= t)
        )[0]
        
        if len(idx_array) == 0:
            # 当前秒无数据，使用前向填充
            if len(labels) > 0:
                labels.append(labels[-1])
            continue
        
        idx = idx_array[-1]  # 取最后一个索引
        
        # 记录起止索引
        if t == time_start:
            index_range.append(idx)
        if t == time_end - 1:
            index_range.append(idx)
        
        # 计算标签
        if t < 25200 - traded_time:  # 不在最后traded_time秒内
            # 找到未来traded_time秒内的最低卖一价
            idx_future = np.where(time_second_basic <= t + traded_time)[0][-1]
            min_ask_future = np.min(ask_price_1[idx:idx_future])
            
            # 判断是否存在套利机会：当前买一价 > 未来最低卖一价
            if bid_price_1[idx] > min_ask_future:
                labels.append(1)
            else:
                labels.append(0)
        else:
            # 最后traded_time秒，与终盘价格比较
            if bid_price_1[idx] > ask_price_1[-1]:
                labels.append(1)
            else:
                labels.append(0)
    
    return np.array(labels), index_range
```

### 5.3 Model_Selection.ipynb → rolling_trainer.py

#### 关键转换点

**1. sklearn模块导入更新**
```python
# 原代码
from sklearn.grid_search import GridSearchCV

# 转译后
from sklearn.model_selection import GridSearchCV, StratifiedKFold
```

**2. Model_Selection类重构**
```python
class RollingWindowTrainer:
    """
    滚动窗口训练器
    
    功能:
        实现滚动窗口训练框架，对每个时间窗口：
        1. 使用GridSearchCV进行5折交叉验证
        2. 并行训练5个模型（RandomForest, ExtraTrees, AdaBoost, GradientBoosting, SVC）
        3. 选择CV得分最高的模型作为该窗口的最优模型
        4. 在测试集上评估性能
        
    属性:
        models: 模型配置字典
        model_grid_params: 超参数网格字典
        latest_sec: 训练窗口长度（秒）
        pred_sec: 预测窗口长度（秒）
        cv_folds: 交叉验证折数
    """
    
    def __init__(
        self,
        models: dict,
        model_grid_params: dict,
        latest_sec: int = 1800,
        pred_sec: int = 10,
        cv_folds: int = 5,
        n_jobs: int = -1
    ):
        """
        初始化滚动窗口训练器
        
        参数:
            models: 模型实例字典，格式 {'模型名': 模型对象}
            model_grid_params: 超参数网格字典，格式 {'模型名': 参数网格}
            latest_sec: 训练窗口长度（秒），默认1800秒（30分钟）
            pred_sec: 预测窗口长度（秒），默认10秒
            cv_folds: 交叉验证折数，默认5折
            n_jobs: 并行任务数，-1表示使用所有CPU核心
        """
        self.models = models
        self.model_grid_params = model_grid_params
        self.latest_sec = latest_sec
        self.pred_sec = pred_sec
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs
        
        # 初始化结果存储
        self.window_results = []  # 每个窗口的完整结果
        self.best_models = []  # 每个窗口的最优模型
        
        logger.info(f'滚动窗口训练器初始化完成:')
        logger.info(f'  训练窗口: {latest_sec}秒')
        logger.info(f'  预测窗口: {pred_sec}秒')
        logger.info(f'  交叉验证折数: {cv_folds}')
        logger.info(f'  模型数量: {len(models)}')
```

**3. 添加进度条到训练循环**
```python
def rolling_window_train(
    self,
    features_df: pd.DataFrame,
    label_col: str = 'label'
) -> pd.DataFrame:
    """
    执行滚动窗口训练
    
    参数:
        features_df: 特征DataFrame，包含标签列
        label_col: 标签列名
        
    返回:
        summary_df: 训练摘要DataFrame
    """
    # 提取特征和标签
    X = features_df.drop([label_col, 'bid_price_1', 'ask_price_1'], axis=1).values
    y = features_df[label_col].values
    
    total_samples = len(y)
    max_start_idx = total_samples - self.latest_sec - self.pred_sec
    
    # 计算窗口数量
    n_windows = (max_start_idx // self.pred_sec) + 1
    logger.info(f'开始滚动窗口训练，共 {n_windows} 个窗口')
    
    # 外层进度条：窗口级别
    with tqdm(total=n_windows, desc='滚动窗口进度', unit='窗口') as pbar_window:
        for window_idx, start_idx in enumerate(range(0, max_start_idx, self.pred_sec)):
            # 划分训练集和测试集
            train_start = start_idx
            train_end = start_idx + self.latest_sec
            test_start = train_end
            test_end = min(test_start + self.pred_sec, total_samples)
            
            X_train = X[train_start:train_end]
            y_train = y[train_start:train_end]
            X_test = X[test_start:test_end]
            y_test = y[test_start:test_end]
            
            # 训练该窗口
            window_result = self._train_single_window(
                X_train, y_train, X_test, y_test, window_idx
            )
            self.window_results.append(window_result)
            
            # 更新外层进度条
            pbar_window.set_postfix({
                '最优模型': window_result['best_model_name'],
                'CV分数': f"{window_result['best_cv_score']:.4f}",
                '测试准确率': f"{window_result['test_accuracy']:.4f}"
            })
            pbar_window.update(1)
    
    # 生成摘要报告
    summary_df = self.generate_summary()
    return summary_df
    
def _train_single_window(
    self,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    window_idx: int
) -> dict:
    """
    训练单个时间窗口
    
    参数:
        X_train: 训练特征矩阵
        y_train: 训练标签
        X_test: 测试特征矩阵
        y_test: 测试标签
        window_idx: 窗口索引
        
    返回:
        dict: 该窗口的训练结果
    """
    window_result = {
        'window_idx': window_idx,
        'models': {},
        'best_model_name': None,
        'best_cv_score': -np.inf,
        'test_accuracy': 0.0
    }
    
    # 内层进度条：模型级别
    model_names = list(self.models.keys())
    for model_name in tqdm(
        model_names,
        desc=f'窗口#{window_idx}训练模型',
        leave=False,
        unit='模型'
    ):
        model = self.models[model_name]
        param_grid = self.model_grid_params[model_name]
        
        # GridSearchCV交叉验证
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=self.n_jobs,
            verbose=0
        )
        
        # 训练
        grid_search.fit(X_train, y_train)
        
        # 测试
        y_pred = grid_search.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        
        # 记录结果
        window_result['models'][model_name] = {
            'cv_score': grid_search.best_score_,
            'best_params': grid_search.best_params_,
            'test_accuracy': test_acc,
            'predictions': y_pred
        }
        
        # 更新最优模型
        if grid_search.best_score_ > window_result['best_cv_score']:
            window_result['best_cv_score'] = grid_search.best_score_
            window_result['best_model_name'] = model_name
            window_result['test_accuracy'] = test_acc
            window_result['best_model'] = grid_search.best_estimator_
    
    return window_result
```

**4. 模型保存**
```python
def save_models(self, output_dir: str = 'outputs/models'):
    """
    保存训练好的所有最优模型
    
    参数:
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for result in tqdm(self.window_results, desc='保存模型', unit='窗口'):
        window_idx = result['window_idx']
        model_name = result['best_model_name']
        model = result['best_model']
        
        # 保存模型文件
        model_file = output_path / f'model_window{window_idx}_{model_name}.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f'窗口#{window_idx}最优模型已保存: {model_file}')
```

## 6. 配置文件设计

### 6.1 config.py
```python
"""
全局配置文件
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
```

### 6.2 requirements.txt
```txt
# Python >=3.10
pandas>=2.2.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
tqdm>=4.66.0
pyarrow>=14.0.0  # for Parquet format
joblib>=1.3.0
```

## 7. 主流程脚本设计

### 7.1 main_pipeline.py
```python
"""
主流程脚本
"""
import argparse
import logging
from pathlib import Path
from datetime import datetime

# 导入各模块
from data_transformation.order_book_transformer import OrderBookTransformer
from data_transformation.train_test_builder import TrainTestBuilder
from model_selection.rolling_trainer import RollingWindowTrainer
from model_selection.backtest import PnLBacktester
import config

# 配置日志
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(
            config.LOG_DIR / f'pipeline_{datetime.now():%Y%m%d_%H%M%S}.log'
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_order_book_reconstruction(
    year: int,
    month: int,
    day: int,
    series: str,
    data_path: str
):
    """
    步骤1: 订单簿重构
    """
    logger.info('=' * 80)
    logger.info('步骤1: 订单簿重构')
    logger.info('=' * 80)
    
    transformer = OrderBookTransformer(
        best_price_number=config.ORDERBOOK_DEPTH,
        output_dir=config.ORDER_BOOK_DIR
    )
    
    order_book_path = transformer.transform(
        year=year,
        month=month,
        day=day,
        path=data_path,
        series=series
    )
    
    logger.info(f'订单簿快照已保存至: {order_book_path}')
    return order_book_path


def run_feature_engineering(order_book_path: Path):
    """
    步骤2: 特征工程
    """
    logger.info('=' * 80)
    logger.info('步骤2: 特征工程')
    logger.info('=' * 80)
    
    builder = TrainTestBuilder(
        orderbook_depth=config.ORDERBOOK_DEPTH,
        traded_time=config.TRADED_TIME_SEC,
        output_dir=config.FEATURE_DIR
    )
    
    feature_paths = builder.build_features(order_book_path)
    
    logger.info(f'特征矩阵已保存:')
    for period, path in feature_paths.items():
        logger.info(f'  {period}: {path}')
    
    return feature_paths


def run_model_training(feature_paths: dict):
    """
    步骤3: 滚动窗口训练
    """
    logger.info('=' * 80)
    logger.info('步骤3: 滚动窗口训练')
    logger.info('=' * 80)
    
    trainer = RollingWindowTrainer(
        latest_sec=config.TRAINING_WINDOW_SEC,
        pred_sec=config.PREDICTION_WINDOW_SEC,
        cv_folds=config.CV_FOLDS,
        output_dir=config.MODEL_DIR
    )
    
    # 训练上午和下午时段
    results = {}
    for period, feature_path in feature_paths.items():
        logger.info(f'\n训练 {period} 时段...')
        summary_df = trainer.train(feature_path)
        results[period] = summary_df
        
        # 保存训练摘要
        summary_path = config.REPORT_DIR / f'training_summary_{period}.csv'
        summary_df.to_csv(summary_path, index=False)
        logger.info(f'训练摘要已保存: {summary_path}')
    
    return results


def run_backtest(training_results: dict, feature_paths: dict):
    """
    步骤4: P&L回测
    """
    logger.info('=' * 80)
    logger.info('步骤4: P&L回测')
    logger.info('=' * 80)
    
    backtester = PnLBacktester(
        traded_time=config.TRADED_TIME_SEC,
        output_dir=config.REPORT_DIR
    )
    
    # 回测各时段
    pnl_results = {}
    for period in training_results.keys():
        logger.info(f'\n回测 {period} 时段...')
        pnl_df = backtester.backtest(
            training_result=training_results[period],
            feature_path=feature_paths[period]
        )
        pnl_results[period] = pnl_df
        
        # 保存P&L报告
        pnl_path = config.REPORT_DIR / f'pnl_report_{period}.csv'
        pnl_df.to_csv(pnl_path, index=False)
        logger.info(f'P&L报告已保存: {pnl_path}')
    
    return pnl_results


def main():
    parser = argparse.ArgumentParser(description='订单簿数据处理与机器学习交易策略')
    parser.add_argument('--year', type=int, required=True, help='年份（如2014）')
    parser.add_argument('--month', type=int, required=True, help='月份（1-12）')
    parser.add_argument('--day', type=int, required=True, help='日期（1-31）')
    parser.add_argument('--series', type=str, required=True, help='合约代码（如CNF14）')
    parser.add_argument('--data_path', type=str, required=True, help='原始数据路径前缀')
    parser.add_argument('--skip_reconstruction', action='store_true', help='跳过订单簿重构')
    parser.add_argument('--skip_training', action='store_true', help='跳过模型训练')
    parser.add_argument('--skip_backtest', action='store_true', help='跳过回测')
    
    args = parser.parse_args()
    
    logger.info('\n' + '=' * 80)
    logger.info('订单簿数据处理与机器学习交易策略流程启动')
    logger.info('=' * 80)
    logger.info(f'日期: {args.year}-{args.month:02d}-{args.day:02d}')
    logger.info(f'合约: {args.series}')
    logger.info('=' * 80 + '\n')
    
    # 执行流程
    try:
        # 步骤1
        if not args.skip_reconstruction:
            order_book_path = run_order_book_reconstruction(
                args.year, args.month, args.day, args.series, args.data_path
            )
        else:
            order_book_path = config.ORDER_BOOK_DIR / f'order_book_{config.ORDERBOOK_DEPTH}_{args.year}_{args.month}_{args.day}.csv'
        
        # 步骤2
        feature_paths = run_feature_engineering(order_book_path)
        
        # 步骤3
        if not args.skip_training:
            training_results = run_model_training(feature_paths)
        else:
            training_results = None
        
        # 步骤4
        if not args.skip_backtest and training_results:
            pnl_results = run_backtest(training_results, feature_paths)
        
        logger.info('\n' + '=' * 80)
        logger.info('流程执行完成！')
        logger.info('=' * 80)
        
    except Exception as e:
        logger.error(f'流程执行失败: {str(e)}', exc_info=True)
        raise


if __name__ == '__main__':
    main()
```

### 7.2 使用示例
```bash
# 完整流程
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_

# 跳过订单簿重构（使用已有快照）
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction

# 仅特征工程和训练
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction \
    --skip_backtest
```

## 8. 质量保证与测试

### 8.1 单元测试设计

#### 测试覆盖范围

| 模块 | 测试类 | 关键测试用例 |
|------|--------|-------------|
| order_book_transformer | `TestOrderBookTransformer` | 测试read_file、insert、draw_out、订单簿一致性 |
| train_test_builder | `TestFeatureEngineering` | 测试rise_ask、weight_percentage、标签生成 |
| rolling_trainer | `TestRollingTrainer` | 测试单窗口训练、滚动窗口逻辑、摘要生成 |

#### 示例测试代码
```python
# tests/test_order_book_transformer.py
import unittest
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

class TestOrderBookTransformer(unittest.TestCase):
    
    def setUp(self):
        """初始化测试环境"""
        self.transformer = OrderBookTransformer(best_price_number=3)
    
    def test_read_file(self):
        """测试CSV读取功能"""
        # 创建测试数据
        test_data = pd.DataFrame({
            'Series': ['CNF14'] * 10,
            'Price': range(100, 110),
            'QuantityDifference': [10] * 10
        })
        test_path = 'test_data.csv'
        test_data.to_csv(test_path, index=False)
        
        # 测试读取
        result = self.transformer.read_file(2014, 1, 2, 'test_', 'CNF14')
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 10)
    
    def test_insert_order(self):
        """测试订单插入功能"""
        # 创建测试订单簿
        order_book = pd.DataFrame({
            'Price': [100.5, 100.0, 99.5],
            'Quantity': [10, 20, 30]
        })
        
        new_order = pd.DataFrame({
            'Price': [100.2],
            'Quantity': [15]
        })
        
        # 插入订单
        result = self.transformer.insert(order_book, new_order, 1)
        
        self.assertEqual(len(result), 4)
        self.assertEqual(result.iloc[1]['Price'], 100.2)
    
    def test_order_book_consistency(self):
        """测试订单簿一致性"""
        # 模拟订单流
        orders = [
            {'Price': 100.0, 'Quantity': 10, 'Side': 'B'},
            {'Price': 100.5, 'Quantity': 5, 'Side': 'A'},
            {'Price': 100.0, 'Quantity': -5, 'Side': 'B'}  # 撤单
        ]
        
        # 处理订单流
        bid_book, ask_book = self.transformer.process_order_stream(orders)
        
        # 验证买盘剩余数量
        self.assertEqual(bid_book[bid_book['Price'] == 100.0]['Quantity'].sum(), 5)


if __name__ == '__main__':
    unittest.main()
```

### 8.2 性能基准测试

#### 性能指标

| 模块 | 指标 | 目标 | 测量方法 |
|------|------|------|---------|
| order_book_transformer | 处理速度 | >1000条/秒 | 使用timeit计时 |
| feature_engineering | 特征计算时间 | <10秒/天 | 使用cProfile分析 |
| model_training | 单窗口训练时间 | <5分钟 | 记录每个窗口耗时 |

#### 性能测试脚本
```python
# tests/benchmark_performance.py
import time
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

def benchmark_order_book_transformation():
    """订单簿重构性能测试"""
    # 生成测试数据（模拟1天逐笔数据，约100万条）
    n_records = 1000000
    test_data = pd.DataFrame({
        'TimeStamp': pd.date_range('2014-01-02 09:00:00', periods=n_records, freq='1ms'),
        'Price': np.random.randint(1000, 1100, n_records),
        'QuantityDifference': np.random.choice([-10, -5, 5, 10], n_records),
        'BidOrAsk': np.random.choice(['B', 'A'], n_records)
    })
    
    transformer = OrderBookTransformer(best_price_number=3)
    
    # 计时
    start_time = time.time()
    _, _, _ = transformer.process_data(test_data)
    elapsed_time = time.time() - start_time
    
    # 计算速度
    speed = n_records / elapsed_time
    
    print(f'订单簿重构性能测试:')
    print(f'  记录数: {n_records:,}')
    print(f'  耗时: {elapsed_time:.2f}秒')
    print(f'  处理速度: {speed:.0f}条/秒')
    
    assert speed >= 1000, f'处理速度{speed:.0f}条/秒低于目标1000条/秒'


if __name__ == '__main__':
    benchmark_order_book_transformation()
```

## 9. 交付清单

### 9.1 代码文件

| 文件路径 | 功能 | 状态 |
|---------|------|------|
| `origin_code_refactored/data_transformation/order_book_transformer.py` | 订单簿重构 | ✅待实现 |
| `origin_code_refactored/data_transformation/train_test_builder.py` | 特征工程 | ✅待实现 |
| `origin_code_refactored/data_transformation/utils.py` | 公共工具函数 | ✅待实现 |
| `origin_code_refactored/feature_selection/feature_analyzer.py` | 特征分析 | ✅待实现 |
| `origin_code_refactored/model_selection/rolling_trainer.py` | 滚动窗口训练 | ✅待实现 |
| `origin_code_refactored/model_selection/backtest.py` | P&L回测 | ✅待实现 |
| `origin_code_refactored/config.py` | 全局配置 | ✅待实现 |
| `origin_code_refactored/main_pipeline.py` | 主流程 | ✅待实现 |
| `origin_code_refactored/requirements.txt` | 依赖清单 | ✅待实现 |

### 9.2 文档文件

| 文件 | 内容 |
|------|------|
| `README.md` | 项目说明、安装指南、使用示例 |
| `CHANGELOG.md` | 版本变更记录 |
| `API_REFERENCE.md` | API文档（函数签名、参数说明） |

### 9.3 输出示例

| 类型 | 文件示例 |
|------|---------|
| 订单簿快照 | `outputs/order_books/order_book_3_2014_1_2.csv` |
| 特征矩阵 | `outputs/features/features_3_2014_1_2_UP.parquet` |
| 训练模型 | `outputs/models/model_window0_RandomForest.pkl` |
| 训练摘要 | `outputs/reports/training_summary_UP.csv` |
| P&L报告 | `outputs/reports/pnl_report_3depth.csv` |
| 日志 | `logs/pipeline_20240115_093045.log` |

## 10. 后续优化建议

### 10.1 性能优化
- 使用Numba JIT加速订单簿重构循环
- 采用Dask并行处理多天数据
- 使用Parquet替代CSV存储大文件

### 10.2 功能扩展
- 支持动态N档订单簿深度
- 添加实时流式处理模式
- 集成超参数自动优化（Optuna）

### 10.3 工程化改进
- Docker容器化部署
- 添加CI/CD流程
- 集成MLflow进行实验跟踪
        pnl_df.to_csv(pnl_path, index=False)
        logger.info(f'P&L报告已保存: {pnl_path}')
    
    return pnl_results


def main():
    parser = argparse.ArgumentParser(description='订单簿数据处理与机器学习交易策略')
    parser.add_argument('--year', type=int, required=True, help='年份（如2014）')
    parser.add_argument('--month', type=int, required=True, help='月份（1-12）')
    parser.add_argument('--day', type=int, required=True, help='日期（1-31）')
    parser.add_argument('--series', type=str, required=True, help='合约代码（如CNF14）')
    parser.add_argument('--data_path', type=str, required=True, help='原始数据路径前缀')
    parser.add_argument('--skip_reconstruction', action='store_true', help='跳过订单簿重构')
    parser.add_argument('--skip_training', action='store_true', help='跳过模型训练')
    parser.add_argument('--skip_backtest', action='store_true', help='跳过回测')
    
    args = parser.parse_args()
    
    logger.info('\n' + '=' * 80)
    logger.info('订单簿数据处理与机器学习交易策略流程启动')
    logger.info('=' * 80)
    logger.info(f'日期: {args.year}-{args.month:02d}-{args.day:02d}')
    logger.info(f'合约: {args.series}')
    logger.info('=' * 80 + '\n')
    
    # 执行流程
    try:
        # 步骤1
        if not args.skip_reconstruction:
            order_book_path = run_order_book_reconstruction(
                args.year, args.month, args.day, args.series, args.data_path
            )
        else:
            order_book_path = config.ORDER_BOOK_DIR / f'order_book_{config.ORDERBOOK_DEPTH}_{args.year}_{args.month}_{args.day}.csv'
        
        # 步骤2
        feature_paths = run_feature_engineering(order_book_path)
        
        # 步骤3
        if not args.skip_training:
            training_results = run_model_training(feature_paths)
        else:
            training_results = None
        
        # 步骤4
        if not args.skip_backtest and training_results:
            pnl_results = run_backtest(training_results, feature_paths)
        
        logger.info('\n' + '=' * 80)
        logger.info('流程执行完成！')
        logger.info('=' * 80)
        
    except Exception as e:
        logger.error(f'流程执行失败: {str(e)}', exc_info=True)
        raise


if __name__ == '__main__':
    main()
```

### 7.2 使用示例
```bash
# 完整流程
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_

# 跳过订单簿重构（使用已有快照）
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction

# 仅特征工程和训练
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction \
    --skip_backtest
```

## 8. 质量保证与测试

### 8.1 单元测试设计

#### 测试覆盖范围

| 模块 | 测试类 | 关键测试用例 |
|------|--------|-------------|
| order_book_transformer | `TestOrderBookTransformer` | 测试read_file、insert、draw_out、订单簿一致性 |
| train_test_builder | `TestFeatureEngineering` | 测试rise_ask、weight_percentage、标签生成 |
| rolling_trainer | `TestRollingTrainer` | 测试单窗口训练、滚动窗口逻辑、摘要生成 |

#### 示例测试代码
```python
# tests/test_order_book_transformer.py
import unittest
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

class TestOrderBookTransformer(unittest.TestCase):
    
    def setUp(self):
        """初始化测试环境"""
        self.transformer = OrderBookTransformer(best_price_number=3)
    
    def test_read_file(self):
        """测试CSV读取功能"""
        # 创建测试数据
        test_data = pd.DataFrame({
            'Series': ['CNF14'] * 10,
            'Price': range(100, 110),
            'QuantityDifference': [10] * 10
        })
        test_path = 'test_data.csv'
        test_data.to_csv(test_path, index=False)
        
        # 测试读取
        result = self.transformer.read_file(2014, 1, 2, 'test_', 'CNF14')
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 10)
    
    def test_insert_order(self):
        """测试订单插入功能"""
        # 创建测试订单簿
        order_book = pd.DataFrame({
            'Price': [100.5, 100.0, 99.5],
            'Quantity': [10, 20, 30]
        })
        
        new_order = pd.DataFrame({
            'Price': [100.2],
            'Quantity': [15]
        })
        
        # 插入订单
        result = self.transformer.insert(order_book, new_order, 1)
        
        self.assertEqual(len(result), 4)
        self.assertEqual(result.iloc[1]['Price'], 100.2)
    
    def test_order_book_consistency(self):
        """测试订单簿一致性"""
        # 模拟订单流
        orders = [
            {'Price': 100.0, 'Quantity': 10, 'Side': 'B'},
            {'Price': 100.5, 'Quantity': 5, 'Side': 'A'},
            {'Price': 100.0, 'Quantity': -5, 'Side': 'B'}  # 撤单
        ]
        
        # 处理订单流
        bid_book, ask_book = self.transformer.process_order_stream(orders)
        
        # 验证买盘剩余数量
        self.assertEqual(bid_book[bid_book['Price'] == 100.0]['Quantity'].sum(), 5)


if __name__ == '__main__':
    unittest.main()
```

### 8.2 性能基准测试

#### 性能指标

| 模块 | 指标 | 目标 | 测量方法 |
|------|------|------|---------|
| order_book_transformer | 处理速度 | >1000条/秒 | 使用timeit计时 |
| feature_engineering | 特征计算时间 | <10秒/天 | 使用cProfile分析 |
| model_training | 单窗口训练时间 | <5分钟 | 记录每个窗口耗时 |

#### 性能测试脚本
```python
# tests/benchmark_performance.py
import time
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

def benchmark_order_book_transformation():
    """订单簿重构性能测试"""
    # 生成测试数据（模拟1天逐笔数据，约100万条）
    n_records = 1000000
    test_data = pd.DataFrame({
        'TimeStamp': pd.date_range('2014-01-02 09:00:00', periods=n_records, freq='1ms'),
        'Price': np.random.randint(1000, 1100, n_records),
        'QuantityDifference': np.random.choice([-10, -5, 5, 10], n_records),
        'BidOrAsk': np.random.choice(['B', 'A'], n_records)
    })
    
    transformer = OrderBookTransformer(best_price_number=3)
    
    # 计时
    start_time = time.time()
    _, _, _ = transformer.process_data(test_data)
    elapsed_time = time.time() - start_time
    
    # 计算速度
    speed = n_records / elapsed_time
    
    print(f'订单簿重构性能测试:')
    print(f'  记录数: {n_records:,}')
    print(f'  耗时: {elapsed_time:.2f}秒')
    print(f'  处理速度: {speed:.0f}条/秒')
    
    assert speed >= 1000, f'处理速度{speed:.0f}条/秒低于目标1000条/秒'


if __name__ == '__main__':
    benchmark_order_book_transformation()
```

## 9. 交付清单

### 9.1 代码文件

| 文件路径 | 功能 | 状态 |
|---------|------|------|
| `origin_code_refactored/data_transformation/order_book_transformer.py` | 订单簿重构 | ✅待实现 |
| `origin_code_refactored/data_transformation/train_test_builder.py` | 特征工程 | ✅待实现 |
| `origin_code_refactored/data_transformation/utils.py` | 公共工具函数 | ✅待实现 |
| `origin_code_refactored/feature_selection/feature_analyzer.py` | 特征分析 | ✅待实现 |
| `origin_code_refactored/model_selection/rolling_trainer.py` | 滚动窗口训练 | ✅待实现 |
| `origin_code_refactored/model_selection/backtest.py` | P&L回测 | ✅待实现 |
| `origin_code_refactored/config.py` | 全局配置 | ✅待实现 |
| `origin_code_refactored/main_pipeline.py` | 主流程 | ✅待实现 |
| `origin_code_refactored/requirements.txt` | 依赖清单 | ✅待实现 |

### 9.2 文档文件

| 文件 | 内容 |
|------|------|
| `README.md` | 项目说明、安装指南、使用示例 |
| `CHANGELOG.md` | 版本变更记录 |
| `API_REFERENCE.md` | API文档（函数签名、参数说明） |

### 9.3 输出示例

| 类型 | 文件示例 |
|------|---------|
| 订单簿快照 | `outputs/order_books/order_book_3_2014_1_2.csv` |
| 特征矩阵 | `outputs/features/features_3_2014_1_2_UP.parquet` |
| 训练模型 | `outputs/models/model_window0_RandomForest.pkl` |
| 训练摘要 | `outputs/reports/training_summary_UP.csv` |
| P&L报告 | `outputs/reports/pnl_report_3depth.csv` |
| 日志 | `logs/pipeline_20240115_093045.log` |

## 10. 后续优化建议

### 10.1 性能优化
- 使用Numba JIT加速订单簿重构循环
- 采用Dask并行处理多天数据
- 使用Parquet替代CSV存储大文件

### 10.2 功能扩展
- 支持动态N档订单簿深度
- 添加实时流式处理模式
- 集成超参数自动优化（Optuna）

### 10.3 工程化改进
- Docker容器化部署
- 添加CI/CD流程
- 集成MLflow进行实验跟踪
        # 保存P&L报告
        pnl_path = config.REPORT_DIR / f'pnl_report_{period}.csv'
        pnl_df.to_csv(pnl_path, index=False)
        logger.info(f'P&L报告已保存: {pnl_path}')
    
    return pnl_results


def main():
    parser = argparse.ArgumentParser(description='订单簿数据处理与机器学习交易策略')
    parser.add_argument('--year', type=int, required=True, help='年份（如2014）')
    parser.add_argument('--month', type=int, required=True, help='月份（1-12）')
    parser.add_argument('--day', type=int, required=True, help='日期（1-31）')
    parser.add_argument('--series', type=str, required=True, help='合约代码（如CNF14）')
    parser.add_argument('--data_path', type=str, required=True, help='原始数据路径前缀')
    parser.add_argument('--skip_reconstruction', action='store_true', help='跳过订单簿重构')
    parser.add_argument('--skip_training', action='store_true', help='跳过模型训练')
    parser.add_argument('--skip_backtest', action='store_true', help='跳过回测')
    
    args = parser.parse_args()
    
    logger.info('
' + '=' * 80)
    logger.info('订单簿数据处理与机器学习交易策略流程启动')
    logger.info('=' * 80)
    logger.info(f'日期: {args.year}-{args.month:02d}-{args.day:02d}')
    logger.info(f'合约: {args.series}')
    logger.info('=' * 80 + '
')
    
    # 执行流程
    try:
        # 步骤1
        if not args.skip_reconstruction:
            order_book_path = run_order_book_reconstruction(
                args.year, args.month, args.day, args.series, args.data_path
            )
        else:
            order_book_path = config.ORDER_BOOK_DIR / f'order_book_{config.ORDERBOOK_DEPTH}_{args.year}_{args.month}_{args.day}.csv'
        
        # 步骤2
        feature_paths = run_feature_engineering(order_book_path)
        
        # 步骤3
        if not args.skip_training:
            training_results = run_model_training(feature_paths)
        else:
            training_results = None
        
        # 步骤4
        if not args.skip_backtest and training_results:
            pnl_results = run_backtest(training_results, feature_paths)
        
        logger.info('
' + '=' * 80)
        logger.info('流程执行完成！')
        logger.info('=' * 80)
        
    except Exception as e:
        logger.error(f'流程执行失败: {str(e)}', exc_info=True)
        raise


if __name__ == '__main__':
    main()
```

### 7.2 使用示例
```bash
# 完整流程
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_

# 跳过订单簿重构（使用已有快照）
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction

# 仅特征工程和训练
python main_pipeline.py \
    --year 2014 \
    --month 1 \
    --day 2 \
    --series CNF14 \
    --data_path /data/CN_Futures_ \
    --skip_reconstruction \
    --skip_backtest
```

## 8. 质量保证与测试

### 8.1 单元测试设计

#### 测试覆盖范围

| 模块 | 测试类 | 关键测试用例 |
|------|--------|-------------|
| order_book_transformer | `TestOrderBookTransformer` | 测试read_file、insert、draw_out、订单簿一致性 |
| train_test_builder | `TestFeatureEngineering` | 测试rise_ask、weight_percentage、标签生成 |
| rolling_trainer | `TestRollingTrainer` | 测试单窗口训练、滚动窗口逻辑、摘要生成 |

#### 示例测试代码
```python
# tests/test_order_book_transformer.py
import unittest
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

class TestOrderBookTransformer(unittest.TestCase):
    
    def setUp(self):
        """初始化测试环境"""
        self.transformer = OrderBookTransformer(best_price_number=3)
    
    def test_read_file(self):
        """测试CSV读取功能"""
        # 创建测试数据
        test_data = pd.DataFrame({
            'Series': ['CNF14'] * 10,
            'Price': range(100, 110),
            'QuantityDifference': [10] * 10
        })
        test_path = 'test_data.csv'
        test_data.to_csv(test_path, index=False)
        
        # 测试读取
        result = self.transformer.read_file(2014, 1, 2, 'test_', 'CNF14')
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 10)
    
    def test_insert_order(self):
        """测试订单插入功能"""
        # 创建测试订单簿
        order_book = pd.DataFrame({
            'Price': [100.5, 100.0, 99.5],
            'Quantity': [10, 20, 30]
        })
        
        new_order = pd.DataFrame({
            'Price': [100.2],
            'Quantity': [15]
        })
        
        # 插入订单
        result = self.transformer.insert(order_book, new_order, 1)
        
        self.assertEqual(len(result), 4)
        self.assertEqual(result.iloc[1]['Price'], 100.2)
    
    def test_order_book_consistency(self):
        """测试订单簿一致性"""
        # 模拟订单流
        orders = [
            {'Price': 100.0, 'Quantity': 10, 'Side': 'B'},
            {'Price': 100.5, 'Quantity': 5, 'Side': 'A'},
            {'Price': 100.0, 'Quantity': -5, 'Side': 'B'}  # 撤单
        ]
        
        # 处理订单流
        bid_book, ask_book = self.transformer.process_order_stream(orders)
        
        # 验证买盘剩余数量
        self.assertEqual(bid_book[bid_book['Price'] == 100.0]['Quantity'].sum(), 5)


if __name__ == '__main__':
    unittest.main()
```

### 8.2 性能基准测试

#### 性能指标

| 模块 | 指标 | 目标 | 测量方法 |
|------|------|------|---------|
| order_book_transformer | 处理速度 | >1000条/秒 | 使用timeit计时 |
| feature_engineering | 特征计算时间 | <10秒/天 | 使用cProfile分析 |
| model_training | 单窗口训练时间 | <5分钟 | 记录每个窗口耗时 |

#### 性能测试脚本
```python
# tests/benchmark_performance.py
import time
import pandas as pd
import numpy as np
from data_transformation.order_book_transformer import OrderBookTransformer

def benchmark_order_book_transformation():
    """订单簿重构性能测试"""
    # 生成测试数据（模拟1天逐笔数据，约100万条）
    n_records = 1000000
    test_data = pd.DataFrame({
        'TimeStamp': pd.date_range('2014-01-02 09:00:00', periods=n_records, freq='1ms'),
        'Price': np.random.randint(1000, 1100, n_records),
        'QuantityDifference': np.random.choice([-10, -5, 5, 10], n_records),
        'BidOrAsk': np.random.choice(['B', 'A'], n_records)
    })
    
    transformer = OrderBookTransformer(best_price_number=3)
    
    # 计时
    start_time = time.time()
    _, _, _ = transformer.process_data(test_data)
    elapsed_time = time.time() - start_time
    
    # 计算速度
    speed = n_records / elapsed_time
    
    print(f'订单簿重构性能测试:')
    print(f'  记录数: {n_records:,}')
    print(f'  耗时: {elapsed_time:.2f}秒')
    print(f'  处理速度: {speed:.0f}条/秒')
    
    assert speed >= 1000, f'处理速度{speed:.0f}条/秒低于目标1000条/秒'


if __name__ == '__main__':
    benchmark_order_book_transformation()
```

## 9. 交付清单

### 9.1 代码文件

| 文件路径 | 功能 | 状态 |
|---------|------|------|
| `origin_code_refactored/data_transformation/order_book_transformer.py` | 订单簿重构 | ✅待实现 |
| `origin_code_refactored/data_transformation/train_test_builder.py` | 特征工程 | ✅待实现 |
| `origin_code_refactored/data_transformation/utils.py` | 公共工具函数 | ✅待实现 |
| `origin_code_refactored/feature_selection/feature_analyzer.py` | 特征分析 | ✅待实现 |
| `origin_code_refactored/model_selection/rolling_trainer.py` | 滚动窗口训练 | ✅待实现 |
| `origin_code_refactored/model_selection/backtest.py` | P&L回测 | ✅待实现 |
| `origin_code_refactored/config.py` | 全局配置 | ✅待实现 |
| `origin_code_refactored/main_pipeline.py` | 主流程 | ✅待实现 |
| `origin_code_refactored/requirements.txt` | 依赖清单 | ✅待实现 |

### 9.2 文档文件

| 文件 | 内容 |
|------|------|
| `README.md` | 项目说明、安装指南、使用示例 |
| `CHANGELOG.md` | 版本变更记录 |
| `API_REFERENCE.md` | API文档（函数签名、参数说明） |

### 9.3 输出示例

| 类型 | 文件示例 |
|------|---------|
| 订单簿快照 | `outputs/order_books/order_book_3_2014_1_2.csv` |
| 特征矩阵 | `outputs/features/features_3_2014_1_2_UP.parquet` |
| 训练模型 | `outputs/models/model_window0_RandomForest.pkl` |
| 训练摘要 | `outputs/reports/training_summary_UP.csv` |
| P&L报告 | `outputs/reports/pnl_report_3depth.csv` |
| 日志 | `logs/pipeline_20240115_093045.log` |

## 10. 后续优化建议

### 10.1 性能优化
- 使用Numba JIT加速订单簿重构循环
- 采用Dask并行处理多天数据
- 使用Parquet替代CSV存储大文件

### 10.2 功能扩展
- 支持动态N档订单簿深度
- 添加实时流式处理模式
- 集成超参数自动优化（Optuna）

### 10.3 工程化改进
- Docker容器化部署
- 添加CI/CD流程
- 集成MLflow进行实验跟踪
