# 订单簿高频交易策略重构设计文档

## 一、项目背景与目标

### 1.1 现状分析

**本地项目 (order_book)**
- 已实现订单簿重构功能，通过PostgreSQL数据库加载逐笔委托和成交数据
- 订单簿重建已验证无问题，能够正确处理买卖盘的增删改操作
- 数据来源：本地PostgreSQL数据库，包含order表（逐笔委托）和trans表（逐笔成交）

**开源项目 (test_build)**
- 完整的高频交易策略实现，包含特征提取、模型训练、模型选择等功能
- 特征提取逻辑：30种价格涨跌比率特征 + 17种订单簿深度加权特征
- 模型选择：支持5种机器学习模型（RandomForest、ExtraTrees、AdaBoost、GradientBoosting、SVC）
- 滚动窗口训练机制：使用固定窗口进行时间序列预测

### 1.2 重构目标

将开源项目的特征提取和模型训练逻辑迁移到本地项目，实现以下目标：

1. **数据源替换**：使用本地PostgreSQL数据库替代CSV文件
2. **代码模块化**：简化模块结构，便于维护和理解
3. **逻辑保持一致**：完全保留开源项目的特征计算方式和训练逻辑
4. **环境适配**：适配本地Python环境路径

---

## 二、整体架构设计

### 2.1 模块划分

重构后的项目采用清晰的三层架构：

```
order_book/
├── data/              # 数据层
│   ├── database.py    # 数据库连接和数据加载（已有，保持不变）
│   └── loader.py      # 新增：数据加载和订单簿快照生成适配器
├── orderbook/         # 订单簿层
│   ├── orderbook.py   # 订单簿重构（已有，保持不变）
│   └── enums.py       # 枚举类型（已有，保持不变）
├── features/          # 特征工程层（新增）
│   ├── extractor.py   # 特征提取器：价格涨跌比率 + 订单簿深度特征
│   └── builder.py     # 特征数据集构建器：标签生成 + 时间窗口切分
├── models/            # 模型层（新增）
│   ├── trainer.py     # 模型训练器：滚动窗口训练 + 网格搜索
│   ├── evaluator.py   # 模型评估器：性能指标计算 + 可视化 + 数据持久化
│   └── backtest.py    # 回测分析器：基于保存数据的重复回测分析
└── train.py           # 主训练流程入口（改造）
```

### 2.2 数据流设计

```mermaid
graph TB
    A[PostgreSQL数据库] --> B[DataLoader: 加载逐笔数据]
    B --> C[OrderBook: 重构订单簿]
    C --> D[SnapshotManager: 生成快照序列]
    D --> E[FeatureExtractor: 提取特征]
    E --> F[FeatureBuilder: 构建训练集]
    F --> G[ModelTrainer: 滚动窗口训练]
    G --> H[ModelEvaluator: 评估与可视化]
    H --> I[数据持久化: 保存CSV/Pickle/HDF5]
    I --> J[BacktestAnalyzer: 重复回测分析]
    
    style I fill:#e1f5ff
    style J fill:#fff4e1
```

### 2.3 关键设计原则

1. **特征计算完全复用开源逻辑**：确保计算结果一致性
2. **模块职责单一**：每个模块只负责一个核心功能
3. **接口清晰**：模块之间通过明确的数据结构传递信息
4. **配置外部化**：训练参数通过配置文件管理

---

## 三、核心模块详细设计

### 3.1 数据加载适配器 (data/loader.py)

#### 职责
将数据库加载的逐笔数据转换为订单簿快照序列，作为后续特征提取的输入。

#### 输入
- 股票代码 (symbol)
- 交易日期列表 (dates)
- 时间范围 (start_time, end_time)
- 订单簿深度 (depth)

#### 输出
快照列表，每个快照包含以下字段：

| 字段名 | 类型 | 说明 |
|--------|------|------|
| timestamp | datetime | 快照时间戳 |
| bid_prices | List[float] | 买盘价格列表（降序） |
| bid_volumes | List[int] | 买盘挂单量列表 |
| ask_prices | List[float] | 卖盘价格列表（升序） |
| ask_volumes | List[int] | 卖盘挂单量列表 |
| last_price | float | 最新成交价 |

#### 核心逻辑
1. 使用已有的DatabaseConnection和DataLoader加载逐笔数据
2. 调用OrderBook逐tick更新订单簿状态
3. 在每个tick后生成快照并收集到SnapshotManager
4. 过滤掉9:45之前和14:55之后的快照（适配交易时段）

#### 关键方法

**load_snapshots_from_database**
- 功能：加载指定日期的订单簿快照序列
- 参数：db_config (数据库配置), symbol (股票代码), dates (日期列表), start_time, end_time, depth
- 返回：快照列表

---

### 3.2 特征提取器 (features/extractor.py)

#### 职责
从订单簿快照序列中提取30种价格涨跌比率特征和17种深度加权特征，完全复用开源项目的计算逻辑。

#### 3.2.1 价格涨跌比率特征（30个）

**计算公式**
对于时间窗口 T：
```
rise_ratio(t, T) = (ask1_price(t) - ask1_price(t-T)) / ask1_price(t-T) * 100
```

**时间窗口参数化设计（基于倍数缩放）**

**原项目时间规律分析**：
- 时间窗口序列：360, 390, 420, 450, ..., 1230秒
- 最大公约数：**30秒**
- 表达式：window[i] = 30 × (12 + i)，其中 i = 0, 1, 2, ..., 29
- 系数12是基准倍数（360 = 30 × 12）

**参数化设计方案**：

使用**基准时间单位**和**倍数系数**来统一管理所有时间参数：

```json
{
  "time_scale_config": {
    "base_time_unit": 30,          // 基准时间单位（秒），所有时间的最小公倍数
    "time_multiplier": 1,          // 全局时间倍数（整数），默认1表示使用原项目时间
    "price_window_base": 12,       // 价格窗口起始倍数：360秒 = 30 × 12
    "price_window_count": 30       // 价格特征数量
  }
}
```

**计算公式**：
```
window[i] = base_time_unit × time_multiplier × (price_window_base + i)

其中 i = 0, 1, 2, ..., (price_window_count - 1)
```

**倍数缩放对比表**：

| time_multiplier | 第1个窗口 | 第30个窗口 | 时间跨度 | 适用场景 |
|----------------|----------|-----------|---------|----------|
| 1（原项目） | 360秒(6分钟) | 1230秒(20.5分钟) | 14.5分钟 | 标准频率 |
| 2 | 720秒(12分钟) | 2460秒(41分钟) | 29分钟 | 低频交易 |
| 3 | 1080秒(18分钟) | 3690秒(61.5分钟) | 43.5分钟 | 更低频 |
| **5** | **1800秒(30分钟)** | **6150秒(102.5分钟)** | **72.5分钟** | **极低频** |
| **10** | **3600秒(60分钟)** | **12300秒(205分钟)** | **145分钟** | **日内趋势** |

**反向缩放（高频交易）**：

通过调整 `base_time_unit` 来实现更高频率：

| base_time_unit | time_multiplier | 第1个窗口 | 第30个窗口 | 时间跨度 | 适用场景 |
|---------------|----------------|----------|-----------|---------|----------|
| 30秒 | 1 | 360秒(6分钟) | 1230秒(20.5分钟) | 14.5分钟 | 原项目 |
| **15秒** | **1** | **180秒(3分钟)** | **615秒(10.25分钟)** | **7.25分钟** | **高频2倍** |
| **10秒** | **1** | **120秒(2分钟)** | **410秒(6.8分钟)** | **4.8分钟** | **高频3倍** |
| **6秒** | **1** | **72秒(1.2分钟)** | **246秒(4.1分钟)** | **2.9分钟** | **高频5倍** |
| **5秒** | **1** | **60秒(1分钟)** | **205秒(3.4分钟)** | **2.4分钟** | **高频6倍** |
| **3秒** | **1** | **36秒** | **123秒(2分钟)** | **1.45分钟** | **高频10倍** |

**推荐最小基准时间单位**：

根据A股逐笔数据特性分析：
- A股逐笔数据频率：平均每秒数十笔到数百笔
- 订单簿快照频率：通常每秒可生成数十个快照
- **推荐最小值：3秒**（相当于原项目的10倍提速）
- 再小的时间窗口可能导致：
  - 价格变化不明显（噪音占比过大）
  - 统计意义不足
  - 过拟合风险增加

**原项目时间窗口配置**（base_time_unit=30秒，time_multiplier=1）：

| 特征序号 | 窗口大小 | 特征序号 | 窗口大小 | 特征序号 | 窗口大小 |
|---------|---------|---------|---------|---------|------|
| 1 | 360 | 11 | 660 | 21 | 960 |
| 2 | 390 | 12 | 690 | 22 | 990 |
| 3 | 420 | 13 | 720 | 23 | 1020 |
| 4 | 450 | 14 | 750 | 24 | 1050 |
| 5 | 480 | 15 | 780 | 25 | 1080 |
| 6 | 510 | 16 | 810 | 26 | 1110 |
| 7 | 540 | 17 | 840 | 27 | 1140 |
| 8 | 570 | 18 | 870 | 28 | 1170 |
| 9 | 600 | 19 | 900 | 29 | 1200 |
| 10 | 630 | 20 | 930 | 30 | 1230 |

**边界处理**
- 当 t < T 时，使用开盘价（第一个快照的ask1价格）作为基准
- 当 ask1_price = 0 时，使用全序列ask1的均值填充

**代码实现示例**：
```python
def get_price_rise_windows(base_time_unit, time_multiplier, price_window_base, num_features):
    """
    根据配置生成价格涨跌比率特征的时间窗口列表
    
    Args:
        base_time_unit: 基准时间单位（秒）
        time_multiplier: 全局时间倍数
        price_window_base: 起始倍数
        num_features: 特征数量
    
    Returns:
        时间窗口列表（秒）
    """
    windows = []
    for i in range(num_features):
        window = base_time_unit * time_multiplier * (price_window_base + i)
        windows.append(window)
    
    return windows

# 示例：原项目配置
windows = get_price_rise_windows(
    base_time_unit=30,      # 基准30秒
    time_multiplier=1,      # 倍数1
    price_window_base=12,   # 起始倍数12（360秒）
    num_features=30         # 30个特征
)
# 结果：[360, 390, 420, ..., 1230]

# 示例：高频5倍（缩小为1/5）
windows_high_freq = get_price_rise_windows(
    base_time_unit=6,       # 基准6秒（30/5）
    time_multiplier=1,      # 倍数1
    price_window_base=12,   # 起始倍数12
    num_features=30
)
# 结果：[72, 78, 84, ..., 246]秒
```

#### 3.2.2 订单簿深度加权特征（17组，共34个）

**计算公式**
对于权重组合 (w1, w2, w3)：
```
weighted_ask = w1 * ask_volume1 + w2 * ask_volume2 + w3 * ask_volume3
weighted_bid = w1 * bid_volume1 + w2 * bid_volume2 + w3 * bid_volume3

W_AB = weighted_ask / weighted_bid (比值特征)
W_A_B = (weighted_ask - weighted_bid) / (weighted_ask + weighted_bid) (差值特征)
```

**权重组合配置**（17组）
| 组号 | 权重组合 (w1, w2, w3) | 组号 | 权重组合 (w1, w2, w3) | 组号 | 权重组合 (w1, w2, w3) |
|------|----------------------|------|----------------------|------|----------------------|
| 1 | (100, 0, 0) | 7 | (60, 40, 0) | 13 | (20, 80, 0) |
| 2 | (0, 100, 0) | 8 | (50, 50, 0) | 14 | (30, 70, 0) |
| 3 | (0, 0, 100) | 9 | (70, 20, 10) | 15 | (40, 60, 0) |
| 4 | (90, 10, 0) | 10 | (50, 30, 20) | 16 | (10, 20, 70) |
| 5 | (80, 20, 0) | 11 | (1, 1, 1) | 17 | (20, 30, 50) |
| 6 | (70, 30, 0) | 12 | (10, 90, 1) | | |

每组生成2个特征，总共34个特征。

#### 关键方法

**extract_price_rise_features**
- 功能：计算30种时间窗口的价格涨跌比率
- 参数：snapshots (快照列表)
- 返回：30个numpy数组的字典

**extract_depth_weighted_features**
- 功能：计算17组权重的订单簿深度特征
- 参数：snapshots (快照列表)
- 返回：34个numpy数组的字典（每组2个特征）

---

### 3.3 特征数据集构建器 (features/builder.py)

#### 职责
将提取的特征与交易标签组合，构建用于模型训练的数据集，按上午和下午两个时段分割。

**核心功能**：实现开源项目中 `traded_label_one_second()` 和 `Feature_DataFrame_UP/DOWN()` 函数的逻辑，为每一秒生成标签和特征向量。

#### 3.3.1 交易标签生成（核心逻辑）

**标签定义**

基于开源项目的交易策略逻辑，标签表示：在当前时刻 t，如果以当前买1价（bid_price_1）买入，能否在未来 traded_time 秒内以更低的卖1价（ask_price_1）平仓获利。

- **label = 1**：当前买1价 > 未来 traded_time 秒内的最低卖1价（可交易，可以盈利）
- **label = 0**：当前买1价 <= 未来最低卖1价（不可交易，无法盈利或亏损）

**交易逻辑说明**

这是一个反向交易策略：
1. 在时刻 t，以当前 bid_price_1[t] 价格买入（市价买入，立即成交）
2. 在未来 [t, t+traded_time] 时间窗口内，寻找最低的 ask_price_1
3. 如果存在 min(ask_price_1[t:t+traded_time]) < bid_price_1[t]，则可以以更低价格平仓获利

**详细生成规则**

基于开源项目 `traded_label_one_second()` 函数的逻辑：

```
对于每一秒 t（从 time1 到 time2）：

  步骤1：查找当前秒的快照索引
    - 如果当前秒有快照：使用该快照的索引 index
    - 如果当前秒无快照：使用上一秒的索引 index（前向填充）
  
  步骤2：生成交易标签
    情况A：距离收盘时间充足（t < 25200 - traded_time）
      - 查找未来 traded_time 秒内的时间窗口：[t, t+traded_time]
      - 找到该窗口结束时刻对应的快照索引 index_min
      - 提取该窗口内所有卖1价：traded_min = ask_price_1[index : index_min]
      - 判断：
          if bid_price_1[index] > min(traded_min):
              label = 1  # 可交易
          else:
              label = 0  # 不可交易
    
    情况B：接近收盘（t >= 25200 - traded_time）
      - 直接与收盘时刻的卖1价比较
      - 判断：
          if bid_price_1[index] > ask_price_1[-1]:  # -1表示最后一个快照
              label = 1
          else:
              label = 0
  
  步骤3：提取当前时刻的特征值
    - 从特征数组中提取索引为 index 的值
    - 如果当前秒无快照，则复用上一秒的特征值和标签
```

**时间对齐处理**

开源项目使用相对秒数（相对于09:00）：
- `time_second_basic[i]`：第 i 个快照相对09:00的秒数
- 对于每一秒 t，查找满足条件的快照：
  ```
  index_array = np.where((time_second_basic < t+1) & (time_second_basic >= t))
  ```
- 如果该秒有多个快照，取最后一个：`index = index_array[-1]`

**数据库快照适配**

对于从数据库生成的快照序列：
1. 每个快照包含 timestamp（datetime对象）
2. 转换为相对秒数：
   ```
   base_time = datetime.combine(trade_date, time(9, 0, 0))
   time_second_basic[i] = (snapshot[i]['timestamp'] - base_time).total_seconds()
   ```
3. 提取价格序列：
   ```
   bid_price_1 = [snapshot['bid_prices'][0] for snapshot in snapshots]
   ask_price_1 = [snapshot['ask_prices'][0] for snapshot in snapshots]
   ```

**前向填充策略**

当某一秒无快照数据时（`len(index_array) == 0`）：
- 使用上一秒的 index 索引
- 复用上一秒的标签值：`traded.append(traded[-1])`
- 复用上一秒的所有特征值：`rise_ratio_second_1.append(rise_ratio_second_1[-1])`

**边界条件处理**

1. **首秒处理**（t = 0 或 t = 14400）：
   - 查找第一个快照：`index_one = np.where(time_second_basic <= t)[0][-1]`
   - 作为该时段的起始索引

2. **收盘窗口不足**（t >= 25200 - traded_time）：
   - 无法查看完整的未来窗口
   - 直接与收盘价比较：`bid_price_1[index] > ask_price_1[-1]`

3. **缺失价格处理**：
   - 如果 ask_price_1 或 bid_price_1 为 0，需要预处理填充
   - 开源项目使用均值填充：`Ask1[Ask1 == 0] = np.mean(Ask1)`

#### 3.3.2 时间段切分

| 时段 | 时间范围 | 相对秒数（相对09:00） | 说明 |
|------|---------|---------------------|------|
| 上午 (UP) | 09:00 - 11:30 | 0 - 9000秒 | 早盘交易时段 |
| 下午 (DOWN) | 13:00 - 16:00 | 14400 - 25200秒 | 午盘交易时段 |

#### 输出格式

**DataFrame结构**（共65列）
| 列索引 | 字段名 | 说明 |
|--------|--------|------|
| 0 | label | 交易标签（0或1） |
| 1-30 | rise_ratio_1 ~ rise_ratio_30 | 30个价格涨跌比率特征 |
| 31-64 | w_divid_*, w_diff_* | 34个深度加权特征 |

#### 关键方法

**build_dataset**
- 功能：从特征字典和快照列表构建完整数据集
- 参数：features (特征字典), snapshots (快照列表), traded_time (预测窗口秒数)
- 返回：(data_morning, data_afternoon) 两个DataFrame
- 逻辑：完全复用开源项目 `traded_label_one_second()` 的标签生成逻辑

**generate_labels_for_timerange**
- 功能：为指定时间段的每一秒生成标签
- 参数：time1 (起始秒), time2 (结束秒), time_second_basic (时间戳数组), bid_price_1, ask_price_1, traded_time
- 返回：标签数组（长度为 time2 - time1）
- 核心实现：
  ```
  for i in range(time1, time2):
      # 查找当前秒的快照索引
      index_array = np.where((time_second_basic < i+1) & (time_second_basic >= i))
      if len(index_array) > 0:
          index = index_array[-1]
          # 生成标签
          if i < 25200 - traded_time:
              index_min = np.where(time_second_basic <= i + traded_time)[0][-1]
              traded_min = ask_price_1[index:index_min]
              label = 1 if bid_price_1[index] > np.min(traded_min) else 0
          else:
              label = 1 if bid_price_1[index] > ask_price_1[-1] else 0
      else:
          # 前向填充
          label = labels[-1] if labels else 0
      labels.append(label)
  ```

---

### 3.4 模型训练器 (models/trainer.py)

#### 职责
实现滚动窗口训练机制，对5种机器学习模型进行网格搜索和训练，完全复用开源项目的训练逻辑。

#### 3.4.1 模型配置

**支持的模型列表**
| 模型名称 | 类 | 说明 |
|---------|----|----|
| RandomForestClassifier | sklearn.ensemble.RandomForestClassifier | 随机森林 |
| ExtraTreesClassifier | sklearn.ensemble.ExtraTreesClassifier | 极端随机树 |
| AdaBoostClassifier | sklearn.ensemble.AdaBoostClassifier | AdaBoost集成 |
| GradientBoostingClassifier | sklearn.ensemble.GradientBoostingClassifier | 梯度提升树 |
| SVC | sklearn.svm.SVC | 支持向量机 |

**超参数网格配置**

RandomForestClassifier 和 ExtraTreesClassifier：
- n_estimators: [10, 50, 100, 200]
- max_depth: [3, 5, 10, None]
- min_samples_split: [2, 5, 10]

AdaBoostClassifier：
- estimator: DecisionTreeClassifier(max_depth=1)
- n_estimators: [10, 50, 100, 200]
- learning_rate: [0.01, 0.1, 1.0]

GradientBoostingClassifier：
- n_estimators: [10, 50, 100, 200]
- max_depth: [3, 5, 10]
- learning_rate: [0.01, 0.1, 1.0]

SVC：
- C: [0.1, 1, 10]
- kernel: ['linear', 'rbf']
- gamma: ['scale', 'auto']

#### 3.4.2 滚动窗口训练机制

**训练窗口参数化设计（基于倍数缩放）**

**原项目参数分析**：
- 训练窗口：1800秒（30分钟）= 30秒 × 60
- 预测窗口（滚动步长）：10秒 = 10秒 × 1
- 最大公约数：**10秒**

**参数化配置方案**：

```json
{
  "rolling_window_config": {
    "base_time_unit": 10,          // 基准时间单位（秒），原项目为10秒
    "time_multiplier": 1,          // 全局时间倍数（整数）
    "train_window_base": 180,      // 训练窗口基数：1800秒 = 10 × 180
    "pred_window_base": 1          // 预测窗口基数：10秒 = 10 × 1
  }
}
```

**计算公式**：
```
latest_sec = base_time_unit × time_multiplier × train_window_base
pred_sec = base_time_unit × time_multiplier × pred_window_base
```

**倍数缩放对比表**：

| time_multiplier | 训练窗口 | 预测窗口(步长) | 窗口数量(上午9000秒) | 适用场景 |
|----------------|---------|--------------|-------------------|----------|
| 1（原项目） | 1800秒(30分钟) | 10秒 | ~720个 | 标准频率 |
| 2 | 3600秒(60分钟) | 20秒 | ~270个 | 低频交易 |
| 3 | 5400秒(90分钟) | 30秒 | ~120个 | 更低频 |
| **5** | **9000秒(150分钟)** | **50秒** | **~60个** | **极低频** |
| **10** | **18000秒(300分钟)** | **100秒** | **无法在上午完成** | **跨时段** |

**反向缩放（高频交易）**：

通过调整 `base_time_unit` 实现更高频率：

| base_time_unit | time_multiplier | 训练窗口 | 预测窗口 | 窗口数量 | 适用场景 |
|---------------|----------------|---------|---------|---------|----------|
| 10秒 | 1 | 1800秒(30分钟) | 10秒 | ~720个 | 原项目 |
| **5秒** | **1** | **900秒(15分钟)** | **5秒** | **~1440个** | **高频2倍** |
| **3秒** | **1** | **540秒(9分钟)** | **3秒** | **~2400个** | **高频3倍** |
| **2秒** | **1** | **360秒(6分钟)** | **2秒** | **~3600个** | **高频5倍** |
| **1秒** | **1** | **180秒(3分钟)** | **1秒** | **~7200个** | **高频10倍** |

**推荐最小基准时间单位**：
- **推荐最小值：2秒**（相当于原项目的5倍提速）
- 考虑因素：
  - 训练窗口太小会导致训练样本不足
  - 预测窗口太小会导致噪音过大
  - 滚动窗口数量过多会大幅增加计算时间
- **1秒基准**可作为极限情况（7200个滚动窗口，计算量巨大）

**滚动机制流程**
```mermaid
graph LR
    A[时刻t] --> B[训练集: t到t+1800秒]
    B --> C[测试集: t+1800到t+1810秒]
    C --> D[时刻t+10]
    D --> E[训练集: t+10到t+1810秒]
    E --> F[测试集: t+1810到t+1820秒]
```

**每个窗口的训练流程**
1. 划分训练集 X_train, y_train 和测试集 X_test, y_test
2. 对每个模型执行5折交叉验证网格搜索（并行执行）
3. 使用最优参数在训练集上重新训练模型
4. 在测试集上预测并计算评估指标
5. 记录预测结果和性能指标

#### 关键方法

**train_with_rolling_window**
- 功能：执行滚动窗口训练
- 参数：data_2014 (数据集列表), models (模型字典), param_grids (参数网格), latest_sec, pred_sec, n_jobs (并行核心数)
- 返回：训练结果对象（包含所有窗口的预测值和指标）

---

### 3.5 模型评估器 (models/evaluator.py)

#### 职责
计算模型性能指标、生成可视化图表、持久化保存训练结果，支持重复回测分析。

#### 3.5.1 评估指标

**核心指标定义**
| 指标名称 | 计算方式 | 说明 |
|---------|---------|------|
| CV_Accuracy | GridSearchCV.best_score_ | 交叉验证准确率 |
| Test_Accuracy | accuracy_score(y_test, y_pred) | 测试集准确率 |
| F1_Score | f1_score(y_test, y_pred) | F1分数 |
| Precision_1 | TP / (TP+FP) for label=1 | 预测为1时实际为1的精确率 |
| Precision_0 | TN / (TN+FN) for label=0 | 预测为0时实际为0的精确率 |
| Pred_Count_1 | sum(y_pred == 1) | 预测为1的样本数 |
| Pred_Count_0 | sum(y_pred == 0) | 预测为0的样本数 |

#### 3.5.2 可视化图表

**生成的图表清单**

**1. 模型性能对比图表**
- accuracy_comparison.png - 所有模型测试准确率时间序列对比
- cv_scores.png - 所有模型交叉验证分数时间序列对比
- best_cv_scores.png - 每个滚动窗口的最佳交叉验证分数
- all_models_f1_score_comparison.png - 所有模型F1分数对比

**2. 精确率分析图表**
- precision_1_chart.png - 各模型预测为1时的精确率趋势（滚动窗口序列）
- precision_0_chart.png - 各模型预测为0时的精确率趋势（滚动窗口序列）
- all_models_precision_1_comparison.png - 所有模型精确率1综合对比
- all_models_precision_0_comparison.png - 所有模型精确率0综合对比

**3. 预测行为分析图表**
- pred_count_1_chart.png - 各模型预测为1的数量趋势
- pred_count_0_chart.png - 各模型预测为0的数量趋势
- all_models_pred_count_1_comparison.png - 所有模型预测数量1对比
- all_models_pred_count_0_comparison.png - 所有模型预测数量0对比

**4. 单模型详细图表（每个模型生成）**
- {model_name}_test_accuracy_chart.png - 单模型测试准确率趋势
- {model_name}_cv_accuracy_chart.png - 单模型交叉验证准确率趋势
- {model_name}_f1_score_chart.png - 单模型F1分数趋势
- {model_name}_precision_1_chart.png - 单模型精确率1趋势
- {model_name}_precision_0_chart.png - 单模型精确率0趋势
- {model_name}_pred_count_1_chart.png - 单模型预测数量1趋势
- {model_name}_pred_count_0_chart.png - 单模型预测数量0趋势

#### 3.5.3 数据持久化保存

**保存的数据文件清单**

**1. CSV格式结果文件**

| 文件名 | 内容说明 | 用途 |
|--------|---------|------|
| all_models_summary.csv | 所有模型的性能汇总统计 | 快速比较模型性能 |
| summary_day_{day_idx}.csv | 每天的模型性能排名表 | 查看当日最佳模型 |
| {model_name}_detailed_results.csv | 单模型每个滚动窗口的详细指标 | 详细性能分析 |
| {model_name}_rolling_window_data.csv | 单模型滚动窗口完整数据 | 时间序列分析 |

**CSV文件字段定义**：

{model_name}_detailed_results.csv 结构：
```
Rolling_Window_Index, CV_Accuracy, Test_Accuracy, F1_Score, 
Precision_1, Precision_0, Pred_Count_1, Pred_Count_0
```

all_models_summary.csv 结构：
```
Model, CV_Accuracy_Mean, Test_Accuracy_Mean, F1_Score_Mean,
Precision_1_Mean, Precision_0_Mean, Pred_Count_1_Mean, Pred_Count_0_Mean
```

**2. Pickle格式原始数据文件（用于回测）**

| 文件名 | 内容说明 | 数据结构 |
|--------|---------|----------|
| predict_values_day.pkl | 所有模型每个滚动窗口的预测值 | Dict[model_name, List[List[int]]] |
| true_values_day.pkl | 每个滚动窗口的真实标签值 | Dict[model_name, List[List[int]]] |
| cv_acc_day.pkl | 每个模型的交叉验证准确率序列 | Dict[model_name, List[List[float]]] |
| model_keys.pkl | 模型名称列表 | List[str] |
| features_data.pkl | 每个滚动窗口的特征矩阵 | List[pd.DataFrame] |
| snapshots_metadata.pkl | 快照序列的元数据信息 | Dict[str, Any] |

**3. HDF5格式特征数据文件（可选，用于大数据集）**

| 文件名 | 内容说明 | 优势 |
|--------|---------|------|
| features_all_windows.h5 | 所有滚动窗口的特征矩阵 | 高效存储和读取大规模数据 |
| snapshots_all_windows.h5 | 所有滚动窗口的订单簿快照 | 支持部分读取和压缩 |

HDF5数据集结构：
```
/window_{idx}/
  - features: (n_samples, 64) 特征矩阵
  - labels: (n_samples,) 标签向量
  - timestamps: (n_samples,) 时间戳
  - metadata: 窗口元数据（起始时间、结束时间、样本数等）
```

#### 3.5.4 回测支持功能

**回测数据加载器 (BacktestDataLoader)**

功能：从已保存的文件中加载数据，支持重复回测分析。

关键方法：

**load_saved_predictions**
- 功能：加载已保存的预测结果和真实标签
- 参数：output_dir (输出目录)
- 返回：(predict_values_day, true_values_day, cv_acc_day, model_keys)
- 说明：使用pickle加载所有模型的预测数据

**load_features_from_csv**
- 功能：从CSV文件加载单模型的详细结果
- 参数：csv_file_path (CSV文件路径), model_name (模型名称)
- 返回：pd.DataFrame (包含所有滚动窗口的指标)
- 说明：支持从CSV重新生成图表

**load_features_from_hdf5**
- 功能：从HDF5文件加载特征数据
- 参数：h5_file_path (HDF5文件路径), window_indices (窗口索引列表)
- 返回：List[pd.DataFrame] (特征矩阵列表)
- 说明：高效加载大规模特征数据

**回测分析器 (BacktestAnalyzer)**

功能：基于已保存的数据进行各种回测分析。

支持的回测场景：

**1. 模型策略回测**
- 使用不同模型选择策略（最佳CV分数、最稳定模型、集成投票等）
- 计算累积收益曲线
- 分析胜率、夏普比率、最大回撤等指标

**2. 参数敏感性分析**
- 调整时间窗口参数（traded_time、latest_sec等）
- 重新计算标签并评估性能变化
- 无需重新训练模型

**3. 特征重要性分析**
- 从保存的特征数据中分析特征分布
- 计算特征与标签的相关性
- 识别关键特征

**4. 时段性能分析**
- 分析上午/下午时段性能差异
- 识别最佳交易时段
- 生成时段对比图表

#### 关键方法

**evaluate_and_visualize**
- 功能：生成所有评估指标和可视化图表
- 参数：training_results (训练结果对象), output_dir (输出目录)
- 返回：无（直接保存文件）
- 输出：生成所有CSV文件、PNG图表、Pickle文件

**save_all_results**
- 功能：持久化保存所有训练结果
- 参数：training_results, output_dir, save_features (是否保存特征), use_hdf5 (是否使用HDF5)
- 返回：已保存文件路径列表
- 说明：统一管理所有数据保存操作

**plot_from_saved_csv**
- 功能：从保存的CSV文件重新生成图表
- 参数：csv_file_path (CSV路径), output_dir (输出目录), model_name (模型名称)
- 返回：无（生成新图表）
- 说明：无需重新训练即可调整可视化样式

**run_backtest_analysis**
- 功能：执行完整的回测分析流程
- 参数：output_dir (输出目录), analysis_type (分析类型), custom_params (自定义参数)
- 返回：回测结果报告（Dict或DataFrame）
- 说明：支持多种回测场景

---

### 3.6 回测分析器 (models/backtest.py)

#### 职责
基于已保存的特征数据和预测结果，提供多种回测分析功能，支持快速迭代和策略优化。

#### 3.6.1 回测场景支持

**场景1：模型选择策略回测**

支持多种模型选择策略：

| 策略名称 | 逻辑描述 | 适用场景 |
|---------|---------|----------|
| best_cv_score | 每个窗口选择CV分数最高的模型 | 最大化单窗口预测能力 |
| most_stable | 选择历史标准差最小的模型 | 追求稳定性和风险控制 |
| ensemble_voting | 多个模型投票决定 | 集成学习提升鲁棒性 |
| fixed_model | 始终使用指定模型 | 测试单个模型表现 |
| weighted_ensemble | 按CV分数加权投票 | 平衡性能和稳定性 |

**回测输出指标**：
- 累积收益曲线
- 胜率 (Win Rate)
- 夏普比率 (Sharpe Ratio)
- 最大回撤 (Max Drawdown)
- 平均盈亏 (Average P&L)
- 交易次数分布

**场景2：参数敏感性分析**

无需重新训练模型，直接调整参数并重新计算标签：

**可调整的参数**：
- traded_time：标签预测窗口大小（例如：300秒、600秒、900秒）
- latest_sec：训练窗口大小（例如：1200秒、1800秒、2400秒）
- pred_sec：预测窗口步长（例如：5秒、10秒、20秒）

**分析流程**：
1. 从保存的快照数据中提取价格序列
2. 根据新的traded_time重新生成标签
3. 使用原有预测结果计算新标签下的准确率
4. 生成参数敏感性分析报告

**输出**：
- 参数与准确率的关系曲线
- 最优参数组合推荐
- 参数稳定性分析

**场景3：特征重要性分析**

从保存的特征数据中分析特征贡献：

**分析方法**：
- 计算每个特征与标签的相关系数
- 使用互信息 (Mutual Information) 评估特征重要性
- 提取模型的feature_importances_（如果已保存）
- 统计分析：P值、置信区间

**输出可视化**：
- 特征重要性排名条形图
- 特征相关性热力图
- Top N 重要特征分布直方图
- 特征与标签的散点图矩阵

**场景4：时段性能分析**

对比不同时段的模型表现：

**分析维度**：
- 上午 vs 下午性能对比
- 开盘前30分钟 vs 中间时段 vs 收盘前30分钟
- 每小时粒度的性能分布
- 波动率与准确率的关系

**输出**：
- 时段准确率对比条形图
- 时间序列热力图
- 最佳交易时段推荐

#### 3.6.2 数据加载器

**BacktestDataLoader 类**

功能：统一管理回测数据的加载。

关键方法：

**load_predictions**
```python
def load_predictions(output_dir: str) -> Tuple[Dict, Dict, Dict, List]:
    """
    加载已保存的预测结果
    
    Args:
        output_dir: 输出目录路径
    
    Returns:
        predict_values_day: Dict[model_name, List[List[int]]]
        true_values_day: Dict[model_name, List[List[int]]]
        cv_acc_day: Dict[model_name, List[List[float]]]
        model_keys: List[str]
    
    Raises:
        FileNotFoundError: 如果必要的文件不存在
    """
```

**load_features_hdf5**
```python
def load_features_hdf5(h5_file_path: str, 
                       window_indices: Optional[List[int]] = None) -> Dict[int, pd.DataFrame]:
    """
    从HDF5文件加载特征数据
    
    Args:
        h5_file_path: HDF5文件路径
        window_indices: 要加载的窗口索引列表，None表示加载所有
    
    Returns:
        Dict[window_idx, pd.DataFrame] - 窗口索引到特征矩阵的映射
    """
```

**load_snapshots_metadata**
```python
def load_snapshots_metadata(pkl_file_path: str) -> Dict[str, Any]:
    """
    加载快照元数据
    
    Args:
        pkl_file_path: Pickle文件路径
    
    Returns:
        包含快照时间序列、价格序列等元数据的字典
    """
```

#### 3.6.3 回测分析器核心类

**BacktestAnalyzer 类**

功能：执行各种回测分析任务。

关键方法：

**analyze_model_selection_strategy**
```python
def analyze_model_selection_strategy(
    strategy: str,
    predict_values_day: Dict,
    true_values_day: Dict,
    cv_acc_day: Dict,
    model_keys: List[str],
    custom_params: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    分析不同模型选择策略的效果
    
    Args:
        strategy: 策略名称 ('best_cv_score', 'most_stable', 'ensemble_voting', ...)
        predict_values_day: 预测值字典
        true_values_day: 真实值字典
        cv_acc_day: CV准确率字典
        model_keys: 模型名称列表
        custom_params: 自定义参数（如权重、投票阈值等）
    
    Returns:
        包含准确率、累积收益等指标的字典
    """
```

**analyze_parameter_sensitivity**
```python
def analyze_parameter_sensitivity(
    snapshots_metadata: Dict,
    predict_values: List,
    param_name: str,
    param_values: List[float]
) -> pd.DataFrame:
    """
    分析参数敏感性
    
    Args:
        snapshots_metadata: 快照元数据（包含价格序列）
        predict_values: 预测结果列表
        param_name: 参数名称 ('traded_time', 'latest_sec', 'pred_sec')
        param_values: 要测试的参数值列表
    
    Returns:
        包含参数值和对应性能指标的DataFrame
    """
```

**analyze_feature_importance**
```python
def analyze_feature_importance(
    features_data: Dict[int, pd.DataFrame],
    labels_data: Dict[int, np.ndarray],
    method: str = 'correlation'
) -> pd.DataFrame:
    """
    分析特征重要性
    
    Args:
        features_data: 特征数据字典 {window_idx: features_df}
        labels_data: 标签数据字典 {window_idx: labels_array}
        method: 分析方法 ('correlation', 'mutual_info', 'statistical')
    
    Returns:
        特征重要性排名DataFrame
    """
```

**analyze_time_period_performance**
```python
def analyze_time_period_performance(
    predict_values_day: Dict,
    true_values_day: Dict,
    snapshots_metadata: Dict,
    periods: List[Tuple[int, int]]
) -> pd.DataFrame:
    """
    分析不同时段的模型性能
    
    Args:
        predict_values_day: 预测值字典
        true_values_day: 真实值字典
        snapshots_metadata: 快照元数据（包含时间信息）
        periods: 时段列表 [(start_sec, end_sec), ...]
    
    Returns:
        各时段性能指标对比DataFrame
    """
```

#### 3.6.4 可视化生成器

**BacktestVisualizer 类**

功能：为回测结果生成专业的可视化图表。

关键方法：

**plot_strategy_comparison**
- 功能：对比多种策略的累积收益曲线
- 输出：strategy_comparison.png

**plot_parameter_sensitivity**
- 功能：绘制参数敏感性分析曲线
- 输出：parameter_sensitivity_{param_name}.png

**plot_feature_importance**
- 功能：绘制特征重要性条形图和热力图
- 输出：feature_importance_bar.png, feature_correlation_heatmap.png

**plot_time_period_performance**
- 功能：绘制不同时段的性能对比图
- 输出：time_period_performance.png

---

## 四、主训练流程改造 (train.py)

### 4.1 流程编排

主训练流程串联所有模块，实现端到端的训练流程：

```mermaid
graph TD
    A[加载配置] --> B[连接数据库]
    B --> C[数据加载适配器: 生成快照序列]
    C --> D[特征提取器: 提取64个特征]
    D --> E[特征构建器: 生成训练数据集]
    E --> F[模型训练器: 滚动窗口训练]
    F --> G[模型评估器: 评估与可视化]
    G --> H[保存结果]
```

### 4.2 配置管理

**数据库配置 (config/db_config.json)**
保持现有配置不变：
```json
{
  "host": "localhost",
  "port": 5432,
  "database": "postgres",
  "user": "postgres",
  "password": "123456"
}
```

**训练配置 (config/train_config.json)**
新增训练参数配置（支持倍数缩放的时间参数化）：
```json
{
  "symbol": "123072",
  "train_dates": ["2025-12-31"],
  "start_time": "09:00:00",
  "end_time": "15:00:00",
  "depth": 3,
  
  "time_scale_config": {
    "base_time_unit": 30,          // 全局基准时间单位（秒），影响价格特征
    "time_multiplier": 1,          // 全局时间倍数（整数），1表示原项目速度
    
    "label_generation": {
      "base_time_unit": 10,         // 标签预测窗口的基准单位（秒）
      "traded_time_base": 60,       // 标签预测窗口基数：600秒 = 10 × 60
      "time_multiplier": null       // null表示使用全局time_multiplier
    },
    
    "price_rise_features": {
      "price_window_base": 12,      // 起始倍数：360秒 = 30 × 12
      "num_features": 30,           // 特征数量
      "time_multiplier": null       // null表示使用全局time_multiplier
    },
    
    "rolling_window": {
      "base_time_unit": 10,         // 滚动窗口的基准单位（秒）
      "train_window_base": 180,     // 训练窗口基数：1800秒 = 10 × 180
      "pred_window_base": 1,        // 预测窗口基数：10秒 = 10 × 1
      "time_multiplier": null       // null表示使用全局time_multiplier
    }
  },
  
  "output_dir": "./output/"
}
```

**快速调整频率场景**：

**1. 保持原项目配置**：
```json
{
  "time_scale_config": {
    "base_time_unit": 30,
    "time_multiplier": 1
  }
}
```
- 价格窗口: 360~1230秒（6~20.5分钟）
- 标签预测: 600秒（10分钟）
- 训练窗口: 1800秒（30分钟），步长10秒

**2. 降低为5倍频率（放慢5倍）**：
```json
{
  "time_scale_config": {
    "base_time_unit": 30,
    "time_multiplier": 5
  }
}
```
- 价格窗口: 1800~6150秒（30~102.5分钟）
- 标签预测: 3000秒（50分钟）
- 训练窗口: 9000秒（150分钟），步长50秒
- **说明**：适合低频日内交易，一个上午只能训练少量窗口

**3. 提高为2倍频率（加快2倍）**：
```json
{
  "time_scale_config": {
    "base_time_unit": 15,    // 减半基准单位
    "time_multiplier": 1
  }
}
```
- 价格窗口: 180~615秒（3~10.25分钟）
- 标签预测: 300秒（5分钟）
- 训练窗口: 900秒（15分钟），步长5秒
- **说明**：高频交易场景，更快捕捉价格变化

**4. 提高为5倍频率（加快5倍）**：
```json
{
  "time_scale_config": {
    "base_time_unit": 6,     // 1/5基准单位
    "time_multiplier": 1,
    "rolling_window": {
      "base_time_unit": 2    // 滚动窗口用2秒基准
    }
  }
}
```
- 价格窗口: 72~246秒（1.2~4.1分钟）
- 标签预测: 120秒（2分钟）
- 训练窗口: 360秒（6分钟），步长2秒
- **说明**：极高频场景，快速响应市场变化

**5. 提高为10倍频率（加快10倍）**：
```json
{
  "time_scale_config": {
    "base_time_unit": 3,     // 1/10基准单位
    "time_multiplier": 1,
    "rolling_window": {
      "base_time_unit": 1    // 滚动窗口用1秒基准
    }
  }
}
```
- 价格窗口: 36~123秒（0.6~2分钟）
- 标签预测: 60秒（1分钟）
- 训练窗口: 180秒（3分钟），步长1秒
- **说明**：极限高频，计算量极大（~7200个滚动窗口）

**6. 独立调整某个模块（混合频率）**：
```json
{
  "time_scale_config": {
    "base_time_unit": 30,
    "time_multiplier": 1,
    "label_generation": {
      "time_multiplier": 2  // 只放慢标签预测窗口到1200秒（20分钟）
    }
  }
}
```

### 4.3 执行命令

**运行训练**
```bash
h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/.venv/Scripts/python.exe order_book/train.py --config config/train_config.json --db-config config/db_config.json
```

---

## 五、数据适配细节

### 5.1 快照格式转换

**开源项目CSV格式**
- 每4行一组：时间戳行 + 买1 + 买2 + 买3
- 价格需要除以100
- 缺失值用0填充

**本地数据库格式**
- order表：逐笔委托（OrderTime, OrderType, Side, Price, Volume, OrderNO）
- trans表：逐笔成交（TradeTime, ExecType, TradePrice, TradeVolume, BuyNo, SellNo）

**转换策略**
1. 使用OrderBook类重构订单簿状态
2. 在每个tick后调用get_snapshot生成标准快照
3. 快照格式对齐开源项目需求：
   - bid_prices[0:3] 对应买1-买3价格
   - bid_volumes[0:3] 对应买1-买3挂单量
   - ask_prices[0:3] 对应卖1-卖3价格
   - ask_volumes[0:3] 对应卖1-卖3挂单量

### 5.2 时间戳对齐

**开源项目时间处理**
- 使用相对秒数：相对于09:00的秒数
- 上午时段：0 - 9000秒（09:00 - 11:30）
- 下午时段：14400 - 25200秒（13:00 - 16:00）

**本地数据库时间处理**
- OrderTime 和 TradeTime 为datetime对象
- 需要转换为相对秒数：(timestamp - 基准时间09:00).total_seconds()

### 5.3 数据量差异处理

**开源项目假设**
- 每秒至少有一个快照
- 数据长度约9000个样本（上午时段）

**本地数据库特性**
- tick频率不固定，可能某些秒无数据
- 需要前向填充策略：无数据时使用上一秒的值

---

## 六、测试与验证策略

### 6.1 单元测试范围

**特征提取验证**
- 验证价格涨跌比率计算结果与开源项目一致
- 验证深度加权特征计算结果与开源项目一致
- 测试边界条件：时间窗口不足、价格为0等

**数据集构建验证**
- 验证标签生成逻辑正确性
- 验证时间段切分正确性
- 验证DataFrame格式与开源项目一致

**模型训练验证**
- 验证滚动窗口划分逻辑
- 验证超参数网格配置正确
- 验证并行训练结果一致性

### 6.2 集成测试策略

**端到端验证**
1. 使用相同的CSV数据（order_book_3_2014_1_2.csv）
2. 对比开源项目和重构项目的输出结果：
   - 特征矩阵维度是否一致
   - 训练集/测试集划分是否一致
   - 模型预测结果是否相近（允许随机性差异）

### 6.3 性能验证

**性能指标对比**
- 特征提取耗时
- 模型训练耗时
- 内存占用情况

---

## 七、项目依赖与环境

### 7.1 核心依赖包

| 包名 | 版本要求 | 用途 |
|------|---------|------|
| numpy | >= 1.23.0 | 数值计算 |
| pandas | >= 1.5.0 | 数据处理 |
| scikit-learn | >= 1.2.0 | 机器学习模型 |
| psycopg2 | >= 2.9.0 | PostgreSQL连接 |
| matplotlib | >= 3.6.0 | 可视化 |
| seaborn | >= 0.12.0 | 高级可视化 |
| joblib | >= 1.2.0 | 并行计算 |
| tqdm | >= 4.64.0 | 进度条 |

### 7.2 Python环境

- Python版本：3.8+
- 环境路径：h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/.venv/Scripts/python.exe

---

## 八、风险评估与缓解

### 8.1 技术风险

| 风险项 | 影响程度 | 缓解措施 |
|--------|---------|---------|
| 特征计算精度差异 | 高 | 编写单元测试对比开源项目输出 |
| 时间对齐错误 | 高 | 详细记录时间转换逻辑，增加日志输出 |
| 数据量不足导致训练失败 | 中 | 增加数据验证检查，提前报错 |
| 内存溢出 | 中 | 使用float32精度，分批处理大数据集 |
| 并行计算冲突 | 低 | 限制n_jobs参数，避免资源竞争 |

### 8.2 性能风险

| 风险项 | 影响程度 | 缓解措施 |
|--------|---------|---------|
| 数据库查询慢 | 中 | 使用连接池，增加索引优化 |
| 特征提取慢 | 中 | 使用numpy向量化计算 |
| 滚动窗口训练慢 | 高 | 利用并行计算加速，调整窗口参数 |

---

## 九、实施计划

### 9.1 开发阶段

| 阶段 | 任务 | 预估工作量 | 产出物 |
|------|------|-----------|--------|
| 阶段1 | 数据加载适配器开发 | 1天 | data/loader.py |
| 阶段2 | 特征提取器开发 | 2天 | features/extractor.py |
| 阶段3 | 特征构建器开发 | 1天 | features/builder.py |
| 阶段4 | 模型训练器开发 | 2天 | models/trainer.py |
| 阶段5 | 模型评估器开发 | 2天 | models/evaluator.py |
| 阶段6 | 回测分析器开发 | 2天 | models/backtest.py |
| 阶段7 | 主流程改造与集成 | 1天 | train.py |
| 阶段8 | 单元测试与集成测试 | 2天 | 测试用例 |

总计：13个工作日

### 9.2 交付物清单

**代码交付物**
- data/loader.py - 数据加载适配器
- features/extractor.py - 特征提取器
- features/builder.py - 特征构建器
- models/trainer.py - 模型训练器
- models/evaluator.py - 模型评估器
- models/backtest.py - 回测分析器
- train.py - 主训练流程（改造）
- config/train_config.json - 训练配置文件

**文档交付物**
- 本设计文档
- API使用说明文档
- 测试报告

**输出结果**
- output/ 目录下的模型评估图表和CSV文件
- output/ 目录下的Pickle和HDF5数据文件（用于回测）
- backtest_results/ 目录下的回测分析报告和图表

---

## 十、附录

### 10.1 特征命名映射

**价格涨跌比率特征 (30个)**
- rise_ratio_1 ~ rise_ratio_30

**深度加权特征 (34个)**
- w_divid_100, w_diff_100
- w_divid_010, w_diff_010
- w_divid_001, w_diff_001
- w_divid_910, w_diff_910
- w_divid_820, w_diff_820
- w_divid_730, w_diff_730
- w_divid_640, w_diff_640
- w_divid_550, w_diff_550
- w_divid_721, w_diff_721
- w_divid_532, w_diff_532
- w_divid_111, w_diff_111
- w_divid_190, w_diff_190
- w_divid_280, w_diff_280
- w_divid_370, w_diff_370
- w_divid_460, w_diff_460
- w_divid_127, w_diff_127
- w_divid_235, w_diff_235

### 10.2 关键术语表

| 术语 | 定义 |
|------|------|
| 订单簿快照 | 某一时刻订单簿的状态，包含买卖盘的价格和挂单量 |
| 价格涨跌比率 | 当前卖1价相对历史某时刻的涨跌百分比 |
| 深度加权特征 | 对订单簿多档位挂单量进行加权计算的指标 |
| 滚动窗口 | 固定大小的训练窗口，按时间向前滑动 |
| 交易标签 | 预测未来一段时间内是否可以盈利交易的标签 |
| 网格搜索 | 遍历超参数组合寻找最优参数的方法 |
| 交叉验证 | 将训练集分成多个子集进行多次训练验证的方法 |

### 10.3 时间参数化计算工具

**工具函数设计**：

```python
class TimeParameterManager:
    """
    时间参数管理器：统一管理所有时间相关参数的计算
    """
    
    def __init__(self, config):
        """
        Args:
            config: 时间参数化配置字典
        """
        self.global_factor = config.get('global_frequency_factor', 1.0)
        self.config = config
    
    def _get_factor(self, module_config):
        """获取模块的频率系数，如果为None则使用全局系数"""
        factor = module_config.get('frequency_factor')
        return factor if factor is not None else self.global_factor
    
    def get_label_traded_time(self):
        """获取标签生成的预测时间窗口"""
        cfg = self.config['label_generation']
        factor = self._get_factor(cfg)
        return cfg['base_unit'] * cfg['traded_time_multiplier'] * factor
    
    def get_price_rise_windows(self):
        """获取价格涨跌比率特征的时间窗口列表"""
        cfg = self.config['price_rise_features']
        factor = self._get_factor(cfg)
        base = cfg['base_unit']
        start = cfg['start_multiplier']
        inc = cfg['increment']
        num = cfg['num_features']
        
        return [base * (start + i * inc) * factor for i in range(num)]
    
    def get_rolling_window_params(self):
        """获取滚动窗口训练参数"""
        cfg = self.config['rolling_window']
        factor = self._get_factor(cfg)
        base = cfg['base_unit']
        
        latest_sec = base * cfg['train_window_multiplier'] * factor
        pred_sec = base * cfg['pred_window_multiplier'] * factor
        
        return latest_sec, pred_sec
    
    def get_time_ranges(self):
        """获取上午和下午时段的时间范围（相对秒数）"""
        # 上午：09:00-11:30 (0-9000秒)
        # 下午：13:00-16:00 (14400-25200秒)
        # 注意：这些是绝对时间范围，不受频率系数影响
        return {
            'morning': (0, 9000),
            'afternoon': (14400, 25200)
        }

# 使用示例
time_manager = TimeParameterManager(config['time_parameterization'])

# 获取各个时间参数
traded_time = time_manager.get_label_traded_time()  # 600秒 或 300秒（factor=0.5时）
price_windows = time_manager.get_price_rise_windows()  # [360, 390, ...] 或 [180, 195, ...]（factor=0.5时）
latest_sec, pred_sec = time_manager.get_rolling_window_params()  # (1800, 10) 或 (900, 5)（factor=0.5时）
```

**配置验证器**：

```python
def validate_time_config(config, max_time=25200):
    """
    验证时间配置的合理性
    
    Args:
        config: 时间参数化配置
        max_time: 最大时间限制（秒），默认为全天交易时长
    
    Returns:
        (is_valid, warnings)
    """
    manager = TimeParameterManager(config)
    warnings = []
    
    # 检查traded_time不能超过剩余交易时间
    traded_time = manager.get_label_traded_time()
    if traded_time > max_time:
        warnings.append(f"traded_time ({traded_time}秒) 超过最大时间限制 ({max_time}秒)")
    
    # 检查价格窗口不能超过最大时间
    price_windows = manager.get_price_rise_windows()
    max_window = max(price_windows)
    if max_window > max_time:
        warnings.append(f"最大价格窗口 ({max_window}秒) 超过最大时间限制 ({max_time}秒)")
    
    # 检查训练窗口不能超过时段长度
    latest_sec, pred_sec = manager.get_rolling_window_params()
    if latest_sec > 9000:  # 上午时段长度
        warnings.append(f"训练窗口 ({latest_sec}秒) 超过上午时段长度 (9000秒)")
    
    # 检查预测窗口不能为0
    if pred_sec <= 0:
        warnings.append(f"预测窗口 ({pred_sec}秒) 必须大于0")
    
    return len(warnings) == 0, warnings
```

### 10.4 参考资料

1. 开源项目原始代码：test_build/Train_Test_Builder_v3.py
2. 开源项目模型选择：test_build/model_selection.py
3. 本地订单簿实现：order_book/orderbook/orderbook.py
4. 数据库加载实现：order_book/data/database.py
---

## 六、测试与验证策略

### 6.1 单元测试范围

**特征提取验证**
- 验证价格涨跌比率计算结果与开源项目一致
- 验证深度加权特征计算结果与开源项目一致
- 测试边界条件：时间窗口不足、价格为0等

**数据集构建验证**
- 验证标签生成逻辑正确性
- 验证时间段切分正确性
- 验证DataFrame格式与开源项目一致

**模型训练验证**
- 验证滚动窗口划分逻辑
- 验证超参数网格配置正确
- 验证并行训练结果一致性

### 6.2 集成测试策略

**端到端验证**
1. 使用相同的CSV数据（order_book_3_2014_1_2.csv）
2. 对比开源项目和重构项目的输出结果：
   - 特征矩阵维度是否一致
   - 训练集/测试集划分是否一致
   - 模型预测结果是否相近（允许随机性差异）

### 6.3 性能验证

**性能指标对比**
- 特征提取耗时
- 模型训练耗时
- 内存占用情况

---

## 七、项目依赖与环境

### 7.1 核心依赖包

| 包名 | 版本要求 | 用途 |
|------|---------|------|
| numpy | >= 1.23.0 | 数值计算 |
| pandas | >= 1.5.0 | 数据处理 |
| scikit-learn | >= 1.2.0 | 机器学习模型 |
| psycopg2 | >= 2.9.0 | PostgreSQL连接 |
| matplotlib | >= 3.6.0 | 可视化 |
| seaborn | >= 0.12.0 | 高级可视化 |
| joblib | >= 1.2.0 | 并行计算 |
| tqdm | >= 4.64.0 | 进度条 |

### 7.2 Python环境

- Python版本：3.8+
- 环境路径：h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/.venv/Scripts/python.exe

---

## 八、风险评估与缓解

### 8.1 技术风险

| 风险项 | 影响程度 | 缓解措施 |
|--------|---------|---------|
| 特征计算精度差异 | 高 | 编写单元测试对比开源项目输出 |
| 时间对齐错误 | 高 | 详细记录时间转换逻辑，增加日志输出 |
| 数据量不足导致训练失败 | 中 | 增加数据验证检查，提前报错 |
| 内存溢出 | 中 | 使用float32精度，分批处理大数据集 |
| 并行计算冲突 | 低 | 限制n_jobs参数，避免资源竞争 |

### 8.2 性能风险

| 风险项 | 影响程度 | 缓解措施 |
|--------|---------|---------|
| 数据库查询慢 | 中 | 使用连接池，增加索引优化 |
| 特征提取慢 | 中 | 使用numpy向量化计算 |
| 滚动窗口训练慢 | 高 | 利用并行计算加速，调整窗口参数 |

---

## 九、实施计划

### 9.1 开发阶段

| 阶段 | 任务 | 预估工作量 | 产出物 |
|------|------|-----------|--------|
| 阶段1 | 数据加载适配器开发 | 1天 | data/loader.py |
| 阶段2 | 特征提取器开发 | 2天 | features/extractor.py |
| 阶段3 | 特征构建器开发 | 1天 | features/builder.py |
| 阶段4 | 模型训练器开发 | 2天 | models/trainer.py |
| 阶段5 | 模型评估器开发 | 2天 | models/evaluator.py |
| 阶段6 | 回测分析器开发 | 2天 | models/backtest.py |
| 阶段7 | 主流程改造与集成 | 1天 | train.py |
| 阶段8 | 单元测试与集成测试 | 2天 | 测试用例 |

总计：13个工作日

### 9.2 交付物清单

**代码交付物**
- data/loader.py - 数据加载适配器
- features/extractor.py - 特征提取器
- features/builder.py - 特征构建器
- models/trainer.py - 模型训练器
- models/evaluator.py - 模型评估器
- models/backtest.py - 回测分析器
- train.py - 主训练流程（改造）
- config/train_config.json - 训练配置文件

**文档交付物**
- 本设计文档
- API使用说明文档
- 测试报告

**输出结果**
- output/ 目录下的模型评估图表和CSV文件
- output/ 目录下的Pickle和HDF5数据文件（用于回测）
- backtest_results/ 目录下的回测分析报告和图表

---

## 十、附录

### 10.1 特征命名映射

**价格涨跌比率特征 (30个)**
- rise_ratio_1 ~ rise_ratio_30

**深度加权特征 (34个)**
- w_divid_100, w_diff_100
- w_divid_010, w_diff_010
- w_divid_001, w_diff_001
- w_divid_910, w_diff_910
- w_divid_820, w_diff_820
- w_divid_730, w_diff_730
- w_divid_640, w_diff_640
- w_divid_550, w_diff_550
- w_divid_721, w_diff_721
- w_divid_532, w_diff_532
- w_divid_111, w_diff_111
- w_divid_190, w_diff_190
- w_divid_280, w_diff_280
- w_divid_370, w_diff_370
- w_divid_460, w_diff_460
- w_divid_127, w_diff_127
- w_divid_235, w_diff_235

### 10.2 关键术语表

| 术语 | 定义 |
|------|------|
| 订单簿快照 | 某一时刻订单簿的状态，包含买卖盘的价格和挂单量 |
| 价格涨跌比率 | 当前卖1价相对历史某时刻的涨跌百分比 |
| 深度加权特征 | 对订单簿多档位挂单量进行加权计算的指标 |
| 滚动窗口 | 固定大小的训练窗口，按时间向前滑动 |
| 交易标签 | 预测未来一段时间内是否可以盈利交易的标签 |
| 网格搜索 | 遍历超参数组合寻找最优参数的方法 |
| 交叉验证 | 将训练集分成多个子集进行多次训练验证的方法 |

### 10.3 时间参数化计算工具

**工具函数设计**：

```python
class TimeParameterManager:
    """
    时间参数管理器：统一管理所有时间相关参数的计算
    """
    
    def __init__(self, config):
        """
        Args:
            config: 时间参数化配置字典
        """
        self.global_factor = config.get('global_frequency_factor', 1.0)
        self.config = config
    
    def _get_factor(self, module_config):
        """获取模块的频率系数，如果为None则使用全局系数"""
        factor = module_config.get('frequency_factor')
        return factor if factor is not None else self.global_factor
    
    def get_label_traded_time(self):
        """获取标签生成的预测时间窗口"""
        cfg = self.config['label_generation']
        factor = self._get_factor(cfg)
        return cfg['base_unit'] * cfg['traded_time_multiplier'] * factor
    
    def get_price_rise_windows(self):
        """获取价格涨跌比率特征的时间窗口列表"""
        cfg = self.config['price_rise_features']
        factor = self._get_factor(cfg)
        base = cfg['base_unit']
        start = cfg['start_multiplier']
        inc = cfg['increment']
        num = cfg['num_features']
        
        return [base * (start + i * inc) * factor for i in range(num)]
    
    def get_rolling_window_params(self):
        """获取滚动窗口训练参数"""
        cfg = self.config['rolling_window']
        factor = self._get_factor(cfg)
        base = cfg['base_unit']
        
        latest_sec = base * cfg['train_window_multiplier'] * factor
        pred_sec = base * cfg['pred_window_multiplier'] * factor
        
        return latest_sec, pred_sec
    
    def get_time_ranges(self):
        """获取上午和下午时段的时间范围（相对秒数）"""
        # 上午：09:00-11:30 (0-9000秒)
        # 下午：13:00-16:00 (14400-25200秒)
        # 注意：这些是绝对时间范围，不受频率系数影响
        return {
            'morning': (0, 9000),
            'afternoon': (14400, 25200)
        }

# 使用示例
time_manager = TimeParameterManager(config['time_parameterization'])

# 获取各个时间参数
traded_time = time_manager.get_label_traded_time()  # 600秒 或 300秒（factor=0.5时）
price_windows = time_manager.get_price_rise_windows()  # [360, 390, ...] 或 [180, 195, ...]（factor=0.5时）
latest_sec, pred_sec = time_manager.get_rolling_window_params()  # (1800, 10) 或 (900, 5)（factor=0.5时）
```

**配置验证器**：

```python
def validate_time_config(config, max_time=25200):
    """
    验证时间配置的合理性
    
    Args:
        config: 时间参数化配置
        max_time: 最大时间限制（秒），默认为全天交易时长
    
    Returns:
        (is_valid, warnings)
    """
    manager = TimeParameterManager(config)
    warnings = []
    
    # 检查traded_time不能超过剩余交易时间
    traded_time = manager.get_label_traded_time()
    if traded_time > max_time:
        warnings.append(f"traded_time ({traded_time}秒) 超过最大时间限制 ({max_time}秒)")
    
    # 检查价格窗口不能超过最大时间
    price_windows = manager.get_price_rise_windows()
    max_window = max(price_windows)
    if max_window > max_time:
        warnings.append(f"最大价格窗口 ({max_window}秒) 超过最大时间限制 ({max_time}秒)")
    
    # 检查训练窗口不能超过时段长度
    latest_sec, pred_sec = manager.get_rolling_window_params()
    if latest_sec > 9000:  # 上午时段长度
        warnings.append(f"训练窗口 ({latest_sec}秒) 超过上午时段长度 (9000秒)")
    
    # 检查预测窗口不能为0
    if pred_sec <= 0:
        warnings.append(f"预测窗口 ({pred_sec}秒) 必须大于0")
    
    return len(warnings) == 0, warnings
```

### 10.4 参考资料

1. 开源项目原始代码：test_build/Train_Test_Builder_v3.py
2. 开源项目模型选择：test_build/model_selection.py
3. 本地订单簿实现：order_book/orderbook/orderbook.py
4. 数据库加载实现：order_book/data/database.py3. 本地订单簿实现：order_book/orderbook/orderbook.py
4. 数据库加载实现：order_book/data/database.py