# 订单簿特征提取与标签生成模块设计

## 1. 需求概述

基于现有的订单簿重构系统,新增一个特征提取与标签生成模块,该模块需要:

1. 先生成全部tick的订单簿快照(完整重构一天的数据)
2. 支持从全部订单簿中筛选指定时间段的订单簿
3. 对筛选后的订单簿进行时间间隔采样(每隔N毫秒采样一次,初始N=1000)
4. 提取包含订单簿深度、主动交易和撤单统计的多维特征
5. 基于未来价格变化生成三分类标签(-1, 0, 1)
6. 导出为带时间戳的CSV文件
7. 验证生成特征数据的完整性

**数据范围说明**:
- 系统每次处理一天的数据
- 订单簿重构阶段生成完整一天的所有快照
- 后续处理可选择特定时间段

## 2. 系统架构设计

### 2.1 模块组成

新增模块将包含以下组件:

- **订单簿重构管理器(OrderBookManager)**:负责生成全部tick的订单簿快照,并支持按时间段筛选
- **时间采样器(TimeSampler)**:负责对筛选后的订单簿快照按时间间隔采样
- **增强特征提取器(EnhancedFeatureExtractor)**:提取订单簿深度、事件统计特征
- **三分类标签生成器(TrendLabelGenerator)**:生成基于价格涨跌的三分类标签
- **时序数据导出器(TimeSeriesExporter)**:导出带时间戳的CSV文件
- **数据完整性验证器(DataValidator)**:验证特征数据完整性

### 2.2 数据流设计

```mermaid
graph TB
    A[原始逐笔数据] --> B[OrderBook重构]
    B --> C[全部tick快照序列<br/>一天的完整数据]
    C --> D[OrderBookManager<br/>时间段筛选]
    D --> E[筛选后快照序列]
    E --> F[TimeSampler<br/>时间间隔采样]
    F --> G[采样后快照序列]
    G --> H[EnhancedFeatureExtractor<br/>提取特征]
    G --> I[TrendLabelGenerator<br/>生成标签]
    H --> J[特征矩阵]
    I --> K[标签向量]
    J --> L[TimeSeriesExporter<br/>CSV导出]
    K --> L
    G --> L
    L --> M[带时间戳CSV文件]
    M --> N[DataValidator<br/>完整性验证]
    N --> O[验证报告]
```

**关键流程说明**:

1. **完整重构阶段**: 先使用OrderBook重构一天内所有tick的订单簿快照
2. **时间段筛选阶段**: 从全部快照中挑选指定时间段(如上午、下午或全天)
3. **采样阶段**: 对筛选后的快照进行间隔采样,减少数据量
4. **特征提取阶段**: 从采样快照中计算特征值
5. **导出验证阶段**: 将特征数据导出为CSV并验证

## 3. 详细设计

### 3.1 订单簿重构管理器(OrderBookManager)

#### 3.1.1 功能描述

负责生成一天内所有tick的订单簿快照,并支持按时间段筛选快照子集。

#### 3.1.2 功能设计

**完整重构功能**:
- 从数据库加载一天的order表和trans表数据
- 使用OrderBook.update_from_tick逐tick重构订单簿
- 保存所有tick的快照(包含时间戳、订单簿状态、order_events)
- 构建全局事件流供后续特征提取使用

**时间段筛选功能**:
- 支持按精确时间范围筛选快照子集
- 时间格式支持到毫秒级: HH:MM:SS:mmm (如 09:45:00:000)
- 筛选方式:
  - 自定义时间范围: 指定start_time和end_time

#### 3.1.3 输入输出

**输入参数**:
- db_config: 数据库连接配置
- symbol: 证券代码
- trade_date: 交易日期
- start_time: 重构起始时间(默认09:00:00:000)
- end_time: 重构结束时间(默认15:00:00:000)

**输出**:
- all_snapshots: 完整的快照列表
- global_event_stream: 全局事件流[(timestamp, event_dict), ...]
- order_price_map: 订单价格映射表{order_id: price}

**筛选方法**:
- filter_by_time_range(start_time, end_time): 按精确时间范围筛选
  - start_time格式: "HH:MM:SS:mmm" (如 "09:45:00:000")
  - end_time格式: "HH:MM:SS:mmm" (如 "14:55:00:000")
  - 筛选逻辑: start_time <= snapshot.timestamp < end_time
- filter_by_period(period): 按预设时段筛选('UP', 'DOWN', 'FULL')【可选】

#### 3.1.4 实现要点

**快照存储结构**:
每个快照包含:
- timestamp: 快照时间戳
- bid_prices: 买盘价格列表
- ask_prices: 卖盘价格列表
- bid_volumes: 买盘挂单量列表
- ask_volumes: 卖盘挂单量列表
- order_events: 该tick的事件列表

**全局事件流构建**:
- 在重构过程中,将每个tick的order_events合并到全局事件流
- 按时间戳排序,便于后续滑动窗口统计
- 同时构建订单价格映射表,从 add事件提取 order_id -> price

**内存管理**:
- 一天的数据量一般在可控范围内(数百万tick)
- 使用生成器模式可选择性减少内存占用
- 快照存储使用紧凑的数据结构(如numpy数组)

### 3.2 时间采样器(TimeSampler)

#### 3.2.1 功能描述

负责从筛选后的订单簿快照序列中,按固定时间间隔进行采样,获取用于特征提取的快照子集。

#### 3.2.2 采样策略

- **采样方式**:基于快照时间戳,每隔N毫秒选取一个快照
- **时间基准**:以筛选后快照列表中第一个快照的时间戳作为起始时间t0
- **采样点计算**:采样时刻为 t0 + k*N (k=0,1,2,...)
- **快照选择**:选择时间戳最接近采样时刻且不超过该时刻的快照

#### 3.2.3 输入输出

**输入参数**:
- snapshots:筛选后的订单簿快照列表,每个快照包含timestamp字段
- interval_ms:采样间隔(毫秒),默认1000

**输出**:
- sampled_snapshots:采样后的快照列表
- sample_indices:采样快照在原序列中的索引列表

#### 3.2.4 边界处理

- 如果某个采样时刻之前没有快照,跳过该采样点
- 如果最后一个采样点之后剩余时间不足一个间隔,不进行采样

### 3.3 增强特征提取器(EnhancedFeatureExtractor)

#### 3.3.1 功能描述

从采样后的订单簿快照中提取特征,特征包括:订单簿深度信息、主动交易统计、撤单统计。

#### 3.2.2 特征定义

**特征分组**：

| 特征组 | 特征项 | 数量 | 说明 |
|--------|--------|------|------|
| 买盘价格 | bid_price_1 ~ bid_price_10 | 10 | 买盘10档价格 |
| 卖盘价格 | ask_price_1 ~ ask_price_10 | 10 | 卖盘10档价格 |
| 买盘挂单量 | bid_volume_1 ~ bid_volume_10 | 10 | 买盘10档挂单量 |
| 卖盘挂单量 | ask_volume_1 ~ ask_volume_10 | 10 | 卖盘10档挂单量 |
| 主动买单 | active_buy_volume | 1 | 前N毫秒内主动买单总量 |
| 主动买单成交额 | active_buy_amount | 1 | 主动买单量 × 主动买单均价 |
| 主动卖单 | active_sell_volume | 1 | 前N毫秒内主动卖单总量 |
| 主动卖单成交额 | active_sell_amount | 1 | 主动卖单量 × 主动卖单均价 |
| 撤买单 | cancel_buy_volume | 1 | 前N毫秒内撤买单总量 |
| 撤买单价值 | cancel_buy_amount | 1 | 撤买单总量 × 撤买单均价 |
| 撤卖单 | cancel_sell_volume | 1 | 前N毫秒内撤卖单总量 |
| 撤卖单价值 | cancel_sell_amount | 1 | 撤卖单总量 × 撤卖单均价 |

**总计**：40 + 8 = 48个特征

#### 3.2.3 订单簿深度特征提取

从每个采样快照中直接提取：

- 买盘价格：snapshot['bid_prices']，取前10档
- 卖盘价格：snapshot['ask_prices']，取前10档
- 买盘挂单量：snapshot['bid_volumes']，取前10档
- 卖盘挂单量：snapshot['ask_volumes']，取前10档

**缺失值处理**：
- 如果某档位不存在，价格填充为0，挂单量填充为0

#### 3.2.4 事件统计特征提取

基于订单簿的order_events字段进行统计，统计窗口为当前时刻前N毫秒（与采样间隔一致）。

**order_events数据结构**：

OrderBook在update_from_tick方法中记录三种类型的事件：

1. **添加订单事件**（event_type='add'）：
   - 字段：event_type, timestamp, side, order_id, price, volume
   - 来源：order表中OrderType=2（限价委托）
   
2. **撤单事件**（event_type='cancel'）：
   - 字段：event_type, timestamp, side, order_id（或buy_order_id/sell_order_id）, price, volume（或cancel_volume）
   - 来源：
     - order表中OrderType=0（撤单委托）→ 包含order_id, price, volume
     - trans表中ExecType='2'或TradePrice=0（撤单成交）→ 包含buy_order_id/sell_order_id, cancel_volume
   
3. **成交事件**（event_type='trade'）：
   - 字段：event_type, timestamp, buy_order_id, sell_order_id, trade_price, trade_volume
   - 来源：trans表中ExecType='1'且TradePrice>0（正常成交）

**主动买单统计**：

从时间窗口内筛选event_type='trade'的成交事件，判断主动方向的方法：

- **直接比较订单号判断主动方**：
  - 成交事件包含buy_order_id和sell_order_id
  - 订单号大的一方为主动方（后到订单主动吃单）
  - 如果buy_order_id > sell_order_id，则为主动买入
  
- **统计计算**：
  - active_buy_volume = Σ(trade_volume) 对所有主动买单
  - active_buy_amount = Σ(trade_price × trade_volume) 对所有主动买单

**主动卖单统计**：

- **直接比较订单号判断主动方**：
  - 如果sell_order_id > buy_order_id，则为主动卖出
  
- **统计计算**：
  - active_sell_volume = Σ(trade_volume) 对所有主动卖单
  - active_sell_amount = Σ(trade_price × trade_volume) 对所有主动卖单

**撤买单统计**：

从时间窗口内筛选event_type='cancel'且side='buy'的事件：

- **撤单事件已包含side字段**：
  - 来自order表的撤单事件（OrderType=0）：包含side, order_id, price, volume
  - 来自trans表的撤单事件（ExecType='2'）：包含side, buy_order_id/sell_order_id, cancel_volume
  
- **直接筛选side='buy'的撤单事件**：
  - 从order表撤单：直接使用price和volume字段
  - 从trans表撤单：使用cancel_volume，price需通过order_id从add事件映射表查找

- **统计计算**：
  - cancel_buy_volume = Σ(volume或cancel_volume) 对所有side='buy'的撤单
  - cancel_buy_amount = Σ(price × volume) 对所有能获取价格的side='buy'撤单

**撤卖单统计**：

从时间窗口内筛选event_type='cancel'且side='sell'的事件：

- **直接筛选side='sell'的撤单事件**：
  - 处理逻辑同撤买单
  
- **统计计算**：
  - cancel_sell_volume = Σ(volume或cancel_volume) 对所有side='sell'的撤单
  - cancel_sell_amount = Σ(price × volume) 对所有能获取价格的side='sell'撤单

#### 3.2.5 事件统计实现细节

**时间窗口计算**：
- 对于当前采样时刻t，统计窗口为[t - N毫秒, t]
- 由于orderbook.py在每次update_from_tick时会清空order_events（第332行），每个快照的order_events仅包含该tick的事件
- 因此需要收集当前采样点之前所有原始快照的order_events，筛选时间戳在窗口内的事件

**累积统计方式**：

**方法一：遍历原始快照序列**
- 在特征提取前，保留所有原始快照（未采样的完整序列）
- 对每个采样点t，遍历所有原始快照
- 筛选timestamp在[t - N毫秒, t]范围内的快照
- 从这些快照的order_events中提取事件并统计

**方法二：预聚合事件流**（推荐，性能更优）
- 在订单簿重构阶段，将所有快照的order_events合并为全局事件流
- 事件流结构：[(timestamp, event_dict), ...]
- 使用滑动窗口算法，对每个采样点快速筛选窗口内的事件
- 时间复杂度从O(n*m)降低到O(n+m)，其中n为采样点数，m为事件总数

**主动方向判断的实现**：

直接比较成交事件中的buy_order_id和sell_order_id：

- **成交事件结构**：
  - event_type: 'trade'
  - timestamp: datetime对象
  - buy_order_id: 买方订单号
  - sell_order_id: 卖方订单号
  - trade_price: 成交价格
  - trade_volume: 成交数量

- **判断逻辑**：
  - 订单号大的一方为主动方（后到订单）
  - 如果buy_order_id > sell_order_id → 主动买入
  - 如果sell_order_id > buy_order_id → 主动卖出
  - 无需查找add事件或seq_no，订单号本身已体现时间先后顺序

**实现代码逻辑**：
```
对每个trade事件：
  if buy_order_id > sell_order_id:
    # 主动买入
    active_buy_volume += trade_volume
    active_buy_amount += trade_price × trade_volume
  else:
    # 主动卖出
    active_sell_volume += trade_volume
    active_sell_amount += trade_price × trade_volume
```

**撤单价格获取**：

- 来自order表的撤单事件：直接使用事件中的price字段
- 来自trans表的撤单事件：
  - 使用cancel_volume字段作为撤单量
  - price字段缺失，需要通过order_id查找
  - 建立订单价格映射表：从add事件中提取order_id -> price
  - 如果映射表中无此订单，则该撤单仅计入volume，不计入amount

**事件数据要求**：
- OrderBook.order_events在每次update_from_tick时更新（已实现）
- 需要在订单簿重构阶段保存所有快照的order_events到全局事件流
- 或者保留完整的原始快照序列供特征提取阶段使用

### 3.3 三分类标签生成器（TrendLabelGenerator）

#### 3.3.1 功能描述

为每个采样时刻生成标签，标签反映未来N毫秒内的价格趋势。

#### 3.3.2 标签定义

对于当前时刻t的快照，标签计算规则如下：

- **current_bid**：当前时刻的bid_price_1
- **future_min_bid**：未来N毫秒内（时刻区间[t, t+N]）所有快照的bid_price_1的最小值

**标签规则**：

| 条件 | 标签值 | 含义 |
|------|--------|------|
| future_min_bid > 1.002 × current_bid | 1 | 上涨（未来价格显著上升） |
| current_bid > 1.002 × future_min_bid | -1 | 下跌（未来价格显著下降） |
| 其他情况 | 0 | 震荡（价格变化不显著） |

#### 3.3.3 未来窗口确定

- **窗口长度**：N毫秒（与采样间隔一致）
- **窗口范围**：当前采样时刻t到t+N
- **快照筛选**：从所有原始快照中筛选timestamp在[t, t+N]范围内的快照
- **边界处理**：如果是最后几个采样点，未来窗口可能不足N毫秒，此时使用剩余所有快照

#### 3.3.4 涨跌阈值设置

- 初始阈值：1.002（即0.2%的价格变化）
- 阈值可配置，作为TrendLabelGenerator的初始化参数
- 建议根据标的波动率调整阈值

#### 3.3.5 标签分布验证

生成标签后，需统计标签分布：

- label = -1 的比例
- label = 0 的比例
- label = 1 的比例

如果某类标签占比过低（< 5%），需要警告用户调整阈值或采样间隔。

### 3.4 时序数据导出器（TimeSeriesExporter）

#### 3.4.1 功能描述

将采样快照、特征矩阵、标签向量组装成DataFrame，导出为CSV文件。

#### 3.4.2 CSV文件结构

**列定义顺序**：

| 列索引范围 | 列名 | 说明 |
|-----------|------|------|
| 0 | timestamp | 时间戳（ISO格式字符串） |
| 1 | label | 标签值（-1, 0, 1） |
| 2-11 | bid_price_1 ~ bid_price_10 | 买盘10档价格 |
| 12-21 | ask_price_1 ~ ask_price_10 | 卖盘10档价格 |
| 22-31 | bid_volume_1 ~ bid_volume_10 | 买盘10档挂单量 |
| 32-41 | ask_volume_1 ~ ask_volume_10 | 卖盘10档挂单量 |
| 42 | active_buy_volume | 主动买单量 |
| 43 | active_buy_amount | 主动买单成交额 |
| 44 | active_sell_volume | 主动卖单量 |
| 45 | active_sell_amount | 主动卖单成交额 |
| 46 | cancel_buy_volume | 撤买单总量 |
| 47 | cancel_buy_amount | 撤买单价值 |
| 48 | cancel_sell_volume | 撤卖单总量 |
| 49 | cancel_sell_amount | 撤卖单价值 |

**总列数**：50列（1个时间戳 + 1个标签 + 48个特征）

#### 3.4.3 时间戳格式

- 格式：ISO 8601格式（YYYY-MM-DD HH:MM:SS.fff）
- 时区：保持数据库原始时区
- 精度：豪秒级

#### 3.4.4 文件命名规范

**自定义时间范围**:
```
orderbook_features_{symbol}_{date}_{start}_{end}.csv
```

示例:
- `orderbook_features_123072_20251231_094500_145500.csv`
  (表示09:45:00:000到14:55:00:000的数据)


#### 3.4.5 分时段导出

支持按交易时段分别导出:

- **上午时段(UP)**: 09:00:00:000 ~ 11:30:00:000
- **下午时段(DOWN)**: 13:00:00:000 ~ 15:00:00:000
- **全天(FULL)**: 09:00:00:000 ~ 15:00:00:000
- **自定义范围**: 任意指定的时间范围(如 09:45:00:000 ~ 14:55:00:000)

#### 3.4.6 元数据记录

在输出目录生成metadata.json文件，记录：

```
metadata结构示例：
{
  "symbol": "123072",
  "dates": ["2025-12-31"],
  "sampling_interval_ms": 1000,
  "feature_count": 48,
  "total_columns": 50,
  "label_threshold": 1.01,
  "label_distribution": {
    "2025-12-31_FULL": {
      "-1": 1250,
      "0": 15800,
      "1": 1350
    }
  },
  "feature_columns": {
    "orderbook_depth": ["bid_price_1", ..., "ask_volume_10"],
    "active_trades": ["active_buy_volume", ..., "active_sell_amount"],
    "cancellations": ["cancel_buy_volume", ..., "cancel_sell_amount"]
  },
  "generation_time": "2025-01-15 10:30:45"
}
```

### 3.5 数据完整性验证器（DataValidator）

#### 3.5.1 功能描述

验证生成的特征数据是否完整、合理，检测潜在的数据质量问题。

#### 3.5.2 验证项

**基础完整性检查**：

| 验证项 | 检查内容 | 通过标准 |
|--------|----------|----------|
| 时间戳连续性 | 相邻采样点时间间隔 | 与设定采样间隔一致（允许±5%误差） |
| 缺失值检查 | 所有列的NaN/None数量 | 缺失率 < 1% |
| 价格合理性 | bid_price < ask_price | 违反比例 < 0.1% |
| 挂单量非负性 | volume >= 0 | 所有值非负 |
| 标签完整性 | 标签值仅为-1, 0, 1 | 100%符合 |

**数据分布检查**：

| 验证项 | 检查内容 | 预警阈值 |
|--------|----------|----------|
| 标签分布 | 每类标签的占比 | 任一类 < 5% 触发警告 |
| 零值比例 | 订单簿档位零值占比 | 零值率 > 20% 触发警告 |
| 事件统计零值 | 主动交易/撤单统计为0的比例 | 零值率 > 50% 触发警告 |
| 价格跳动异常 | 相邻时刻价格变化超过5% | 异常点 > 1% 触发警告 |

**逻辑一致性检查**：

| 验证项 | 检查内容 | 通过标准 |
|--------|----------|----------|
| 买卖价差 | ask_price_1 - bid_price_1 > 0 | 违反比例 < 0.1% |
| 价格排序 | 买盘递减、卖盘递增 | 违反比例 < 0.1% |
| 成交额一致性 | active_buy_amount > 0 时 active_buy_volume > 0 | 100%一致 |
| 撤单价值一致性 | cancel_buy_amount > 0 时 cancel_buy_volume > 0 | 100%一致 |

#### 3.5.3 验证报告

生成validation_report.json文件：

```
报告结构示例：
{
  "validation_time": "2025-01-15 10:35:20",
  "data_file": "orderbook_features_123072_20251231_FULL.csv",
  "total_rows": 18400,
  "checks": {
    "timestamp_continuity": {
      "status": "PASS",
      "expected_interval_ms": 1000,
      "actual_mean_interval_ms": 1002.3,
      "interval_std_ms": 15.2
    },
    "missing_values": {
      "status": "PASS",
      "missing_count": 0,
      "missing_rate": 0.0
    },
    "price_validity": {
      "status": "WARNING",
      "bid_ask_violations": 8,
      "violation_rate": 0.043
    },
    "label_distribution": {
      "status": "PASS",
      "label_-1": 1250,
      "label_0": 15800,
      "label_1": 1350,
      "label_-1_pct": 6.79,
      "label_0_pct": 85.87,
      "label_1_pct": 7.34
    }
  },
  "overall_status": "PASS_WITH_WARNINGS",
  "warnings": [
    "Price validity check: 8 violations of bid < ask constraint (0.043%)"
  ],
  "errors": []
}
```

#### 3.5.4 验证流程

1. 加载导出的CSV文件
2. 依次执行所有验证项
3. 记录每个验证项的结果
4. 汇总生成验证报告
5. 如果存在ERROR级别问题，终止流程并提示用户
6. 如果仅存在WARNING，输出警告信息但继续执行

## 4. 实现要点

### 4.1 与现有代码的集成

**复用现有组件**：
- DatabaseConnection、DataLoader：数据库访问
- OrderBook、SnapshotManager：订单簿重构
- order_events机制：事件统计的数据来源
- Order对象的seq_no字段：判断订单创建顺序

**新增模块组织结构**:

所有新增模块集中放在一个文件夹内,建议路径:`order_book/enhanced/`

```
order_book/enhanced/
├── __init__.py
├── orderbook_manager.py     # 订单簿重构管理器
├── time_sampler.py          # 时间采样器
├── enhanced_extractor.py    # 增强特征提取器
├── trend_labeler.py         # 三分类标签生成器
├── time_series_exporter.py  # 时序数据导出器
├── data_validator.py        # 数据完整性验证器
└── train_enhanced.py        # 主执行脚本
```

### 4.2 配置文件扩展

在train_config.json中新增配置项:

```
配置项示例:
{
  "symbol": "123072",
  "train_dates": ["2025-12-31"],
  "data_params": {
    "start_time": "09:00:00:000",
    "end_time": "15:00:00:000",
    "order_book_depth": 10
  },
  "time_period_filter": {
    "enabled": true,
    "mode": "custom",
    "custom_start_time": "09:45:00:000",
    "custom_end_time": "14:55:00:000",
    "preset_period": null
  },
  "enhanced_feature_params": {
    "enabled": true,
    "sampling_interval_ms": 1000,
    "event_window_ms": 1000,
    "orderbook_depth": 10
  },
  "trend_label_params": {
    "enabled": true,
    "future_window_ms": 1000,
    "price_threshold": 1.002
  },
  "validation": {
    "enabled": true,
    "output_report": true
  },
  "output_dir": "./output",
  "save_metadata": true
}
```

**配置项说明**:
- data_params.start_time/end_time: 订单簿重构的时间范围(完整重构一天),格式: "HH:MM:SS:mmm"
- time_period_filter.mode: 筛选模式
  - "custom": 使用自定义时间范围
  - "preset": 使用预设时间段
- time_period_filter.custom_start_time: 自定义筛选起始时间,格式: "HH:MM:SS:mmm" (如 "09:45:00:000")
- time_period_filter.custom_end_time: 自定义筛选结束时间,格式: "HH:MM:SS:mmm" (如 "14:55:00:000")
- time_period_filter.preset_period: 预设时间段('UP'上午, 'DOWN'下午, 'FULL'全天)
- sampling_interval_ms: 采样间隔(毫秒)
- event_window_ms: 事件统计窗口(毫秒),建议与采样间隔一致
- trend_label_params.enabled: 是否启用三分类标签生成
- future_window_ms: 标签预测窗口(毫秒)
- price_threshold: 价格涨跌阈值(1.002表示0.2%)

**时间格式说明**:
- 标准格式: "HH:MM:SS:mmm"
  - HH: 小时(00-23)
  - MM: 分钟(00-59)
  - SS: 秒(00-59)
  - mmm: 毫秒(000-999)
- 示例: "09:45:00:000" 表示上午10:45分00秒000毫秒
- 示例: "14:55:00:000" 表示下午14:55分00秒000毫秒
```

### 4.3 执行流程设计

**主流程(train_enhanced.py)**:

```
执行步骤序列:

1. 加载配置
   - 读取train_config.json中的所有配置项
   - 读取db_config.json数据库配置

2. 连接数据库
   - 创建DatabaseConnection和DataLoader实例

3. 完整重构订单簿(一天的数据)
   - 调用DataLoader加载order和trans表数据
   - 使用OrderBook.update_from_tick逐tick重构订单簿
   - 保存所有tick的快照(包含时间戳、订单簿状态、order_events)
   - 构建全局事件流: [(timestamp, event_dict), ...]
   - 构建订单价格映射表: {order_id: price}

4. 时间段筛选
   - 使用OrderBookManager的筛选方法
   - 根据time_period_filter配置选择筛选模式:
     - mode="custom": 使用custom_start_time和custom_end_time精确筛选
       (如 "09:45:00:000" 到 "14:55:00:000")
     - mode="preset": 使用preset_period选择预设时段(UP/DOWN/FULL)
   - 获得筛选后的快照子集

5. 时间间隔采样
   - 使用TimeSampler对筛选后的快照序列按interval_ms采样
   - 获得采样后的快照序列和索引列表

6. 增强特征提取
   - 使用EnhancedFeatureExtractor提取48个特征
   - 订单簿深度特征: 直接从采样快照提取
   - 事件统计特征: 从全局事件流中统计时间窗口内的事件

7. 三分类标签生成
   - 使用TrendLabelGenerator生成标签
   - 对每个采样点,从全部快照中查找未来窗口的bid价格
   - 计算标签值(-1, 0, 1)

8. 时序数据导出
   - 使用TimeSeriesExporter导出CSV文件
   - 包含时间戳、标签、48个特征
   - 文件命名反映筛选的时间范围:
     - 自定义范围: orderbook_features_{symbol}_{date}_{start}_{end}.csv
       (如 orderbook_features_123072_20251231_094500_145500.csv)
     - 预设时段: orderbook_features_{symbol}_{date}_{period}.csv
       (如 orderbook_features_123072_20251231_FULL.csv)

9. 数据完整性验证
   - 使用DataValidator验证导出的CSV文件
   - 生成验证报告validation_report.json
   - 输出统计信息到控制台
```

**关键流程要点**:

1. **先完整后筛选**: 先生成一天的完整订单簿,再按需要筛选时间段
2. **事件流依赖全部数据**: 全局事件流基于全部快照构建,不受筛选影响
3. **采样在筛选之后**: 对筛选后的快照序列进行采样,减少计算量
4. **标签使用全部数据**: 标签生成需要查看未来窗口,使用全部快照数据

**与现有train.py的关系**:

- train_enhanced.py为独立脚本,不影响现有train.py
- 可通过配置文件中的enabled字段选择使用哪种特征提取方式
- 两种方式可以并行运行,分别生成不同格式的训练数据

### 4.4 性能优化考虑

**事件统计优化**：
- 预计算：在订单簿重构阶段，为每个快照预先聚合过去N毫秒的事件统计
- 滑动窗口：使用双端队列维护时间窗口内的事件
- 避免重复遍历：一次遍历计算所有采样点的事件统计

**内存管理**：
- 对于长时间序列，考虑分批处理（按日期或按交易时段）
- 及时释放不再需要的原始快照数据
- 使用numpy数组而非列表，减少内存占用

**并行处理**：
- 特征提取和标签生成可并行执行
- 多日期数据可并行处理

### 4.5 数据库依赖

**order表字段依赖**：
- SecurityID, TradeDate, OrderTime（时间戳）
- OrderType（区分委托类型）
- Side（买卖方向）
- Price, Volume, OrderNO

**trans表字段依赖**：
- SecurityID, TradeDate, TradeTime（时间戳）
- ExecType（区分成交和撤单）
- TradePrice, TradeVolume
- BuyNo, SellNo（订单号）

**order_events结构依赖**：

OrderBook.order_events包含三种事件类型，每种类型的字段结构如下：

**添加订单事件**（来自order表OrderType=2）：
- event_type: 'add'
- timestamp: datetime对象
- side: 'buy' 或 'sell'
- order_id: 订单号
- price: 委托价格
- volume: 委托数量

**撤单事件**（来自order表OrderType=0）：
- event_type: 'cancel'
- timestamp: datetime对象
- side: 'buy' 或 'sell'
- order_id: 被撤订单号
- price: 原订单价格
- volume: 撤单数量

**撤单事件**（来自trans表ExecType='2'或TradePrice=0）：
- event_type: 'cancel'
- timestamp: datetime对象
- side: 'buy' 或 'sell'
- buy_order_id 或 sell_order_id: 被撤订单号
- cancel_volume: 撤单数量
- 注意：此类撤单事件缺少price字段，需要通过订单号查找

**成交事件**（来自trans表ExecType='1'且TradePrice>0）：
- event_type: 'trade'
- timestamp: datetime对象
- buy_order_id: 买方订单号
- sell_order_id: 卖方订单号
- trade_price: 成交价格
- trade_volume: 成交数量

## 5. 边界情况处理

### 5.1 数据稀疏情况

- **订单簿深度不足10档**：剩余档位填充0
- **某些采样点无成交或撤单**：事件统计特征填充0
- **首个采样点无历史事件**：事件统计特征填充0

### 5.2 时间边界

- **开盘初期**：前N毫秒的采样点，历史事件窗口不足，使用实际可用窗口
- **收盘附近**：未来窗口不足N毫秒，使用剩余所有数据计算标签
- **交易暂停时段**：11:30-13:00无数据，分时段导出时自动跳过

### 5.3 异常数据

- **价格为0或异常值**：记录警告，不参与统计计算
- **订单簿为空**：跳过该采样点，记录警告
- **时间戳乱序**：排序后再处理，记录警告

## 6. 输出示例

### 6.1 CSV文件示例

```
示例数据行（部分列）：
timestamp,label,bid_price_1,bid_price_2,...,ask_price_1,ask_price_2,...,active_buy_volume,...
2025-12-31 09:30:00.000000,0,126.611,126.610,...,126.800,126.826,...,15000,...
2025-12-31 09:30:01.000000,1,126.615,126.611,...,126.805,126.828,...,22000,...
2025-12-31 09:30:02.000000,0,126.612,126.610,...,126.802,126.826,...,8000,...
```

### 6.2 验证报告示例

参见第3.5.3节的验证报告结构。

### 6.3 统计信息输出

控制台输出统计信息：

```
统计信息示例：
========================================
特征提取与标签生成完成
========================================
数据文件：orderbook_features_123072_20251231_FULL.csv
总行数：18400
采样间隔：1000 毫秒
特征数量：48
标签分布：
  标签 -1：1250 (6.79%)
  标签  0：15800 (85.87%)
  标签  1：1350 (7.34%)
  
特征统计：
  bid_price_1 均值：126.523
  ask_price_1 均值：126.815
  平均买卖价差：0.292
  active_buy_volume 均值：12350.5
  active_sell_volume 均值：11980.3
  
数据完整性验证：通过（2个警告）
详细验证报告：./output/validation_report.json
========================================
```

## 7. 测试验证策略

### 7.1 单元测试

- TimeSampler：测试不同采样间隔下的采样结果
- EnhancedFeatureExtractor：测试特征计算正确性
- TrendLabelGenerator：测试标签生成逻辑
- DataValidator：测试各项验证规则

### 7.2 集成测试

- 使用已知订单簿数据（如123072, 2025-12-31），验证完整流程
- 对比人工计算的特征值与程序输出
- 验证标签分布合理性

### 7.3 性能测试

- 测试处理100万条tick数据的耗时和内存占用
- 测试不同采样间隔对性能的影响

### 7.4 数据质量测试

- 运行DataValidator，确保所有检查项通过
- 人工抽查若干采样点，验证特征计算准确性
- 验证时间戳连续性和标签合理性

## 8. 配置参数说明

| 参数名 | 默认值 | 说明 | 调整建议 |
|--------|--------|------|----------|
| sampling.interval_ms | 1000 | 采样间隔（毫秒） | 根据数据频率调整，建议500-5000 |
| enhanced_features.orderbook_depth | 10 | 订单簿深度档位 | 固定10档 |
| enhanced_features.event_window_ms | 1000 | 事件统计窗口（毫秒） | 建议与采样间隔一致 |
| trend_label.future_window_ms | 1000 | 标签预测窗口（毫秒） | 建议与采样间隔一致 |
| trend_label.price_threshold | 1.01 | 价格涨跌阈值（倍数） | 根据波动率调整，1.005-1.02 |

## 9. 依赖关系

### 9.1 代码依赖

- Python >= 3.7
- numpy：数组计算
- pandas：DataFrame操作
- psycopg2：数据库连接
- logging：日志记录
- datetime：时间处理

### 9.2 数据依赖

- PostgreSQL数据库中的order表和trans表
- 数据需包含完整的时间戳、价格、数量信息

### 9.3 模块依赖

```mermaid
graph LR
    A[train_enhanced.py] --> B[OrderBookManager]
    A --> C[TimeSampler]
    A --> D[EnhancedFeatureExtractor]
    A --> E[TrendLabelGenerator]
    A --> F[TimeSeriesExporter]
    A --> G[DataValidator]
    A --> H[DatabaseConnection]
    A --> I[OrderBook]
    
    B --> I
    B --> H
    C --> B
    D --> I
    D --> C
    E --> I
    E --> C
    F --> D
    F --> E
    G --> F
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style B fill:#9f9,stroke:#333
    style H fill:#bbf,stroke:#333
    style I fill:#bbf,stroke:#333
```

**模块导入示例**:

```
在train_enhanced.py中的导入语句:

from order_book.data.database import DatabaseConnection, DataLoader
from order_book.orderbook.orderbook import OrderBook, SnapshotManager
from order_book.enhanced.orderbook_manager import OrderBookManager
from order_book.enhanced.time_sampler import TimeSampler
from order_book.enhanced.enhanced_extractor import EnhancedFeatureExtractor
from order_book.enhanced.trend_labeler import TrendLabelGenerator
from order_book.enhanced.time_series_exporter import TimeSeriesExporter
from order_book.enhanced.data_validator import DataValidator
```

