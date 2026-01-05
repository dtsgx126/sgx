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

### 3.1 订单簿重构管理器（OrderBookManager）

#### 3.1.1 功能描述

负责管理订单簿重构的完整流程，生成一天内所有tick的订单簿快照，并支持按时间段筛选快照子集。

#### 3.1.2 功能设计

**完整重构功能**

职责：
- 从数据库加载一天的order表和trans表数据
- 使用OrderBook.update_from_tick逐tick重构订单簿
- 保存所有tick的快照（包含时间戳、订单簿状态、order_events）
- 构建全局事件流供后续特征提取使用

处理流程：
1. 初始化OrderBook实例
2. 加载order和trans数据并按时间戳合并
3. 逐tick调用OrderBook.update_from_tick
4. 每次更新后获取快照并保存
5. 收集所有快照的order_events构建全局事件流
6. 构建订单价格映射表（order_id -> price）

**时间段筛选功能**

筛选方式支持：
- **自定义时间范围**：指定精确的start_time和end_time
- **预设时段**（可选）：UP（上午）、DOWN（下午）、FULL（全天）

时间格式：
- 标准格式：HH:MM:SS:mmm（毫秒精度）
- 示例：09:45:00:000 表示上午9点45分00秒000毫秒

筛选逻辑：
- 筛选条件：start_time <= snapshot.timestamp < end_time
- 左闭右开区间，确保时间段不重叠

#### 3.1.3 输入输出

**初始化参数**

| 参数名 | 类型 | 说明 | 默认值 |
|--------|------|------|--------|
| db_config | dict | 数据库连接配置 | 必填 |
| symbol | str | 证券代码 | 必填 |
| trade_date | date | 交易日期 | 必填 |
| start_time | str | 重构起始时间 | "09:00:00:000" |
| end_time | str | 重构结束时间 | "15:00:00:000" |
| snapshot_depth | int | 订单簿深度档位 | 10 |

**输出数据结构**

all_snapshots列表，每个快照包含：
- timestamp：快照时间戳（datetime对象）
- bid_prices：买盘价格列表（降序）
- ask_prices：卖盘价格列表（升序）
- bid_volumes：买盘挂单量列表
- ask_volumes：卖盘挂单量列表
- order_events：该tick的事件列表

global_event_stream结构：
- 列表元素：(timestamp, event_dict)
- 按时间戳排序
- 事件类型包括：add、cancel、trade

order_price_map结构：
- 字典映射：{order_id: price}
- 用于撤单事件的价格查找

**筛选方法**

filter_by_time_range方法：
- 参数：start_time（str，格式"HH:MM:SS:mmm"）、end_time（str，格式"HH:MM:SS:mmm"）
- 返回：筛选后的快照列表
- 逻辑：start_time <= snapshot.timestamp < end_time

filter_by_period方法（可选）：
- 参数：period（str，取值'UP'/'DOWN'/'FULL'）
- 预设时段定义：
  - UP：09:00:00:000 ~ 11:30:00:000
  - DOWN：13:00:00:000 ~ 15:00:00:000
  - FULL：09:00:00:000 ~ 15:00:00:000

#### 3.1.4 实现要点

**快照存储结构**

每个快照采用字典结构，字段说明：

| 字段名 | 类型 | 说明 |
|--------|------|------|
| timestamp | datetime | 快照时间戳 |
| bid_prices | list[float] | 买盘价格列表（降序） |
| ask_prices | list[float] | 卖盘价格列表（升序） |
| bid_volumes | list[int] | 买盘挂单量列表 |
| ask_volumes | list[int] | 卖盘挂单量列表 |
| order_events | list[dict] | 该tick的事件列表 |

**全局事件流构建**

目的：为后续特征提取提供高效的事件查询能力

构建方法：
- 在重构过程中，每次OrderBook.update_from_tick后获取order_events
- 将事件附加时间戳后添加到全局事件流
- 按时间戳排序，便于后续滑动窗口统计
- 同时从add事件提取order_id -> price映射，用于撤单价格查找

数据结构：
```
global_event_stream: [(timestamp1, event_dict1), (timestamp2, event_dict2), ...]
按时间戳升序排列
```

**订单价格映射表**

目的：支持trans表撤单事件的价格查找

构建方法：
- 遍历全局事件流中的add类型事件
- 提取event['order_id']和event['price']
- 存入字典：order_price_map[order_id] = price

使用场景：
- trans表的撤单事件（ExecType='2'）缺少price字段
- 通过order_id从映射表查找原始委托价格
- 用于计算cancel_buy_amount和cancel_sell_amount

**内存管理策略**

考虑因素：
- 一天的数据量一般在可控范围内（数十万到数百万tick）
- 快照存储使用紧凑的数据结构（numpy数组优于列表）
- 对于超大数据集，可考虑生成器模式按需生成快照

优化建议：
- 使用numpy数组存储价格和挂单量，减少内存占用
- 快照列表可选择性压缩存储
- 及时释放不再需要的原始tick数据

### 3.2 时间采样器（TimeSampler）

#### 3.2.1 功能描述

负责从筛选后的订单簿快照序列中，按固定时间间隔进行采样，获取用于特征提取的快照子集。采样目的是降低数据密度，使得模型训练更高效。

#### 3.2.2 采样策略

**采样方式**

基于快照时间戳的固定间隔采样：
- 采样间隔：N毫秒（可配置，默认1000毫秒）
- 时间基准：以筛选后快照列表中第一个快照的时间戳作为起始时间t0
- 采样时刻计算：t_k = t0 + k × N（k=0,1,2,...）
- 快照选择规则：选择时间戳最接近采样时刻且不超过该时刻的快照

**采样算法**

输入：sorted_snapshots（按时间戳升序排列）、interval_ms
输出：sampled_snapshots、sample_indices

伪代码逻辑：
```
t0 = sorted_snapshots[0].timestamp
k = 0
current_index = 0

while current_index < len(sorted_snapshots):
    target_time = t0 + k × interval_ms
    
    # 查找最接近且不超过target_time的快照
    best_snapshot = None
    best_index = -1
    
    for i from current_index to len(sorted_snapshots):
        if sorted_snapshots[i].timestamp <= target_time:
            best_snapshot = sorted_snapshots[i]
            best_index = i
        else:
            break
    
    if best_snapshot is not None:
        sampled_snapshots.append(best_snapshot)
        sample_indices.append(best_index)
        current_index = best_index + 1
    
    k += 1
```

#### 3.2.3 输入输出

**输入参数**

| 参数名 | 类型 | 说明 | 默认值 |
|--------|------|------|--------|
| snapshots | list[dict] | 筛选后的订单簿快照列表 | 必填 |
| interval_ms | int | 采样间隔（毫秒） | 1000 |

每个快照必须包含timestamp字段（datetime类型）

**输出结果**

| 返回值 | 类型 | 说明 |
|--------|------|------|
| sampled_snapshots | list[dict] | 采样后的快照列表 |
| sample_indices | list[int] | 采样快照在原序列中的索引列表 |

#### 3.2.4 边界处理

**起始边界**
- 如果第一个采样时刻之前没有快照，自动以第一个快照作为起点

**结束边界**
- 如果最后一个采样点之后剩余时间不足一个间隔，不进行采样
- 确保每个采样点都有完整的未来窗口用于标签生成

**时间戳缺失**
- 如果某个快照的timestamp为None，记录警告并跳过该快照

**间隔过小**
- 如果interval_ms小于实际tick间隔，可能导致重复采样
- 建议interval_ms >= 平均tick间隔的10倍

### 3.3 增强特征提取器（EnhancedFeatureExtractor）

#### 3.3.1 功能描述

从采样后的订单簿快照中提取多维特征，特征分为两大类：
- 订单簿深度特征：订单簿当前状态的价格和挂单量
- 事件统计特征：过去时间窗口内的主动交易和撤单统计

#### 3.3.2 特征定义

**特征分组表**

| 特征组 | 特征项 | 数量 | 说明 |
|--------|--------|------|------|
| 买盘价格 | bid_price_1 ~ bid_price_10 | 10 | 买盘10档价格（降序） |
| 卖盘价格 | ask_price_1 ~ ask_price_10 | 10 | 卖盘10档价格（升序） |
| 买盘挂单量 | bid_volume_1 ~ bid_volume_10 | 10 | 买盘10档挂单量 |
| 卖盘挂单量 | ask_volume_1 ~ ask_volume_10 | 10 | 卖盘10档挂单量 |
| 主动买单量 | active_buy_volume | 1 | 前N毫秒内主动买单总量 |
| 主动买单额 | active_buy_amount | 1 | 主动买单量×价格 |
| 主动卖单量 | active_sell_volume | 1 | 前N毫秒内主动卖单总量 |
| 主动卖单额 | active_sell_amount | 1 | 主动卖单量×价格 |
| 撤买单量 | cancel_buy_volume | 1 | 前N毫秒内撤买单总量 |
| 撤买单额 | cancel_buy_amount | 1 | 撤买单量×价格 |
| 撤卖单量 | cancel_sell_volume | 1 | 前N毫秒内撤卖单总量 |
| 撤卖单额 | cancel_sell_amount | 1 | 撤卖单量×价格 |

**总计**：40（深度）+ 8（事件统计）= 48个特征

#### 3.3.3 订单簿深度特征提取

**提取方法**

直接从采样快照中提取：
- 买盘价格：snapshot['bid_prices']，取前10档
- 卖盘价格：snapshot['ask_prices']，取前10档
- 买盘挂单量：snapshot['bid_volumes']，取前10档
- 卖盘挂单量：snapshot['ask_volumes']，取前10档

**缺失值处理规则**

| 情况 | 处理方式 |
|------|----------|
| 某档位不存在 | 价格填充0，挂单量填充0 |
| 买盘或卖盘为空 | 所有档位填充0 |
| 深度不足10档 | 剩余档位填充0 |

**数据验证**

提取后进行合理性检查：
- bid_price_1 <= bid_price_2 <= ... <= bid_price_10（买盘价格降序）
- ask_price_1 <= ask_price_2 <= ... <= ask_price_10（卖盘价格升序）
- bid_price_1 < ask_price_1（买卖价差为正）
- 所有挂单量 >= 0

#### 3.3.4 事件统计特征提取

**数据来源**

基于订单簿的order_events字段进行统计，统计窗口为当前时刻前N毫秒（与采样间隔一致）。

**order_events数据结构**

OrderBook在update_from_tick方法中记录三种类型的事件：

**事件类型1：添加订单事件**

来源：order表中OrderType=2（限价委托）

字段结构：
| 字段名 | 类型 | 说明 |
|--------|------|------|
| event_type | str | 固定为'add' |
| timestamp | datetime | 事件时间戳 |
| side | str | 'buy'或'sell' |
| order_id | int | 订单号 |
| price | float | 委托价格 |
| volume | int | 委托数量 |

**事件类型2：撤单事件（来自order表）**

来源：order表中OrderType=0（撤单委托）

字段结构：
| 字段名 | 类型 | 说明 |
|--------|------|------|
| event_type | str | 固定为'cancel' |
| timestamp | datetime | 事件时间戳 |
| side | str | 'buy'或'sell' |
| order_id | int | 被撤订单号 |
| price | float | 原订单价格 |
| volume | int | 撤单数量 |

**事件类型3：撤单事件（来自trans表）**

来源：trans表中ExecType='2'或TradePrice=0（撤单成交）

字段结构：
| 字段名 | 类型 | 说明 |
|--------|------|------|
| event_type | str | 固定为'cancel' |
| timestamp | datetime | 事件时间戳 |
| side | str | 'buy'或'sell' |
| buy_order_id或sell_order_id | int | 被撤订单号 |
| cancel_volume | int | 撤单数量 |

注意：此类撤单事件缺少price字段，需要通过order_id从order_price_map查找

**事件类型4：成交事件**

来源：trans表中ExecType='1'且TradePrice>0（正常成交）

字段结构：
| 字段名 | 类型 | 说明 |
|--------|------|------|
| event_type | str | 固定为'trade' |
| timestamp | datetime | 事件时间戳 |
| buy_order_id | int | 买方订单号 |
| sell_order_id | int | 卖方订单号 |
| trade_price | float | 成交价格 |
| trade_volume | int | 成交数量 |

#### 3.3.5 主动交易统计

**主动买单统计**

判断依据：
- 从时间窗口内筛选event_type='trade'的成交事件
- 通过比较buy_order_id和sell_order_id判断主动方
- 订单号大的一方为主动方（后到订单主动吃单）
- 如果buy_order_id > sell_order_id，则为主动买入

统计计算：
```
对时间窗口[t-N, t]内的所有trade事件：
  if buy_order_id > sell_order_id:
    active_buy_volume += trade_volume
    active_buy_amount += trade_price × trade_volume
```

**主动卖单统计**

判断依据：
- 如果sell_order_id > buy_order_id，则为主动卖出

统计计算：
```
对时间窗口[t-N, t]内的所有trade事件：
  if sell_order_id > buy_order_id:
    active_sell_volume += trade_volume
    active_sell_amount += trade_price × trade_volume
```

**主动方向判断的合理性**

理论基础：
- 订单簿采用价格-时间优先原则
- 后到的订单号更大
- 主动方为后到订单，吃掉已在订单簿中的订单
- 因此订单号大小直接反映主动方向

#### 3.3.6 撤单统计

**撤买单统计**

数据来源：
- event_type='cancel'且side='buy'的事件

处理逻辑：
```
对时间窗口[t-N, t]内的cancel事件：
  if event['side'] == 'buy':
    # 情况1：来自order表的撤单，包含price和volume字段
    if 'price' in event and 'volume' in event:
      cancel_buy_volume += event['volume']
      cancel_buy_amount += event['price'] × event['volume']
    
    # 情况2：来自trans表的撤单，包含cancel_volume但缺少price
    elif 'cancel_volume' in event:
      order_id = event.get('buy_order_id')
      cancel_buy_volume += event['cancel_volume']
      if order_id in order_price_map:
        price = order_price_map[order_id]
        cancel_buy_amount += price × event['cancel_volume']
```

**撤卖单统计**

数据来源：
- event_type='cancel'且side='sell'的事件

处理逻辑：
```
对时间窗口[t-N, t]内的cancel事件：
  if event['side'] == 'sell':
    # 情况1：来自order表的撤单
    if 'price' in event and 'volume' in event:
      cancel_sell_volume += event['volume']
      cancel_sell_amount += event['price'] × event['volume']
    
    # 情况2：来自trans表的撤单
    elif 'cancel_volume' in event:
      order_id = event.get('sell_order_id')
      cancel_sell_volume += event['cancel_volume']
      if order_id in order_price_map:
        price = order_price_map[order_id]
        cancel_sell_amount += price × event['cancel_volume']
```

#### 3.3.7 事件统计实现细节

**时间窗口计算**

对于当前采样时刻t，统计窗口为[t - N毫秒, t]

重要考虑：
- orderbook.py在每次update_from_tick时会清空order_events（第332行）
- 每个快照的order_events仅包含该tick的事件
- 因此需要使用全局事件流，而非单个快照的order_events

**累积统计方式（推荐）：预聚合事件流**

方法描述：
- 在订单簿重构阶段，将所有快照的order_events合并为全局事件流
- 事件流结构：[(timestamp, event_dict), ...]，按时间戳排序
- 使用滑动窗口算法，对每个采样点快速筛选窗口内的事件

算法伪代码：
```
event_index = 0  # 窗口起始位置

for each sampled_snapshot at time t:
    window_start = t - N毫秒
    window_end = t
    
    # 移动窗口起始位置
    while event_index < len(global_event_stream) and 
          global_event_stream[event_index].timestamp < window_start:
        event_index += 1
    
    # 收集窗口内的事件
    window_events = []
    i = event_index
    while i < len(global_event_stream) and 
          global_event_stream[i].timestamp <= window_end:
        window_events.append(global_event_stream[i])
        i += 1
    
    # 统计特征
    features = compute_event_features(window_events, order_price_map)
```

时间复杂度：O(n+m)，其中n为采样点数，m为事件总数

**备选方式：遍历原始快照序列**

方法描述：
- 保留所有原始快照（未采样的完整序列）
- 对每个采样点t，遍历所有原始快照
- 筛选timestamp在[t - N毫秒, t]范围内的快照
- 从这些快照的order_events中提取事件并统计

时间复杂度：O(n×m)，性能较差，不推荐

#### 3.3.8 输入输出

**输入参数**

| 参数名 | 类型 | 说明 |
|--------|------|------|
| sampled_snapshots | list[dict] | 采样后的快照列表 |
| global_event_stream | list[tuple] | 全局事件流 |
| order_price_map | dict | 订单价格映射表 |
| event_window_ms | int | 事件统计窗口（毫秒） |

**输出结果**

features_matrix：numpy数组，形状为(N, 48)
- N为采样点数量
- 每行包含48个特征值
- 特征顺序严格按照第3.3.2节定义的顺序

### 3.4 三分类标签生成器（TrendLabelGenerator）

#### 3.4.1 功能描述

为每个采样时刻生成标签，标签反映未来N毫秒内的价格趋势。标签用于监督学习，预测未来价格走势。

#### 3.4.2 标签定义

**标签计算规则**

对于当前时刻t的快照，标签计算步骤：

1. 获取current_bid：当前时刻的bid_price_1（买一价）
2. 获取future_min_bid：未来N毫秒内所有快照的bid_price_1的最小值
3. 根据阈值规则确定标签值

**标签规则表**

| 条件 | 标签值 | 含义 | 交易信号 |
|------|--------|------|----------|
| future_min_bid > threshold × current_bid | 1 | 上涨 | 未来价格显著上升 |
| current_bid > threshold × future_min_bid | -1 | 下跌 | 未来价格显著下降 |
| 其他情况 | 0 | 震荡 | 价格变化不显著 |

threshold默认值：1.002（即0.2%的价格变化）

**标签语义解释**

- 标签=1：未来价格会上涨超过阈值，适合做多
- 标签=-1：未来价格会下跌超过阈值，适合做空
- 标签=0：未来价格波动在阈值范围内，不适合交易

#### 3.4.3 未来窗口确定

**窗口参数**

| 参数名 | 说明 | 默认值 |
|--------|------|--------|
| future_window_ms | 未来窗口长度（毫秒） | 1000 |

**窗口范围**

对于采样时刻t：
- 窗口起始：t（当前时刻）
- 窗口结束：t + N毫秒
- 快照筛选：从所有原始快照中筛选timestamp在[t, t+N]范围内的快照

**边界处理**

| 情况 | 处理方式 |
|------|----------|
| 最后几个采样点 | 未来窗口不足N毫秒 |
| 处理策略 | 使用剩余所有快照计算标签 |
| 无未来数据 | 跳过该采样点，不生成标签 |

#### 3.4.4 涨跌阈值设置

**阈值参数**

| 参数名 | 默认值 | 说明 | 调整建议 |
|--------|--------|------|----------|
| price_threshold | 1.002 | 价格涨跌阈值 | 0.2%的价格变化 |

**阈值调整原则**

- 高波动标的：增大阈值（如1.005 ~ 1.02），减少震荡标签
- 低波动标的：减小阈值（如1.001 ~ 1.002），增加交易信号
- 根据历史数据的价格波动率确定合适阈值
- 建议通过标签分布验证阈值合理性

#### 3.4.5 标签分布验证

**统计指标**

生成标签后，统计以下分布：

| 标签值 | 统计项 | 合理范围 |
|--------|--------|----------|
| -1 | 下跌样本占比 | 5% ~ 35% |
| 0 | 震荡样本占比 | 40% ~ 80% |
| 1 | 上涨样本占比 | 5% ~ 35% |

**预警规则**

| 条件 | 预警级别 | 建议操作 |
|------|----------|----------|
| 某类标签占比 < 5% | WARNING | 增大采样间隔或调整阈值 |
| 某类标签占比 > 90% | ERROR | 检查数据质量或调整阈值 |
| 上涨和下跌占比相差 > 3倍 | INFO | 数据可能存在单边趋势 |

#### 3.4.6 输入输出

**输入参数**

| 参数名 | 类型 | 说明 |
|--------|------|------|
| sampled_snapshots | list[dict] | 采样后的快照列表 |
| all_snapshots | list[dict] | 全部原始快照 |
| future_window_ms | int | 未来窗口长度（毫秒） |
| price_threshold | float | 价格涨跌阈值 |

**输出结果**

labels：numpy数组，形状为(N,)
- N为采样点数量
- 每个元素为-1、0或1
- 与features_matrix的行数一致

label_distribution：字典，包含标签分布统计
```
{
  "-1": count_down,
  "0": count_neutral,
  "1": count_up,
  "total": N
}
```

### 3.5 时序数据导出器（TimeSeriesExporter）

#### 3.5.1 功能描述

将采样快照、特征矩阵、标签向量组装成DataFrame，导出为CSV文件，并生成元数据文件。

#### 3.5.2 CSV文件结构

**列定义顺序表**

| 列索引 | 列名 | 数据类型 | 说明 |
|--------|------|----------|------|
| 0 | timestamp | str | 时间戳（ISO格式） |
| 1 | label | int | 标签值（-1, 0, 1） |
| 2-11 | bid_price_1 ~ bid_price_10 | float | 买盘10档价格 |
| 12-21 | ask_price_1 ~ ask_price_10 | float | 卖盘10档价格 |
| 22-31 | bid_volume_1 ~ bid_volume_10 | int | 买盘10档挂单量 |
| 32-41 | ask_volume_1 ~ ask_volume_10 | int | 卖盘10档挂单量 |
| 42 | active_buy_volume | int | 主动买单量 |
| 43 | active_buy_amount | float | 主动买单成交额 |
| 44 | active_sell_volume | int | 主动卖单量 |
| 45 | active_sell_amount | float | 主动卖单成交额 |
| 46 | cancel_buy_volume | int | 撤买单总量 |
| 47 | cancel_buy_amount | float | 撤买单价值 |
| 48 | cancel_sell_volume | int | 撤卖单总量 |
| 49 | cancel_sell_amount | float | 撤卖单价值 |

**总列数**：50列（1个时间戳 + 1个标签 + 48个特征）

#### 3.5.3 时间戳格式

**格式规范**

| 项目 | 说明 |
|------|------|
| 格式标准 | ISO 8601 |
| 格式样例 | YYYY-MM-DD HH:MM:SS.fff |
| 时区处理 | 保持数据库原始时区 |
| 精度 | 毫秒级（3位小数） |

示例：2025-12-31 09:30:00.123

#### 3.5.4 文件命名规范

**命名模式**

自定义时间范围：
```
orderbook_features_{symbol}_{date}_{start}_{end}.csv
```

其中：
- symbol：证券代码
- date：交易日期（YYYYMMDD格式）
- start：起始时间（HHMMSSmmm格式，如094500000表示09:45:00:000）
- end：结束时间（HHMMSSmmm格式，如145500000表示14:55:00:000）

**命名示例**

| 场景 | 文件名 |
|------|--------|
| 自定义时间段 | orderbook_features_123072_20251231_094500000_145500000.csv |
| 上午时段 | orderbook_features_123072_20251231_090000000_113000000.csv |
| 下午时段 | orderbook_features_123072_20251231_130000000_150000000.csv |
| 全天 | orderbook_features_123072_20251231_090000000_150000000.csv |

#### 3.5.5 分时段导出

**预设时段定义**

| 时段代码 | 时段名称 | 时间范围 |
|----------|----------|----------|
| UP | 上午时段 | 09:00:00:000 ~ 11:30:00:000 |
| DOWN | 下午时段 | 13:00:00:000 ~ 15:00:00:000 |
| FULL | 全天 | 09:00:00:000 ~ 15:00:00:000 |

**导出模式**

支持以下导出模式：
- 单时段导出：仅导出指定时段的数据
- 多时段导出：一次生成多个时段的CSV文件
- 自定义范围导出：根据配置文件指定的时间范围导出

#### 3.5.6 元数据记录

**元数据文件**

文件路径：output/metadata.json

**元数据结构**

```
{
  "symbol": "123072",
  "dates": ["2025-12-31"],
  "sampling_interval_ms": 1000,
  "feature_count": 48,
  "total_columns": 50,
  "label_threshold": 1.002,
  "event_window_ms": 1000,
  "future_window_ms": 1000,
  "label_distribution": {
    "2025-12-31_FULL": {
      "-1": 1250,
      "0": 15800,
      "1": 1350,
      "-1_pct": 6.79,
      "0_pct": 85.87,
      "1_pct": 7.34
    }
  },
  "feature_columns": {
    "orderbook_depth": [
      "bid_price_1", ..., "bid_price_10",
      "ask_price_1", ..., "ask_price_10",
      "bid_volume_1", ..., "bid_volume_10",
      "ask_volume_1", ..., "ask_volume_10"
    ],
    "active_trades": [
      "active_buy_volume", "active_buy_amount",
      "active_sell_volume", "active_sell_amount"
    ],
    "cancellations": [
      "cancel_buy_volume", "cancel_buy_amount",
      "cancel_sell_volume", "cancel_sell_amount"
    ]
  },
  "generation_time": "2025-01-15 10:30:45",
  "data_files": [
    "orderbook_features_123072_20251231_FULL.csv"
  ]
}
```

**元数据字段说明**

| 字段名 | 类型 | 说明 |
|--------|------|------|
| symbol | str | 证券代码 |
| dates | list | 处理的交易日期列表 |
| sampling_interval_ms | int | 采样间隔（毫秒） |
| feature_count | int | 特征数量 |
| total_columns | int | CSV总列数 |
| label_threshold | float | 标签阈值 |
| event_window_ms | int | 事件统计窗口（毫秒） |
| future_window_ms | int | 未来窗口长度（毫秒） |
| label_distribution | dict | 标签分布统计 |
| feature_columns | dict | 特征列分组 |
| generation_time | str | 生成时间 |
| data_files | list | 生成的CSV文件列表 |

### 3.6 数据完整性验证器（DataValidator）

#### 3.6.1 功能描述

验证生成的特征数据是否完整、合理，检测潜在的数据质量问题，并生成详细的验证报告。

#### 3.6.2 验证项

**基础完整性检查**

| 验证项 | 检查内容 | 通过标准 | 严重级别 |
|--------|----------|----------|----------|
| 时间戳连续性 | 相邻采样点时间间隔 | 与设定采样间隔一致（允许±5%误差） | ERROR |
| 缺失值检查 | 所有列的NaN/None数量 | 缺失率 < 1% | ERROR |
| 价格合理性 | bid_price_1 < ask_price_1 | 违反比例 < 0.1% | WARNING |
| 挂单量非负性 | volume >= 0 | 所有值非负 | ERROR |
| 标签完整性 | 标签值仅为-1, 0, 1 | 100%符合 | ERROR |
| 列数检查 | CSV列数 | 等于50 | ERROR |

**数据分布检查**

| 验证项 | 检查内容 | 预警阈值 | 严重级别 |
|--------|----------|----------|----------|
| 标签分布 | 每类标签的占比 | 任一类 < 5% | WARNING |
| 零值比例 | 订单簿档位零值占比 | 零值率 > 20% | WARNING |
| 事件统计零值 | 主动交易/撤单统计为0的比例 | 零值率 > 50% | WARNING |
| 价格跳动异常 | 相邻时刻价格变化超过5% | 异常点 > 1% | WARNING |

**逻辑一致性检查**

| 验证项 | 检查内容 | 通过标准 | 严重级别 |
|--------|----------|----------|----------|
| 买卖价差 | ask_price_1 - bid_price_1 > 0 | 违反比例 < 0.1% | WARNING |
| 价格排序 | 买盘递减、卖盘递增 | 违反比例 < 0.1% | WARNING |
| 成交额一致性 | active_buy_amount > 0时active_buy_volume > 0 | 100%一致 | ERROR |
| 撤单价值一致性 | cancel_buy_amount > 0时cancel_buy_volume > 0 | 100%一致 | ERROR |

#### 3.6.3 验证报告

**报告文件**

文件路径：output/validation_report.json

**报告结构**

```
{
  "validation_time": "2025-01-15 10:35:20",
  "data_file": "orderbook_features_123072_20251231_FULL.csv",
  "total_rows": 18400,
  "total_columns": 50,
  "checks": {
    "timestamp_continuity": {
      "status": "PASS",
      "expected_interval_ms": 1000,
      "actual_mean_interval_ms": 1002.3,
      "interval_std_ms": 15.2,
      "max_deviation_pct": 3.8
    },
    "missing_values": {
      "status": "PASS",
      "missing_count": 0,
      "missing_rate": 0.0,
      "columns_with_missing": []
    },
    "price_validity": {
      "status": "WARNING",
      "bid_ask_violations": 8,
      "violation_rate": 0.043,
      "violation_indices": [125, 456, ...]
    },
    "volume_nonnegativity": {
      "status": "PASS",
      "negative_count": 0,
      "columns_checked": 20
    },
    "label_completeness": {
      "status": "PASS",
      "invalid_label_count": 0,
      "label_values": [-1, 0, 1]
    },
    "label_distribution": {
      "status": "PASS",
      "label_-1": 1250,
      "label_0": 15800,
      "label_1": 1350,
      "label_-1_pct": 6.79,
      "label_0_pct": 85.87,
      "label_1_pct": 7.34
    },
    "zero_value_ratio": {
      "status": "PASS",
      "orderbook_zero_ratio": 12.3,
      "event_zero_ratio": 35.2
    },
    "price_jump_anomaly": {
      "status": "PASS",
      "anomaly_count": 5,
      "anomaly_rate": 0.027,
      "threshold_pct": 5.0
    },
    "consistency_checks": {
      "status": "PASS",
      "bid_ask_spread": {
        "violations": 3,
        "violation_rate": 0.016
      },
      "price_ordering": {
        "violations": 0,
        "violation_rate": 0.0
      },
      "amount_volume_consistency": {
        "violations": 0,
        "violation_rate": 0.0
      }
    }
  },
  "overall_status": "PASS_WITH_WARNINGS",
  "warnings": [
    "Price validity check: 8 violations of bid < ask constraint (0.043%)",
    "Event statistics have 35.2% zero values, may indicate sparse trading"
  ],
  "errors": []
}
```

**状态码定义**

| 状态码 | 含义 | 处理建议 |
|--------|------|----------|
| PASS | 所有检查通过 | 数据质量良好，可以使用 |
| PASS_WITH_WARNINGS | 通过但有警告 | 数据可用，但需注意警告项 |
| FAIL | 存在错误 | 数据质量问题，需修正后使用 |

#### 3.6.4 验证流程

**执行步骤**

1. 加载导出的CSV文件
2. 执行基础完整性检查
3. 执行数据分布检查
4. 执行逻辑一致性检查
5. 汇总验证结果
6. 生成验证报告JSON文件
7. 输出控制台摘要

**错误处理**

| 错误级别 | 处理方式 |
|----------|----------|
| ERROR | 终止流程，提示用户修正数据生成逻辑 |
| WARNING | 继续执行，记录警告信息 |
| INFO | 仅记录信息，不影响流程 |

## 4. 实现要点

### 4.1 与现有代码的集成

**复用现有组件**

| 现有组件 | 复用方式 |
|----------|----------|
| DatabaseConnection | 直接使用进行数据库连接管理 |
| DataLoader | 使用load_order_ticks和load_trans_ticks加载数据 |
| OrderBook | 使用update_from_tick进行订单簿重构 |
| order_events机制 | 作为事件统计的数据来源 |
| Order对象 | 使用其order_id进行主动方向判断 |

**新增模块组织结构**

建议路径：order_book/enhanced/

```
order_book/enhanced/
├── __init__.py
├── orderbook_manager.py      # 订单簿重构管理器
├── time_sampler.py           # 时间采样器
├── enhanced_extractor.py     # 增强特征提取器
├── trend_labeler.py          # 三分类标签生成器
├── time_series_exporter.py   # 时序数据导出器
├── data_validator.py         # 数据完整性验证器
└── train_enhanced.py         # 主执行脚本
```

### 4.2 配置文件扩展

**配置文件路径**

order_book/config/train_config.json

**配置结构**

```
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

**配置项说明**

| 配置项 | 类型 | 说明 | 默认值 |
|--------|------|------|--------|
| symbol | str | 证券代码 | 必填 |
| train_dates | list | 训练日期列表 | 必填 |
| data_params.start_time | str | 订单簿重构起始时间 | "09:00:00:000" |
| data_params.end_time | str | 订单簿重构结束时间 | "15:00:00:000" |
| time_period_filter.enabled | bool | 是否启用时间段筛选 | true |
| time_period_filter.mode | str | 筛选模式（custom/preset） | "custom" |
| time_period_filter.custom_start_time | str | 自定义起始时间 | null |
| time_period_filter.custom_end_time | str | 自定义结束时间 | null |
| time_period_filter.preset_period | str | 预设时段（UP/DOWN/FULL） | null |
| enhanced_feature_params.enabled | bool | 是否启用增强特征提取 | true |
| enhanced_feature_params.sampling_interval_ms | int | 采样间隔（毫秒） | 1000 |
| enhanced_feature_params.event_window_ms | int | 事件统计窗口（毫秒） | 1000 |
| trend_label_params.enabled | bool | 是否启用三分类标签生成 | true |
| trend_label_params.future_window_ms | int | 未来窗口长度（毫秒） | 1000 |
| trend_label_params.price_threshold | float | 价格涨跌阈值 | 1.002 |
| validation.enabled | bool | 是否启用数据验证 | true |
| validation.output_report | bool | 是否输出验证报告 | true |

**时间格式说明**

标准格式：HH:MM:SS:mmm
- HH：小时（00-23）
- MM：分钟（00-59）
- SS：秒（00-59）
- mmm：毫秒（000-999）

示例：
- "09:45:00:000"：上午9点45分00秒000毫秒
- "14:55:00:000"：下午2点55分00秒000毫秒

### 4.3 执行流程设计

**主流程（train_enhanced.py）**

执行步骤序列：

**步骤1：加载配置**
- 读取train_config.json中的所有配置项
- 读取db_config.json数据库配置
- 验证配置参数的合法性

**步骤2：连接数据库**
- 创建DatabaseConnection实例
- 创建DataLoader实例
- 测试数据库连接

**步骤3：完整重构订单簿（一天的数据）**
- 调用DataLoader.load_order_ticks和load_trans_ticks加载数据
- 调用DataLoader.merge_ticks合并数据
- 创建OrderBook实例
- 逐tick调用OrderBook.update_from_tick重构订单簿
- 每次更新后调用OrderBook.get_snapshot获取快照
- 保存所有tick的快照到列表
- 构建全局事件流：合并所有快照的order_events
- 构建订单价格映射表：从add事件提取order_id -> price

**步骤4：时间段筛选**
- 使用OrderBookManager的筛选方法
- 根据time_period_filter配置选择筛选模式：
  - mode="custom"：使用custom_start_time和custom_end_time精确筛选
  - mode="preset"：使用preset_period选择预设时段（UP/DOWN/FULL）
- 获得筛选后的快照子集

**步骤5：时间间隔采样**
- 创建TimeSampler实例
- 调用采样方法，传入筛选后的快照序列和sampling_interval_ms
- 获得采样后的快照序列和索引列表

**步骤6：增强特征提取**
- 创建EnhancedFeatureExtractor实例
- 提取订单簿深度特征：直接从采样快照提取
- 提取事件统计特征：从全局事件流中统计时间窗口内的事件
- 输出48维特征矩阵

**步骤7：三分类标签生成**
- 创建TrendLabelGenerator实例
- 对每个采样点，从全部快照中查找未来窗口的bid价格
- 计算标签值（-1, 0, 1）
- 统计标签分布

**步骤8：时序数据导出**
- 创建TimeSeriesExporter实例
- 组装timestamp、label、features为DataFrame
- 导出为CSV文件，文件名反映筛选的时间范围
- 生成metadata.json元数据文件

**步骤9：数据完整性验证**
- 创建DataValidator实例
- 加载导出的CSV文件
- 执行所有验证项
- 生成validation_report.json验证报告
- 输出统计信息到控制台

**关键流程要点**

1. **先完整后筛选**：先生成一天的完整订单簿，再按需要筛选时间段
2. **事件流依赖全部数据**：全局事件流基于全部快照构建，不受筛选影响
3. **采样在筛选之后**：对筛选后的快照序列进行采样，减少计算量
4. **标签使用全部数据**：标签生成需要查看未来窗口，使用全部快照数据
5. **并行处理**：特征提取和标签生成可以并行执行，提高效率

**与现有train.py的关系**

- train_enhanced.py为独立脚本，不影响现有train.py
- 可通过配置文件中的enabled字段选择使用哪种特征提取方式
- 两种方式可以并行运行，分别生成不同格式的训练数据
- 新旧系统共享数据库连接和OrderBook类

### 4.4 性能优化考虑

**事件统计优化**

优化策略：
- 预聚合全局事件流：在重构阶段合并所有order_events
- 滑动窗口算法：使用双端队列维护时间窗口内的事件
- 避免重复遍历：一次遍历计算所有采样点的事件统计
- 时间复杂度：从O(n×m)降低到O(n+m)

**内存管理**

优化策略：
- 使用numpy数组存储价格和挂单量，减少内存占用
- 快照列表使用紧凑的数据结构
- 及时释放不再需要的原始tick数据
- 对于长时间序列，考虑分批处理（按日期或按交易时段）

**并行处理**

可并行化的任务：
- 特征提取和标签生成可并行执行
- 多日期数据可并行处理
- 验证过程可与导出过程并行

### 4.5 数据库依赖

**order表字段依赖**

| 字段名 | 用途 |
|--------|------|
| SecurityID | 证券代码过滤 |
| TradeDate | 交易日期过滤 |
| OrderTime | 时间戳排序 |
| OrderType | 区分委托类型（2=限价委托，0=撤单委托） |
| Side | 买卖方向（1=买，其他=卖） |
| Price | 委托价格 |
| Volume | 委托数量 |
| OrderNO | 订单号 |

**trans表字段依赖**

| 字段名 | 用途 |
|--------|------|
| SecurityID | 证券代码过滤 |
| TradeDate | 交易日期过滤 |
| TradeTime | 时间戳排序 |
| ExecType | 区分成交和撤单（1=成交，2=撤单） |
| TradePrice | 成交价格 |
| TradeVolume | 成交数量 |
| BuyNo | 买方订单号 |
| SellNo | 卖方订单号 |

**order_events结构依赖**

详见第3.3.4节的事件类型定义。

## 5. 边界情况处理

### 5.1 数据稀疏情况

| 情况 | 处理方式 |
|------|----------|
| 订单簿深度不足10档 | 剩余档位填充0 |
| 某些采样点无成交或撤单 | 事件统计特征填充0 |
| 首个采样点无历史事件 | 事件统计特征填充0 |
| 订单簿为空 | 所有深度特征填充0 |

### 5.2 时间边界

| 情况 | 处理方式 |
|------|----------|
| 开盘初期前N毫秒 | 历史事件窗口不足，使用实际可用窗口 |
| 收盘附近 | 未来窗口不足N毫秒，使用剩余所有数据计算标签 |
| 交易暂停时段（11:30-13:00） | 分时段导出时自动跳过 |
| 采样点在数据末尾 | 无未来数据，跳过该采样点 |

### 5.3 异常数据

| 异常类型 | 检测方式 | 处理方式 |
|----------|----------|----------|
| 价格为0 | 价格 <= 0 | 记录警告，不参与统计计算 |
| 价格异常值 | 价格 > 涨停价或 < 跌停价 | 记录警告，不参与统计计算 |
| 挂单量为负 | volume < 0 | 记录错误，强制修正为0 |
| 时间戳乱序 | timestamp[i] > timestamp[i+1] | 排序后再处理，记录警告 |
| 时间戳缺失 | timestamp is None | 跳过该tick，记录警告 |
| 事件数据不完整 | 缺少必要字段 | 跳过该事件，记录警告 |

## 6. 输出示例

### 6.1 CSV文件示例

部分列展示：

```
timestamp,label,bid_price_1,bid_price_2,ask_price_1,ask_price_2,bid_volume_1,bid_volume_2,ask_volume_1,ask_volume_2,active_buy_volume,active_buy_amount,active_sell_volume,active_sell_amount,cancel_buy_volume,cancel_buy_amount,cancel_sell_volume,cancel_sell_amount
2025-12-31 09:30:00.000,0,126.611,126.610,126.800,126.826,5000,3000,4500,2800,15000,1899150.0,12000,1521600.0,800,100800.0,500,63400.0
2025-12-31 09:30:01.000,1,126.615,126.611,126.805,126.828,4800,5000,4200,4500,22000,2785430.0,8000,1014440.0,1200,151938.0,300,38007.0
2025-12-31 09:30:02.000,0,126.612,126.610,126.802,126.826,5200,3000,4600,2800,8000,1012896.0,18000,2282436.0,400,50644.8,1000,126802.0
```

### 6.2 控制台输出示例

```
========================================
特征提取与标签生成完成
========================================
数据文件：orderbook_features_123072_20251231_FULL.csv
总行数：18400
总列数：50
采样间隔：1000 毫秒
特征数量：48

标签分布：
  标签 -1（下跌）：1250 (6.79%)
  标签  0（震荡）：15800 (85.87%)
  标签  1（上涨）：1350 (7.34%)

特征统计：
  bid_price_1 均值：126.523
  bid_price_1 标准差：0.215
  ask_price_1 均值：126.815
  ask_price_1 标准差：0.218
  平均买卖价差：0.292
  active_buy_volume 均值：12350.5
  active_sell_volume 均值：11980.3
  cancel_buy_volume 均值：850.2
  cancel_sell_volume 均值：780.5

数据完整性验证：通过（2个警告）
  - 价格合理性检查：8个违反点（0.043%）
  - 事件统计零值比例：35.2%（正常范围内）

详细验证报告：./output/validation_report.json
元数据文件：./output/metadata.json
========================================
```

## 7. 测试验证策略

### 7.1 单元测试

**测试模块**

| 模块 | 测试内容 |
|------|----------|
| TimeSampler | 不同采样间隔下的采样结果、边界情况处理 |
| EnhancedFeatureExtractor | 特征计算正确性、缺失值处理 |
| TrendLabelGenerator | 标签生成逻辑、阈值调整效果 |
| DataValidator | 各项验证规则、边界条件 |

**测试方法**

- 使用模拟数据验证算法正确性
- 对比手工计算结果与程序输出
- 测试各种边界条件和异常情况

### 7.2 集成测试

**测试数据**

使用已知订单簿数据：
- 证券代码：123072
- 交易日期：2025-12-31
- 数据范围：09:00:00:000 ~ 15:00:00:000

**测试步骤**

1. 运行完整流程，生成CSV文件
2. 人工抽查若干采样点，验证特征值
3. 对比订单簿快照与特征值的一致性
4. 验证标签分布合理性
5. 检查元数据和验证报告

### 7.3 性能测试

**测试场景**

| 场景 | 数据量 | 测试指标 |
|------|--------|----------|
| 小规模 | 10万条tick | 耗时、内存占用 |
| 中规模 | 50万条tick | 耗时、内存占用 |
| 大规模 | 100万条tick | 耗时、内存占用 |

**性能指标**

- 订单簿重构速度：tick/秒
- 特征提取速度：采样点/秒
- 内存峰值：MB
- 总耗时：秒

**优化目标**

- 100万条tick数据处理时间 < 5分钟
- 内存占用 < 2GB
- 采样间隔调整对性能的影响

### 7.4 数据质量测试

**测试方法**

1. 运行DataValidator，确保所有检查项通过
2. 人工抽查若干采样点，验证特征计算准确性
3. 验证时间戳连续性
4. 验证标签合理性
5. 检查特殊情况下的数据处理

**质量标准**

- 验证报告状态为PASS或PASS_WITH_WARNINGS
- 标签分布在合理范围内
- 特征值无异常值
- 时间戳连续且精度正确

## 8. 配置参数调整建议

**参数调整表**

| 参数名 | 默认值 | 调整范围 | 调整依据 |
|--------|--------|----------|----------|
| sampling_interval_ms | 1000 | 500-5000 | 根据数据频率和模型需求 |
| event_window_ms | 1000 | 同采样间隔 | 建议与采样间隔一致 |
| future_window_ms | 1000 | 同采样间隔 | 建议与采样间隔一致 |
| price_threshold | 1.002 | 1.001-1.02 | 根据标的波动率调整 |
| orderbook_depth | 10 | 固定 | 不建议修改 |

**调整原则**

1. **高频交易场景**：减小sampling_interval_ms到500毫秒
2. **低频交易场景**：增大sampling_interval_ms到5000毫秒
3. **高波动标的**：增大price_threshold到1.005 ~ 1.02
4. **低波动标的**：减小price_threshold到1.001 ~ 1.002
5. **标签分布调整**：根据验证报告的标签分布调整price_threshold

## 9. 依赖关系

### 9.1 代码依赖

**Python版本**

Python >= 3.7

**第三方库**

| 库名 | 版本要求 | 用途 |
|------|----------|------|
| numpy | >= 1.19.0 | 数组计算 |
| pandas | >= 1.2.0 | DataFrame操作 |
| psycopg2 | >= 2.8.0 | PostgreSQL连接 |

**标准库**

| 库名 | 用途 |
|------|------|
| logging | 日志记录 |
| datetime | 时间处理 |
| json | JSON文件读写 |
| collections | 数据结构（如deque） |

### 9.2 数据依赖

**数据库**

- PostgreSQL >= 10.0
- 包含order表和trans表
- 数据需包含完整的时间戳、价格、数量信息

**数据质量要求**

- 时间戳字段不能为空
- 价格和数量必须为正数
- 订单号必须唯一且连续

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
    
    style A fill:#ff9999
    style B fill:#99ff99
    style H fill:#9999ff
    style I fill:#9999ff
```

**模块导入关系**

train_enhanced.py导入：
```
from order_book.data.database import DatabaseConnection, DataLoader
from order_book.orderbook.orderbook import OrderBook, SnapshotManager
from order_book.enhanced.orderbook_manager import OrderBookManager
from order_book.enhanced.time_sampler import TimeSampler
from order_book.enhanced.enhanced_extractor import EnhancedFeatureExtractor
from order_book.enhanced.trend_labeler import TrendLabelGenerator
from order_book.enhanced.time_series_exporter import TimeSeriesExporter
from order_book.enhanced.data_validator import DataValidator
```

## 10. 风险与挑战

### 10.1 技术风险

| 风险项 | 影响 | 缓解措施 |
|--------|------|----------|
| 内存占用过大 | 无法处理长时间序列 | 分批处理、使用生成器模式 |
| 处理速度慢 | 影响实时性 | 优化算法、并行处理 |
| 数据质量问题 | 特征值不准确 | 完善验证器、增加数据清洗 |

### 10.2 数据风险

| 风险项 | 影响 | 缓解措施 |
|--------|------|----------|
| 数据缺失 | 特征值不完整 | 缺失值填充策略 |
| 数据异常 | 影响模型训练 | 异常检测和处理 |
| 标签不平衡 | 模型偏向多数类 | 调整阈值、采样策略 |

### 10.3 系统风险

| 风险项 | 影响 | 缓解措施 |
|--------|------|----------|
| 数据库连接失败 | 无法加载数据 | 重试机制、连接池 |
| 磁盘空间不足 | 无法保存结果 | 检查磁盘空间、压缩存储 |
| 配置错误 | 流程执行失败 | 配置验证、默认值设置 |

## 11. 未来扩展

### 11.1 功能扩展

- 支持更多特征类型（如订单簿不平衡度、价差统计）
- 支持多标的并行处理
- 支持增量更新模式
- 支持实时流式处理

### 11.2 性能扩展

- 支持分布式计算
- 支持GPU加速
- 支持内存映射文件
- 支持数据压缩存储

### 11.3 接口扩展

- 提供REST API接口
- 支持多种数据格式导出（Parquet、HDF5）
- 支持数据可视化
- 支持模型训练集成
- 支持模型训练集成
