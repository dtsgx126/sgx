# 增强特征提取与标签生成模块

## 概述

本模块基于订单簿重构系统，实现了完整的特征提取与标签生成流程，用于机器学习模型训练。

## 功能特性

- **订单簿重构管理** - 完整重构一天的订单簿快照，支持时间段筛选
- **时间采样** - 按固定时间间隔对快照进行采样
- **48维特征提取** - 包含订单簿深度(40维)和事件统计(8维)
- **三分类标签生成** - 基于未来价格趋势生成标签(-1/0/1)
- **数据导出** - 导出为CSV格式，包含时间戳、标签和特征
- **数据验证** - 完整性验证和质量检查

## 模块组成

### 核心模块

1. **OrderBookManager** (`orderbook_manager.py`)
   - 负责订单簿重构和快照管理
   - 支持按时间段筛选快照
   - 构建全局事件流和订单价格映射表

2. **TimeSampler** (`time_sampler.py`)
   - 按固定时间间隔采样快照
   - 默认采样间隔：1000毫秒

3. **EnhancedFeatureExtractor** (`enhanced_extractor.py`)
   - 提取48维特征：
     * 买卖盘10档价格 (20维)
     * 买卖盘10档挂单量 (20维)
     * 主动交易统计 (4维)
     * 撤单统计 (4维)

4. **TrendLabelGenerator** (`trend_labeler.py`)
   - 生成三分类标签：
     * 1: 上涨 (未来价格显著上升)
     * 0: 震荡 (价格变化不显著)
     * -1: 下跌 (未来价格显著下降)

5. **TimeSeriesExporter** (`time_series_exporter.py`)
   - 导出CSV文件
   - 生成元数据(metadata.json)

6. **DataValidator** (`data_validator.py`)
   - 验证数据完整性
   - 生成验证报告(validation_report.json)

## 快速开始

### 1. 配置文件

编辑 `config/train_config.json`:

```json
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
    "custom_end_time": "14:55:00:000"
  },
  "enhanced_feature_params": {
    "enabled": true,
    "sampling_interval_ms": 1000,
    "event_window_ms": 1000
  },
  "trend_label_params": {
    "enabled": true,
    "future_window_ms": 1000,
    "price_threshold": 1.002
  }
}
```

### 2. 运行

```bash
cd order_book/enhanced
python train_enhanced.py
```

### 3. 输出文件

- **CSV文件**: `output/orderbook_features_{symbol}_{date}_{start}_{end}.csv`
  - 包含时间戳、标签和48个特征列
  
- **元数据**: `output/metadata.json`
  - 记录配置参数和标签分布统计
  
- **验证报告**: `output/validation_report.json`
  - 数据完整性验证结果

## CSV文件格式

| 列索引 | 列名 | 说明 |
|--------|------|------|
| 0 | timestamp | 时间戳 |
| 1 | label | 标签(-1/0/1) |
| 2-11 | bid_price_1~10 | 买盘价格 |
| 12-21 | ask_price_1~10 | 卖盘价格 |
| 22-31 | bid_volume_1~10 | 买盘挂单量 |
| 32-41 | ask_volume_1~10 | 卖盘挂单量 |
| 42-49 | active_*/cancel_* | 事件统计特征 |

总列数：50列

## 配置参数说明

### 时间格式

- 标准格式：`HH:MM:SS:mmm`
- 示例：`09:45:00:000` (上午9点45分00秒000毫秒)

### 关键参数

- **sampling_interval_ms**: 采样间隔(毫秒)，建议500-5000
- **event_window_ms**: 事件统计窗口(毫秒)，建议与采样间隔一致
- **future_window_ms**: 标签预测窗口(毫秒)，建议与采样间隔一致
- **price_threshold**: 价格涨跌阈值，1.002表示0.2%的价格变化

### 时间段筛选模式

#### 自定义模式 (mode: "custom")
```json
"time_period_filter": {
  "mode": "custom",
  "custom_start_time": "09:45:00:000",
  "custom_end_time": "14:55:00:000"
}
```

#### 预设模式 (mode: "preset")
```json
"time_period_filter": {
  "mode": "preset",
  "preset_period": "FULL"  // UP(上午) / DOWN(下午) / FULL(全天)
}
```

## 数据流程

```
原始逐笔数据
    ↓
订单簿重构 (OrderBookManager)
    ↓
全部tick快照序列
    ↓
时间段筛选 (filter_by_time_range)
    ↓
筛选后快照序列
    ↓
时间间隔采样 (TimeSampler)
    ↓
采样后快照序列
    ↓
特征提取 (EnhancedFeatureExtractor) + 标签生成 (TrendLabelGenerator)
    ↓
特征矩阵 + 标签向量
    ↓
CSV导出 (TimeSeriesExporter)
    ↓
数据验证 (DataValidator)
    ↓
最终CSV文件 + 验证报告
```

## 注意事项

1. **内存管理**: 一天的数据量可能较大(数十万到数百万tick)，确保有足够内存
2. **时间格式**: 配置文件中的时间必须包含毫秒(格式: HH:MM:SS:mmm)
3. **标签分布**: 建议检查验证报告中的标签分布，确保各类标签占比合理
4. **数据库连接**: 确保`db_config.json`配置正确

## 性能优化

- 使用预聚合事件流代替遍历快照序列
- 滑动窗口算法优化事件统计(时间复杂度O(n+m))
- 使用numpy数组提高计算效率

## 故障排查

### 问题：快照数量为0
- 检查时间范围配置是否正确
- 确认数据库中存在对应日期的数据

### 问题：标签分布不均衡
- 调整`price_threshold`参数
- 调整采样间隔`sampling_interval_ms`

### 问题：内存不足
- 减小时间范围
- 增大采样间隔

## 许可证

本项目遵循相关许可证协议。

## 联系方式

如有问题或建议，请联系开发团队。
