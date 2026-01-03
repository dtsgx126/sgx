# 订单簿数据端到端整合流程

## 项目概述

本项目实现了从PostgreSQL数据库历史逐笔数据获取到订单簿重构、特征提取、模型训练和P&L回测的完整自动化流程。

## 核心特性

- **事件驱动采样**: 基于历史逐笔数据的事件流,按秒触发订单簿快照采集
- **动态N档支持**: 订单簿深度可配置(3到100档),支持档位优化实验
- **时间对齐**: 
  - 数据采集: 09:00:00 - 15:00:00(北京时间)
  - 特征计算: 09:45:00 - 14:55:00(北京时间)
  - 预测窗口: 10秒
- **30维涨跌幅特征**: 6-20.5分钟回溯窗口
- **深度加权特征**: 支持3档17组预定义权重和N档扩展策略
- **滚动窗口训练**: 30分钟训练窗口,10秒预测步长
- **5个ML模型**: RandomForest, ExtraTrees, AdaBoost, GradientBoosting, SVC
- **交叉验证**: 5折交叉验证选择最优超参数
- **P&L回测**: 基于预测信号的盈亏计算和性能分析

## 目录结构

```
integrated_pipeline/
├── modules/                    # 核心模块
│   ├── snapshot_sampler.py    # 事件驱动快照采样器
│   ├── feature_engineering.py  # 特征工程模块
│   ├── label_generator.py      # 标签生成器
│   ├── model_trainer.py        # 滚动窗口训练模块
│   └── pnl_backtest.py         # P&L回测模块
├── main_pipeline.py            # 主流程脚本
└── README.md                   # 本文件
```

## 模块说明

### 1. snapshot_sampler.py - 事件驱动快照采样器

**功能**: 在事件流处理过程中基于时间触发快照采集

**核心类**: `SnapshotSampler`

**关键参数**:
- `sampling_interval`: 采样间隔(秒),默认1秒
- `orderbook_depth`: 订单簿深度档数,默认3档
- `data_start_time`: 数据采集起始时间(北京时间),默认09:00:00
- `feature_start_time`: 特征计算起始时间(北京时间),默认09:45:00
- `feature_end_time`: 特征计算截止时间(北京时间),默认14:55:00

**主要方法**:
- `process_event(event_time, order_book_snapshot)`: 处理单个事件并判断是否触发采样
- `get_snapshots_dataframe()`: 获取完整的快照DataFrame

**输出格式**:
```python
{
    'time_second_basic': [0, 1, 2, ...],  # 相对秒数
    'bid_price_1': [...], 'bid_quantity_1': [...],
    'ask_price_1': [...], 'ask_quantity_1': [...],
    # ... N档数据
}
```

### 2. feature_engineering.py - 特征工程模块

**功能**: 计算30维涨跌幅特征和深度加权特征

**核心类**: `FeatureEngineer`

**关键参数**:
- `orderbook_depth`: 订单簿深度档数,默认3档

**特征类型**:

1. **涨跌幅特征(30维)**:
   - 30个回溯窗口: 6分钟到20.5分钟(间隔30秒)
   - 对应秒数: 360, 390, 420, ..., 1230秒
   - 计算公式: `((当前价 - 历史价) / 历史价) × 100`

2. **深度加权特征(2M维)**:
   - M: 权重配置数量
   - 3档: 17组预定义配置
   - N档: 自动生成扩展配置
   - 每组配置生成2个特征: W_AB(除法比)和W_A_B(差分比)

**主要方法**:
- `compute_rise_ratio()`: 计算涨跌幅特征
- `compute_depth_features()`: 计算深度加权特征
- `compute_all_features()`: 计算所有特征并组装成DataFrame

### 3. label_generator.py - 标签生成器

**功能**: 根据未来价格走势生成交易标签

**核心类**: `LabelGenerator`

**关键参数**:
- `traded_time`: 预测时间窗口(秒),默认10秒

**标签逻辑**:
- `label=1`: 存在套利机会,`bid_price_1[t] > min(ask_price_1[t:t+10])`
- `label=0`: 不存在套利机会

**主要方法**:
- `generate_labels()`: 生成标签数组
- `generate_labels_with_time_filter()`: 从DataFrame生成标签
- `validate_labels()`: 验证标签质量

### 4. model_trainer.py - 滚动窗口训练模块

**功能**: 实现滚动窗口训练框架,5个模型并行训练

**核心类**: `ModelTrainer`

**关键参数**:
- `latest_sec`: 训练窗口长度(秒),默认1800秒(30分钟)
- `pred_sec`: 预测窗口长度(秒),默认10秒
- `cv_folds`: 交叉验证折数,默认5
- `n_jobs`: 并行任务数,默认-1(使用所有CPU核心)

**模型池**:
1. RandomForestClassifier
2. ExtraTreesClassifier
3. AdaBoostClassifier
4. GradientBoostingClassifier
5. SVC

**主要方法**:
- `train_single_window()`: 训练单个时间窗口
- `rolling_window_train()`: 滚动窗口训练
- `generate_summary_report()`: 生成训练摘要报告

### 5. pnl_backtest.py - P&L回测模块

**功能**: 计算盈亏和性能指标

**核心类**: `PnLBacktester`

**关键参数**:
- `traded_time`: 预测时间窗口(秒),默认10秒

**盈亏逻辑**:
- 预测为0: 不交易,`pnl=0`
- 预测为1且正确: `pnl = 0.2 × ask_price`
- 预测为1但错误: `pnl = 0.2 × (bid_price - future_bid_price)`

**性能指标**:
- 准确率(accuracy)
- 交易次数(trade_count)
- 盈利次数(profitable_trades)
- 胜率(win_rate)
- 总盈亏(total_pnl)
- 最大回撤(max_drawdown)
- 夏普比率(sharpe_ratio)

**主要方法**:
- `backtest()`: 执行回测
- `backtest_rolling_windows()`: 回测多个滚动窗口
- `generate_pnl_report()`: 生成P&L详细报告

## 使用方法

### 1. 基本用法(测试模式)

使用示例数据快速测试完整流程:

```bash
cd integrated_pipeline
python main_pipeline.py --test_mode --orderbook_depth 3
```

### 2. 从CSV文件运行

```bash
python main_pipeline.py --input_csv path/to/snapshots.csv --orderbook_depth 3
```

### 3. 自定义参数

```bash
python main_pipeline.py \
    --test_mode \
    --orderbook_depth 5 \
    --sampling_interval 1 \
    --traded_time 10 \
    --latest_sec 1800 \
    --pred_sec 10 \
    --cv_folds 5 \
    --output_dir output
```

### 4. 命令行参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--orderbook_depth` | int | 3 | 订单簿深度档数 |
| `--sampling_interval` | int | 1 | 采样间隔(秒) |
| `--traded_time` | int | 10 | 预测时间窗口(秒) |
| `--latest_sec` | int | 1800 | 训练窗口长度(秒) |
| `--pred_sec` | int | 10 | 滚动预测窗口(秒) |
| `--cv_folds` | int | 5 | 交叉验证折数 |
| `--output_dir` | str | output | 输出目录 |
| `--test_mode` | flag | False | 测试模式(使用示例数据) |
| `--input_csv` | str | None | 输入快照CSV文件路径 |

### 5. 单独运行各模块

每个模块都包含测试代码,可以单独运行:

```bash
cd modules
python snapshot_sampler.py
python feature_engineering.py
python label_generator.py
python model_trainer.py
python pnl_backtest.py
```

## 输出文件

运行完整流程后,会在输出目录生成以下文件:

1. **features_{N}depth.csv**: 特征矩阵(包含标签和价格列)
2. **training_summary_{N}depth.csv**: 训练摘要报告
3. **pnl_report_{N}depth.csv**: P&L详细报告
4. **integrated_pipeline.log**: 执行日志

## 档位优化实验

支持多档位实验找出最优配置:

```bash
# 3档配置
python main_pipeline.py --test_mode --orderbook_depth 3 --output_dir output/depth_3

# 5档配置
python main_pipeline.py --test_mode --orderbook_depth 5 --output_dir output/depth_5

# 10档配置
python main_pipeline.py --test_mode --orderbook_depth 10 --output_dir output/depth_10

# 20档配置
python main_pipeline.py --test_mode --orderbook_depth 20 --output_dir output/depth_20
```

对比不同档位的性能指标,选择最优配置。

## 依赖环境

```
Python >= 3.8
numpy >= 1.20.0
pandas >= 1.3.0
scikit-learn >= 1.0.0
```

安装依赖:

```bash
pip install numpy pandas scikit-learn
```

## 设计文档

详细设计文档位于: `.qoder/quests/script-integration.md`

包含完整的技术规格、模块划分、数据流程和实现细节。

## 注意事项

1. **时区处理**: 所有时间计算基于北京时间(UTC+8)
2. **内存管理**: 大数据量时建议分批处理,避免内存溢出
3. **计算时间**: 完整流程执行时间取决于数据量和档位数,建议先用小数据测试
4. **模型选择**: 每个滚动窗口独立选择最优模型,适应市场状态变化
5. **标签不平衡**: 注意检查标签分布,必要时调整采样策略

## 常见问题

### Q1: 如何处理实时数据?

当前实现基于历史数据。实时数据需要修改:
- 订单簿更新逻辑
- 采样触发机制
- 增量特征计算

### Q2: 如何修改权重配置?

编辑 `feature_engineering.py` 中的 `_generate_weight_configs()` 方法,添加自定义权重向量。

### Q3: 如何添加新的特征?

在 `FeatureEngineer` 类中添加新的特征计算方法,并在 `compute_all_features()` 中调用。

### Q4: 如何调整超参数网格?

编辑 `model_trainer.py` 中的 `_init_model_params()` 方法,修改 `params` 字典。

### Q5: 如何修改盈亏计算逻辑?

编辑 `pnl_backtest.py` 中的 `calculate_single_trade_pnl()` 方法。

## 后续扩展

- [ ] 数据库直接接入(PostgreSQL)
- [ ] 多标的批量处理
- [ ] 在线预测模式
- [ ] 新增订单流特征
- [ ] 可视化仪表盘
- [ ] 自动化档位搜索
- [ ] 交易成本模拟

## 许可证

与原项目保持一致。

## 联系方式

如有问题或建议,请参考原项目README。
