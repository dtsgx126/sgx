# 代码库现代化升级设计文档

## 一、项目背景

### 1.1 项目概述
本项目是一个基于高频限价订单簿数据的机器学习交易策略系统，包含数据转换、特征提取、模型训练和回测等完整流程。当前代码库主要包含两部分：
- origin_code：原始的Jupyter Notebook实验代码
- pipeline：重构的模块化Python代码

### 1.2 升级目标
将整个代码库升级至Python 3最新版本（3.11+），采用最新稳定版本的依赖库，并通过添加全面的中文注释提升代码可读性和可维护性。

## 二、当前代码库分析

### 2.1 目录结构
```
origin_code/
├── Data_Transformation/          # 数据转换逻辑
│   ├── order book data/
│   │   └── Data_Transformation_Code.ipynb
│   └── Train_Test_Builder/
│       └── Train_Test_Builder.ipynb
├── Feature_Selection/            # 特征选择
│   └── Train_Test_Data_Builder_Feature_Rise_Extractor.ipynb
└── Model_Selection/              # 模型选择
    └── Model_Selection.ipynb

pipeline/
├── modules/                      # 模块化组件
│   ├── snapshot_sampler.py       # 快照采样器
│   ├── feature_engineering.py    # 特征工程
│   ├── label_generator.py        # 标签生成器
│   ├── model_trainer.py          # 模型训练器
│   └── pnl_backtest.py          # P&L回测
└── main_pipeline.py             # 主流程
```

### 2.2 核心功能模块

#### 数据转换模块
- 订单簿事件流重构
- 买卖盘深度维护
- 时间戳管理
- CSV输出

#### 特征工程模块
- 价格涨跌幅特征（30个回溯窗口）
- 深度加权特征（17组权重配置）
- 动态档位支持

#### 模型训练模块
- 五种机器学习算法（RandomForest、ExtraTrees、AdaBoost、GradientBoosting、SVM）
- 网格搜索超参数优化
- 滚动窗口训练
- 交叉验证

#### 回测模块
- P&L计算
- 交易信号生成
- 性能评估

### 2.3 当前技术栈问题

#### Python 2遗留语法
- print语句而非print函数
- map返回列表而非迭代器
- pandas的sort方法已废弃（应使用sort_values）
- sklearn的grid_search模块已废弃（应使用model_selection）
- 字符串格式化使用旧式%格式

#### 依赖库版本过旧
- pandas：使用了已废弃的API（如sort、as_index参数）
- scikit-learn：0.x版本API与1.x不兼容
- numpy：某些函数行为已变化

#### 缺失注释
- 大部分函数缺少文档字符串
- 关键计算逻辑缺乏中文注释
- 算法意图不明确

## 三、升级方案

### 3.1 Python版本升级

#### 目标版本
- Python 3.11或3.12（推荐3.11 LTS）

