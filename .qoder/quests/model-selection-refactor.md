# 模型选择模块重构设计文档

## 项目背景

基于 origin_code 中的 Model_Selection.ipynb 模块,将其从 Jupyter Notebook 形式重构为现代化的 Python3 模块,使用最新的类库 API,并完整复刻原有的计算逻辑、测试验证流程和可视化输出。

## 设计目标

### 核心目标
- 将 Model_Selection.ipynb 重构为模块化的 Python3 代码
- 保持原始逻辑的完整性,包括计算、训练、验证和回测
- 使用最新版本的 scikit-learn API(替代已弃用的 sklearn.grid_search.GridSearchCV)
- 添加详细的中文注释,适合机器学习和量化交易初学者
- 保留所有原始的图表输出功能

### 质量要求
- 代码风格符合 PEP 8 规范
- 使用类型提示增强代码可读性
- 完整的错误处理和日志记录
- 模块化设计,便于维护和扩展

## 功能需求分析

### 原始代码功能清单

#### 数据加载模块
- 读取 CSV 格式的特征数据(UP/DOWN 两个时段)
- 数据路径: origin_code/Data_Transformation/Train_Test_Builder/order_book_3_2014_1_2_UP.csv 和 DOWN.csv
- 数据格式: 第0列为标签(0/1),第1-64列为特征,第65-67列为价格信息

#### 模型配置
- 5个机器学习模型:
  - RandomForestClassifier
  - ExtraTreesClassifier
  - AdaBoostClassifier(基于 DecisionTreeClassifier)
  - GradientBoostingClassifier
  - SVC(支持 RBF 和 Linear 核)

#### 超参数网格
- RandomForestClassifier: max_features, n_estimators, max_depth, min_samples_split, criterion, min_samples_leaf
- ExtraTreesClassifier: 同 RandomForestClassifier
- AdaBoostClassifier: base_estimator 相关参数
- GradientBoostingClassifier: max_features, n_estimators, max_depth, min_samples_split, min_samples_leaf, learning_rate, subsample
- SVC: kernel(rbf/linear), gamma, C

#### 滚动窗口训练框架
- 训练窗口: latest_sec 秒(默认 1800 秒 = 30 分钟)
- 预测窗口: pred_sec 秒(默认 10 秒)
- 滚动步长: pred_sec 秒
- 5折交叉验证选择最优超参数
- 每个窗口记录: CV得分、测试准确率、F1分数、预测值、真实值

#### 特征重要性分析
- 对于树模型: 提取 feature_importances_
- 对于 SVC Linear 核: 提取 coef_
- 对于 SVC RBF 核: 无特征重要性
- 输出 Top 5 重要特征

#### 模型评估指标
- 交叉验证准确率(CV accuracy): 每个窗口的 GridSearchCV.best_score_
- 测试集准确率(test accuracy): 测试集上的 accuracy_score
- F1分数(F1 score): 测试集上的 f1_score
- 按窗口汇总统计: 使用 score_summary 方法
  - 计算所有窗口的 Accuracy_mean(均值)
  - 计算所有窗口的 Accuracy_std(标准差)
  - 计算所有窗口的 Accuracy_max(最大值)
  - 计算所有窗口的 Accuracy_min(最小值)
  - 计算所有窗口的 F_score(F1分数均值)
  - 按 Accuracy_mean 降序排序

#### 回测逻辑(P&L计算)
- 选择每个滚动窗口的最优模型(基于 CV 得分)
- 预测最后一个样本的标签
- 盈亏计算规则:
  - 预测=1 且 真实=1: 盈利 = 0.2 × spread
  - 预测=1 且 真实=0: 亏损 = 0.2 × (历史bid - 未来bid)
  - 预测=0: 不交易,盈亏=0
- 累计盈亏曲线

#### 可视化输出
- 价格走势图(Best Ask 和 Best Bid)
- 所有模型的测试准确率曲线
- 所有模型的交叉验证准确率曲线
- 最优模型的CV准确率曲线
- 局部放大的准确率曲线(前250个窗口)
- 单次盈亏柱状图
- 累计盈亏曲线

## 技术架构设计

### 设计原则
- **完全复刻原代码**: 遵循原 Notebook 的执行顺序和逻辑结构
- **单一脚本**: 采用单个 Python 脚本,保持与原 Notebook 的结构一致性
- **逐步执行**: 按照原代码的步骤顺序,便于对照验证
- **最小改动**: 仅进行 API 升级和代码规范化,不改变算法逻辑

### 脚本结构

#### Model_Selection_v3.py (单一脚本)
```
脚本组织:

1. 导入依赖库
   - pandas, numpy, time, os
   - sklearn.model_selection.GridSearchCV (替代 sklearn.grid_search)
   - sklearn.ensemble, sklearn.tree, sklearn.svm
   - sklearn.metrics
   - matplotlib.pyplot, seaborn

2. 配置输出目录
   - 定义输出目录: OUTPUT_DIR = 'outputs/model_selection'
   - 定义图表目录: FIGURE_DIR = os.path.join(OUTPUT_DIR, 'figures')
   - 自动创建目录(如果不存在)

3. 辅助函数定义
   read_csv(day_trade: List[List[int]]) -> Tuple[List, List]
   - 读取 UP 和 DOWN 数据文件
   - 完全复刻原代码的路径拼接逻辑
   
   save_figure(fig, filename: str) -> None
   - 保存图表到文件
   - 格式: PNG, DPI=300
   - 打印保存路径

4. 模型配置
   models: Dict - 5个模型实例字典
   model_grid_params: Dict - 超参数网格字典
   - 保持原代码的参数配置不变

5. Model_Selection 类(核心)
   - __init__: 初始化所有成员变量(与原代码一致)
   - Grid_fit: GridSearchCV 交叉验证
   - model_fit: 模型训练和测试
   - pipline: 滚动窗口主循环
   - set_list: 初始化窗口级别列表
   - set_list_day: 初始化天级别列表  
   - score_summary: 生成评估摘要(按窗口统计)
   - print_: 打印结果(调试用)

6. 主执行流程
   - 配置参数: latest_sec, pred_sec, day
   - 加载数据: read_csv
   - 创建训练器: Model_Selection实例
   - 执行训练: pip.pipline()
   - 输出摘要: pip.summary_day[0] (第1天统计)

7. 回测计算
   - 计算 best_cv_score: 每个窗口的最优CV得分
   - 计算 cum_profit: 盈亏数组
   - 逻辑完全复刻原代码的 P&L 计算

8. 可视化输出(自动保存)
   - 图1: 价格走势图(Best Ask/Bid) → price_series.png
   - 图2: 所有模型准确率曲线 → accuracy_all_models.png
   - 图3: 所有模型CV准确率曲线 → cv_accuracy_all_models.png
   - 图4: 最优模型CV曲线(完整) → cv_accuracy_best_model.png
   - 图5: 所有模型CV曲线局部放大(前250窗口) → cv_accuracy_all_models_zoom.png
   - 图6: 最优模型CV曲线局部放大(前250窗口) → cv_accuracy_best_model_zoom.png
   - 图7: 盈亏组合图(单次+累计) → pnl_combined.png
   - 每张图保存后打印路径
```

### 目录结构
```
origin_code_refactored/
├── model_selection/
│   ├── __init__.py
│   └── Model_Selection_v3.py    # 单一脚本,完全复刻原代码
├── outputs/
│   └── model_selection/         # 输出目录(自动创建)
│       └── figures/             # 图表保存目录(自动创建)
│           ├── price_series.png
│           ├── accuracy_all_models.png
│           ├── cv_accuracy_all_models.png
│           ├── cv_accuracy_best_model.png
│           ├── cv_accuracy_all_models_zoom.png
│           ├── cv_accuracy_best_model_zoom.png
│           └── pnl_combined.png
├── requirements.txt             # 依赖
└── README.md                    # 使用说明
```

## 数据流设计

### 数据流向图
```
CSV文件
  ↓
DataLoader (数据加载和预处理)
  ↓
RollingWindowTrainer (滚动窗口训练)
  ├→ GridSearchCV (超参数搜索)
  ├→ 模型训练
  └→ 测试评估
  ↓
训练结果 (CV得分、准确率、预测值等)
  ↓
  ├→ Backtester (回测计算)
  │   ↓
  │   回测结果 (盈亏数据)
  │   ↓
  └→ Visualizer (可视化)
      ↓
      图表文件 (PNG/PDF)
```

### 数据结构定义(完全复刻原代码)

#### Model_Selection 类成员变量
```
成员变量结构(与原代码完全一致):

self.models: Dict - 模型字典
self.model_grid: Dict - 超参数网格字典
self.data_2014: List[pd.DataFrame] - 数据列表(按天)
self.latest_sec: int - 训练窗口长度
self.pred_sec: int - 预测窗口长度
self.day: int - 天数
self.keys: List[str] - 模型名称列表

# 单个窗口级别的结果(每次set_list重置)
self.predict_values: Dict[str, List] - {模型名: [预测值列表]}
self.cv_acc: Dict[str, List] - {模型名: [CV准确率列表]}
self.acc: Dict[str, List] - {模型名: [测试准确率列表]}
self.fscore: Dict[str, List] - {模型名: [F1分数列表]}
self.true_values: Dict[str, List] - {模型名: [真实值列表]}
self.grid: Dict[str, GridSearchCV] - {模型名: GridSearchCV对象}
self.best_score: Dict - 最优得分字典

# 天级别的累积结果
self.predict_values_day: Dict[str, List[List]] - {模型名: [[day1窗口结果], [day2窗口结果], ...]}
self.cv_acc_day: Dict[str, List[List]]
self.acc_day: Dict[str, List[List]]
self.fscore_day: Dict[str, List[List]]
self.true_values_day: Dict[str, List[List]]
self.summary_day: List[pd.DataFrame] - 每天的汇总统计
```

#### score_summary 返回的 DataFrame 结构
```
DataFrame 列:
- Estimator: 模型名称
- Accuracy_mean: 所有窗口准确率的均值
- Accuracy_std: 所有窗口准确率的标准差
- Accuracy_max: 所有窗口准确率的最大值
- Accuracy_min: 所有窗口准确率的最小值
- F_score: 所有窗口F1分数的均值

索引: Ranking (排名)
排序: 按 Accuracy_mean 降序
```

## 核心算法设计

### 滚动窗口算法(完全复刻原代码)
```
pipline 方法逻辑:

1. 调用 set_list_day() 初始化天级别的结果存储

2. 对于每一天 (day in range(0, self.day, 1)):
   
   a. 调用 set_list() 初始化窗口级别的结果存储
   
   b. 打印当前天数
   
   c. 滚动窗口循环 (i in range(0, 10, self.pred_sec)):
      注意: 原代码注释显示完整范围应该是 9000-self.latest_sec-600
      但实际运行时使用 range(0, 10, self.pred_sec) 作为测试
      
      i. 提取训练数据:
         data_train = self.data_2014[day][i : i+self.latest_sec]
         X_train = data_train.drop(['0'], axis=1)  # 去掉标签列
         y_train = data_train['0']                 # 标签列
      
      ii. 提取测试数据:
          data_test = self.data_2014[day][i+self.latest_sec : i+self.latest_sec+self.pred_sec]
          X_test = data_test.drop(['0'], axis=1)
          y_test = data_test['0']
      
      iii. 调用 Grid_fit(X_train, y_train, cv=5, scoring='accuracy')
           - 对每个模型执行 GridSearchCV
           - 打印最优参数和最优CV得分
           - 保存 CV 得分到 self.cv_acc[key]
      
      iv. 调用 model_fit(X_train, y_train, X_test, y_test)
          - 使用最优参数训练模型
          - 在测试集上预测
          - 计算准确率和F1分数
          - 保存到 self.acc, self.fscore, self.predict_values, self.true_values
          - 提取特征重要性(如适用)
   
   d. 天级别结果汇总:
      对于每个模型:
        self.cv_acc_day[key].append(self.cv_acc[key])
        self.acc_day[key].append(self.acc[key])
        self.fscore_day[key].append(self.fscore[key])
        self.true_values_day[key].append(self.true_values[key])
        self.predict_values_day[key].append(self.predict_values[key])
   
   e. 生成当天的汇总统计:
      self.summary_day.append(self.score_summary(sort_by='Accuracy_mean'))

3. 训练结束
```

### 盈亏计算算法(完全复刻原代码)
```
原代码回测逻辑:

# 初始化字典存储累计盈亏和最优CV得分
dict_ = {}
dict_['cum_profit'] = []
dict_['Best_cv_score'] = []

# 对于每一天 (day in range(0, 1, 1))  # 原代码只处理第1天
for day in range(0, 1, 1):
    cum_profit_label = []  # 盈亏标签列表
    cum_profit = []        # 盈亏值列表
    best_cv_score = []     # 最优CV得分列表
    
    # 计算价差和损失
    # 注意: 原代码的索引计算方式
    spread = 0.2 * data_2014[day]['65'][1800:][9::10].values
    # 65列是某个价格列
    # [1800:] 跳过前1800秒(训练窗口)
    # [9::10] 每10个取第9个(最后一个样本)
    
    loss = 0.2 * (data_2014[0]['67'][1800:9000-600][9::10].values - 
                  data_2014[day]['67'][1800+600:9000][9::10].values)
    # 67列是bid价格
    # 计算当前窗口最后的bid与未来窗口最后的bid的差值
    
    # 对于每个窗口 j
    for j in range(0, len(pip.cv_acc_day.values()[0][day]), 1):
        
        # 找出该窗口所有模型的CV得分
        max_al = {}
        for i in range(0, len(pip.keys), 1):
            max_al[pip.keys[i]] = np.array(pip.cv_acc_day[pip.keys[i]])[day][j]
        
        # 选择CV得分最高的模型
        top_cv_acc = sorted(max_al.items(), key=lambda x: x[1], reverse=True)[0:1][0]
        best_cv_score.append(top_cv_acc[1])  # 记录最优CV得分
        
        # 获取该模型的预测值和真实值(测试集最后一个样本)
        submission = pip.predict_values_day[top_cv_acc[0]][day][j][-1]
        true_value = pip.true_values_day[top_cv_acc[0]][day][j][-1]
        
        # 根据预测和真实值计算盈亏
        if submission == true_value:
            if submission == 1:
                cum_profit_label.append(1)   # 正确预测为1
                cum_profit.append(spread[j]) # 获得价差收益
            elif submission == 0:
                cum_profit_label.append(0)   # 正确预测为0
                cum_profit.append(0)         # 不交易,无盈亏
        elif submission != true_value:
            if submission == 1:
                cum_profit_label.append(-1)  # 错误预测为1
                cum_profit.append(loss[j])   # 承担损失
            elif submission == 0:
                cum_profit_label.append(0)   # 错误预测为0
                cum_profit.append(0)         # 不交易,无盈亏
    
    # 保存结果
    dict_['cum_profit'].append(cum_profit)
    dict_['Best_cv_score'].append(best_cv_score)
```

## 接口设计

### 脚本配置参数(硬编码,与原代码一致)
```
参数配置:

# 数据加载参数
day_trade = [[2]]  # 2014年1月2日

# 训练参数
latest_sec = 60 * 30  # 1800秒 = 30分钟训练窗口
pred_sec = 10         # 10秒预测窗口
day = 1               # 处理1天数据

# 数据文件路径(需要根据实际情况修改)
path = '/home/rory/Demo/Data_Transformation/Train_Test_Builder/order_book_3_2014'
# 实际使用时修改为:
path = 'origin_code/Data_Transformation/Train_Test_Builder/order_book_3_2014'

# 模型参数(在 models 和 model_grid_params 字典中定义)
random_state = 0  # 所有模型使用相同的随机种子

# 可视化参数
figsize = (18, 6)  # 图表尺寸
markersize = 3     # 标记大小
linewidth = 1      # 线宽
```

### 使用方式
```
直接运行脚本:
python Model_Selection_v3.py

输出:
1. 控制台输出:
   - 每个窗口的训练进度
   - GridSearchCV 的最优参数和CV得分
   - 每个模型的测试准确率
   - 总训练时间

2. 数据结构:
   - pip.summary_day[0]: 第1天的模型评估汇总表
   - dict_['cum_profit']: 累计盈亏列表
   - dict_['Best_cv_score']: 最优CV得分列表

3. 可视化图表(自动保存):
   - 价格走势图
   - 所有模型准确率曲线
   - 所有模型CV准确率曲线
   - 最优模型CV曲线
   - CV曲线局部放大
   - 盈亏曲线
```

### 输出内容(与原 Notebook 一致)
```
原代码输出方式:

1. 控制台输出:
   - 每个窗口打印:
     "Running GridSearchCV for {model_name}."
     最优参数: Grid.best_params_
     "CV Best Score = {score}"
     "Running training & testing for {model_name}."
     "Accuracy = {acc}"
   
   - 总训练时间:
     "Total Time = {time}"

2. DataFrame 显示(Notebook cell 输出):
   - pip.summary_day[0]: 第1天的评估汇总表
     (如果有多天,则有 summary_day[1], summary_day[2] 等)

3. Matplotlib 图表(自动保存到文件):
   - 价格走势图: Best Ask 和 Best Bid
   - 所有模型准确率曲线
   - 所有模型CV准确率曲线(带颜色区分)
   - 最优模型CV准确率曲线
   - CV准确率局部放大(前250窗口)
   - 最优模型CV准确率局部放大(前250窗口)
   - 盈亏组合图(上:单次盈亏, 下:累计盈亏)

重构版本增强:
- 所有图表自动保存到 outputs/model_selection/figures/ 目录
- 保存格式: PNG (300 DPI 高清)
- 可选择保存 summary DataFrame 到 CSV
- 可选择保存回测结果到 CSV
- 保存完成后显示保存路径
```

## 依赖库版本

```
表格形式:
| 库名 | 版本要求 | 用途 |
|------|----------|------|
| Python | >=3.10 | 运行环境 |
| pandas | >=2.2.0 | 数据处理 |
| numpy | >=1.26.0 | 数值计算 |
| scikit-learn | >=1.4.0 | 机器学习模型和交叉验证 |
| matplotlib | >=3.8.0 | 绘图 |
| seaborn | >=0.13.0 | 高级绘图 |
| tqdm | >=4.66.0 | 进度条 |
```

## 代码规范

### 命名规范
- 模块名: 小写字母+下划线(snake_case)
- 类名: 驼峰命名(PascalCase)
- 函数/方法名: 小写字母+下划线(snake_case)
- 常量: 大写字母+下划线(UPPER_CASE)
- 私有成员: 单下划线前缀(_private_member)

### 注释规范
- 所有公共类、函数必须有 docstring
- Docstring 使用中文,描述功能、参数、返回值
- 关键逻辑必须有行内注释
- 注释面向初学者,解释算法原理和业务逻辑

### 类型提示
- 所有函数参数和返回值必须有类型提示
- 使用 typing 模块的类型(List, Dict, Tuple, Optional 等)

### 日志记录
- 使用 logging 模块
- 日志级别: DEBUG(调试), INFO(流程), WARNING(警告), ERROR(错误)
- 日志格式: `时间 - 模块名 - 级别 - 消息`

## 测试策略

### 单元测试
- 每个模块提供单独的测试函数
- 使用小规模模拟数据验证逻辑
- 覆盖边界条件和异常情况

### 集成测试
- 使用原始数据的子集(前60分钟)进行端到端测试
- 验证输出文件的格式和内容
- 对比原始代码的关键指标(CV得分、准确率等)

### 验收标准
- 所有输出图表与原始 Notebook 一致
- 训练结果的统计指标误差 < 1%
- 回测盈亏曲线趋势一致

## 实现计划(单一脚本)

### 阶段1: 核心功能实现
1. 搭建脚本框架
   - 导入所有依赖库
   - 定义 read_csv 函数
   - 定义 models 和 model_grid_params 字典

2. 实现 Model_Selection 类
   - __init__ 方法(初始化所有成员变量)
   - set_list 和 set_list_day 方法
   - Grid_fit 方法(GridSearchCV)
   - model_fit 方法(训练和评估)
   - pipline 方法(主循环)
   - score_summary 方法(统计汇总)

### 阶段2: 主流程和回测
3. 主执行流程
   - 配置参数
   - 调用 read_csv 加载数据
   - 创建 Model_Selection 实例
   - 执行 pipline 训练
   - 显示 summary_day 结果

4. 回测计算
   - 计算 best_cv_score
   - 计算 cum_profit
   - 完全复刻原代码的盈亏逻辑

### 阶段3: 可视化
5. 绘制所有图表
   - 价格走势图
   - 准确率曲线
   - CV准确率曲线
   - 最优模型曲线
   - 局部放大曲线
   - 盈亏曲线

### 阶段4: 测试和验证
6. 对比验证
   - 对比原 Notebook 的输出结果
   - 验证每个窗口的CV得分
   - 验证准确率统计
   - 验证盈亏计算

7. 文档完善
   - 添加中文注释
   - 编写 README
   - 说明使用方法

## 关键技术点

### API 迁移说明
```
关键 API 变更:

1. GridSearchCV 导入路径
   原代码: from sklearn.grid_search import GridSearchCV
   新代码: from sklearn.model_selection import GridSearchCV
   影响: 导入语句

2. AdaBoostClassifier 的 base_estimator 参数
   原代码: AdaBoostClassifier(base_estimator=DecisionTreeClassifier(), n_estimators=10, random_state=0)
   新代码: AdaBoostClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=0)
   影响: 模型初始化和超参数网格
   
   超参数网格变更:
   原代码:
   'AdaBoostClassifier': {
       "base_estimator__criterion": ["entropy"],
       "base_estimator__max_depth": [None],
       "base_estimator__min_samples_leaf": [3],
       "base_estimator__min_samples_split": [2],
       "base_estimator__max_features": [None]
   }
   
   新代码:
   'AdaBoostClassifier': {
       "estimator__criterion": ["entropy"],
       "estimator__max_depth": [None],
       "estimator__min_samples_leaf": [3],
       "estimator__min_samples_split": [2],
       "estimator__max_features": [None]
   }

3. 其他API保持不变
   - RandomForestClassifier: 无变更
   - ExtraTreesClassifier: 无变更
   - GradientBoostingClassifier: 无变更
   - SVC: 无变更
```

### 性能优化考虑
- GridSearchCV 使用 n_jobs=-1 并行化
- 数据预加载到内存,避免重复 I/O
- 使用 tqdm 显示训练进度
- 考虑使用 joblib 缓存模型训练结果

### 可扩展性设计
- 模型池可通过配置文件扩展
- 支持自定义超参数网格
- 支持多天数据批量处理
- 回测策略可插拔(接口设计)

## 风险和挑战

### 技术风险
- API 兼容性: scikit-learn 版本差异可能导致结果略有不同
  - 缓解: 固定随机种子,使用相同的超参数

- 性能问题: 原始代码在小数据上运行较快,大数据可能需要优化
  - 缓解: 增加并行化,考虑使用增量学习

### 业务风险
- 结果一致性: 重构后结果与原始代码可能有微小差异
  - 缓解: 设定误差容忍度,重点验证趋势而非绝对值

- 可维护性: 代码过度复杂化影响后续维护
  - 缓解: 保持模块简洁,添加充分注释和文档

## 验证方法

### 数值验证
- 对比训练窗口0的CV得分(每个模型)
- 对比训练窗口0的测试准确率(每个模型)
- 对比全部窗口的平均准确率
- 对比回测的累计盈亏最终值

### 视觉验证
- 对比价格走势图的曲线形状
- 对比准确率曲线的走势
- 对比盈亏曲线的趋势

### 日志验证
- 记录每个窗口的最优模型选择
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
- MODEL_SELECTION_N_JOBS: 并行任务数
## 风险和挑战

### 技术风险
- API 兼容性: scikit-learn 版本差异可能导致结果略有不同
  - 缓解: 固定随机种子,使用相同的超参数

- 性能问题: 原始代码在小数据上运行较快,大数据可能需要优化
  - 缓解: 增加并行化,考虑使用增量学习

### 业务风险
- 结果一致性: 重构后结果与原始代码可能有微小差异
  - 缓解: 设定误差容忍度,重点验证趋势而非绝对值

- 可维护性: 代码过度复杂化影响后续维护
  - 缓解: 保持模块简洁,添加充分注释和文档

## 验证方法

### 数值验证
- 对比训练窗口0的CV得分(每个模型)
- 对比训练窗口0的测试准确率(每个模型)
- 对比全部窗口的平均准确率
- 对比回测的累计盈亏最终值

### 视觉验证
- 对比价格走势图的曲线形状
- 对比准确率曲线的走势
- 对比盈亏曲线的趋势

### 日志验证
- 记录每个窗口的最优模型选择
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
- MODEL_SELECTION_N_JOBS: 并行任务数## 风险和挑战

### 技术风险
- API 兼容性: scikit-learn 版本差异可能导致结果略有不同
  - 缓解: 固定随机种子,使用相同的超参数

- 性能问题: 原始代码在小数据上运行较快,大数据可能需要优化
  - 缓解: 增加并行化,考虑使用增量学习

### 业务风险
- 结果一致性: 重构后结果与原始代码可能有微小差异
  - 缓解: 设定误差容忍度,重点验证趋势而非绝对值

- 可维护性: 代码过度复杂化影响后续维护
  - 缓解: 保持模块简洁,添加充分注释和文档

## 验证方法

### 数值验证
- 对比训练窗口0的CV得分(每个模型)
- 对比训练窗口0的测试准确率(每个模型)
- 对比全部窗口的平均准确率
- 对比回测的累计盈亏最终值

### 视觉验证
- 对比价格走势图的曲线形状
- 对比准确率曲线的走势
- 对比盈亏曲线的趋势

### 日志验证
- 记录每个窗口的最优模型选择
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
- MODEL_SELECTION_N_JOBS: 并行任务数
## 风险和挑战

### 技术风险
- API 兼容性: scikit-learn 版本差异可能导致结果略有不同
  - 缓解: 固定随机种子,使用相同的超参数

- 性能问题: 原始代码在小数据上运行较快,大数据可能需要优化
  - 缓解: 增加并行化,考虑使用增量学习

### 业务风险
- 结果一致性: 重构后结果与原始代码可能有微小差异
  - 缓解: 设定误差容忍度,重点验证趋势而非绝对值

- 可维护性: 代码过度复杂化影响后续维护
  - 缓解: 保持模块简洁,添加充分注释和文档

## 验证方法

### 数值验证
- 对比训练窗口0的CV得分(每个模型)
- 对比训练窗口0的测试准确率(每个模型)
- 对比全部窗口的平均准确率
- 对比回测的累计盈亏最终值

### 视觉验证
- 对比价格走势图的曲线形状
- 对比准确率曲线的走势
- 对比盈亏曲线的趋势

### 日志验证
- 记录每个窗口的最优模型选择
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
- MODEL_SELECTION_N_JOBS: 并行任务数## 风险和挑战

### 技术风险
- API 兼容性: scikit-learn 版本差异可能导致结果略有不同
  - 缓解: 固定随机种子,使用相同的超参数

- 性能问题: 原始代码在小数据上运行较快,大数据可能需要优化
  - 缓解: 增加并行化,考虑使用增量学习

### 业务风险
- 结果一致性: 重构后结果与原始代码可能有微小差异
  - 缓解: 设定误差容忍度,重点验证趋势而非绝对值

- 可维护性: 代码过度复杂化影响后续维护
  - 缓解: 保持模块简洁,添加充分注释和文档

## 验证方法

### 数值验证
- 对比训练窗口0的CV得分(每个模型)
- 对比训练窗口0的测试准确率(每个模型)
- 对比全部窗口的平均准确率
- 对比回测的累计盈亏最终值

### 视觉验证
- 对比价格走势图的曲线形状
- 对比准确率曲线的走势
- 对比盈亏曲线的趋势

### 日志验证
- 记录每个窗口的最优模型选择
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
- 记录每个模型的最优超参数
- 验证与原始输出的一致性

## 配置管理

### 默认配置
```
表格形式:
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| LATEST_SEC | 1800 | 训练窗口长度 |
| PRED_SEC | 10 | 预测窗口长度 |
| CV_FOLDS | 5 | 交叉验证折数 |
| RANDOM_STATE | 0 | 随机种子 |
| N_JOBS | -1 | CPU核心数 |
| FIGURE_SIZE | (18, 6) | 图表尺寸 |
| DPI | 100 | 图表分辨率 |
```

### 环境变量支持
- MODEL_SELECTION_OUTPUT_DIR: 输出目录
- MODEL_SELECTION_VERBOSE: 详细程度(0/1/2)
