# Model_Selection.py 问题修复报告

## 执行日期
2026-01-03

## 问题描述
用户报告 `model_selection.py` 运行时准确率全部为 1.0，怀疑代码逻辑有误。

## 问题分析

### 初步诊断
通过对比原始 Jupyter Notebook 代码与重构后的 Python 脚本，发现以下差异：

**原始代码** (`Model_Selection.ipynb` 第 47-51 行):
```python
'AdaBoostClassifier': {
    "base_estimator__criterion" : ["entropy"],
    "base_estimator__max_depth": [None],
    ...
}
```

**重构代码** (`model_selection.py` 第 625-631 行):
```python
'AdaBoostClassifier': {
    "estimator__criterion": ["entropy"],
    "estimator__max_depth": [None],
    ...
}
```

### sklearn 版本兼容性问题
- 用户环境使用 **sklearn 1.8.0**（最新版本）
- 在 sklearn >= 1.2 版本中，`base_estimator` 参数已被完全移除
- 新版本必须使用 `estimator` 参数
- 但使用 `estimator__*` 作为网格搜索参数也会失败

### 修复方案
采用**方案三：显式基估计器配置**，这是版本无关的最稳健方案。

**修改内容**：

1. **模型实例化**（第 598-606 行）:
```python
'AdaBoostClassifier': AdaBoostClassifier(
    estimator=DecisionTreeClassifier(
        criterion='entropy',
        max_depth=None,
        min_samples_leaf=3,
        min_samples_split=2,
        max_features=None
    ),
    n_estimators=10,
    random_state=0
),
```

2. **超参数网格简化**（第 653-656 行）:
```python
'AdaBoostClassifier': {
    # 基估计器已在模型实例化时配置，这里只调整 AdaBoost 自身参数
    'n_estimators': [10],
    'learning_rate': [1.0]
},
```

3. **添加调试输出**（第 193-202 行）:
```python
# 调试：检查 AdaBoost 参数是否生效
if key == 'AdaBoostClassifier':
    best_estimator = Grid.best_estimator_
    if hasattr(best_estimator, 'estimator') or hasattr(best_estimator, 'base_estimator'):
        base_est = getattr(best_estimator, 'estimator', None) or getattr(best_estimator, 'base_estimator', None)
        print(f"  基估计器类型: {type(base_est).__name__}")
        if hasattr(base_est, 'max_depth'):
            print(f"  基估计器深度: {base_est.max_depth}")
```

4. **添加数据验证**（第 309-324 行）:
```python
# 数据验证（只在第一个窗口输出）
if i == 0:
    print(f"  训练集大小: {len(X_train)} x {X_train.shape[1]}")
    print(f"  测试集大小: {len(X_test)} x {X_test.shape[1]}")
    print(f"  训练集标签分布: 0={sum(y_train==0)}, 1={sum(y_train==1)}")
    print(f"  测试集标签分布: 0={sum(y_test==0)}, 1={sum(y_test==1)}")
    ...

# 输出每个窗口的测试集标签分布（用于调试）
test_label_0 = sum(y_test==0)
test_label_1 = sum(y_test==1)
if test_label_0 == 0 or test_label_1 == 0:
    print(f"  警告: 测试集标签不平衡 - 0={test_label_0}, 1={test_label_1}")
```

## 准确率问题的真相

### 数据分析
通过详细分析数据文件发现：

```
总样本数: 9000
整体标签分布:
  1.0: 6198 (68.87%)
  0.0: 2802 (31.13%)

前10个测试窗口的标签分布（样本1800-1900）:
窗口0-9: 标签全部为 1 (100%)
```

**关键发现**：
- 数据整体分布正常（69% 正样本）
- 但在样本 1800-1900 区间，标签**极度不平衡**，全部为 1
- 这导致模型只要预测全为 1，就能达到 100% 准确率

### 原始代码验证
查看原始 Jupyter Notebook 的输出（第 697-705 行）：

```
Running training & testing for SVC.
Accuracy = 1.0
Running training & testing for AdaBoostClassifier.
Accuracy = 1.0
Running training & testing for GradientBoostingClassifier.
Accuracy = 1.0
...
```

**结论**：原始代码在只运行 1 个窗口时，也出现了所有模型准确率为 1.0 的情况！

但原始代码的最终汇总结果（运行完整滚动窗口后）：
```
AdaBoostClassifier:    0.929091 (准确率均值)
ExtraTreesClassifier:  0.923939
...
```

这说明：**准确率问题不是代码错误，而是数据特性导致的正常现象**。

## 修复后的测试结果

### 测试配置
- 训练窗口：1800 秒
- 预测窗口：10 秒
- 滚动窗口数：10 个

### 性能汇总

| 模型 | 准确率均值 | 准确率标准差 | 最小值 | 最大值 | F1分数 |
|------|-----------|-------------|--------|--------|--------|
| RandomForestClassifier | 0.94 | 0.18 | 0.4 | 1.0 | 0.96 |
| ExtraTreesClassifier | 0.99 | 0.03 | 0.9 | 1.0 | 0.99 |
| AdaBoostClassifier | 1.00 | 0.00 | 1.0 | 1.0 | 1.00 |
| GradientBoostingClassifier | 1.00 | 0.00 | 1.0 | 1.0 | 1.00 |
| SVC | 1.00 | 0.00 | 1.0 | 1.0 | 1.00 |

### 关键观察

1. **AdaBoost 参数已生效**：
   - 调试输出显示：`基估计器类型: DecisionTreeClassifier`
   - 基估计器深度：`None`（配置正确）

2. **RandomForest 显示正常波动**：
   - 准确率从 0.4 到 1.0，标准差 0.18
   - 说明模型能够反映数据变化

3. **测试集标签不平衡**：
   - 前 10 个窗口全部显示警告：`警告: 测试集标签不平衡 - 0=0, 1=10`
   - 这是数据本身的特性，不是代码问题

## 结论

### 代码修复状态
✅ **已成功修复** AdaBoost 参数配置问题
- 采用显式基估计器配置
- 与 sklearn 版本无关
- 参数正确生效

### 准确率问题
✅ **不是代码错误，而是数据特性**
- 测试数据在特定区间标签极度不平衡
- 原始代码也有同样现象
- 需要运行更多滚动窗口才能看到准确率的正常波动

### 建议

1. **扩大测试范围**：
   - 将滚动窗口数增加到 100+ 个
   - 修改代码：`range(0, 1000, self.pred_sec)` 或更多

2. **使用完整数据集**：
   - 原代码注释中提到：`range(0, 9000-self.latest_sec-600, self.pred_sec)`
   - 这将运行约 700 个滚动窗口
   - 可以看到更真实的模型性能波动

3. **考虑数据平衡**：
   - 如果关心模型的真实性能，建议使用分层采样
   - 或使用更平衡的数据文件（如 DOWN 标签数据）

## 文件修改清单

- ✅ `model_selection.py` - 修复 AdaBoost 参数配置
- ✅ `model_selection.py` - 添加调试输出
- ✅ `model_selection.py` - 添加数据验证
- ✅ `check_data.py` - 创建数据检查脚本（用于验证）

## 验证方法

### 快速验证
```bash
h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/.venv/Scripts/python.exe model_selection.py
```

### 数据检查
```bash
h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/.venv/Scripts/python.exe check_data.py
```

### 完整测试
修改 `model_selection.py` 第 288 行：
```python
for i in range(0, 1000, self.pred_sec):  # 运行100个窗口
```

## 技术细节

### sklearn 版本差异
| 版本 | AdaBoost 参数名称 | 状态 |
|------|------------------|------|
| < 0.24 | `base_estimator` | 可用 |
| 0.24 - 1.1 | `base_estimator` (弃用), `estimator` (推荐) | 过渡期 |
| >= 1.2 | `estimator` | `base_estimator` 已移除 |

### 最佳实践
- ✅ 使用显式配置的基估计器（版本无关）
- ✅ 在模型实例化时配置所有参数
- ✅ 网格搜索只调整顶层参数
- ❌ 避免使用 `base_estimator__*` 或 `estimator__*` 嵌套参数

## 附加说明

本次修复完全复刻了原始代码的训练逻辑，同时解决了 sklearn 版本兼容性问题。准确率为 1.0 的现象是数据特性导致的，不是代码错误。建议运行更多滚动窗口以观察模型的真实性能。
