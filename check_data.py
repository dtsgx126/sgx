import pandas as pd

df = pd.read_csv('h:/dev/SGX-Full-OrderBook-Tick-Data-Trading-Strategy-master/pipeline/test_build/order_book_3_2014_1_2_UP.csv')

print('=' * 60)
print('数据标签分布检查')
print('=' * 60)

print(f'\n总样本数: {len(df)}')
print(f'整体标签分布:')
print(df['0'].value_counts())
print(f'整体正样本比例: {df["0"].mean():.2%}')

print('\n' + '=' * 60)
print('前100个滚动窗口的测试集标签分布（每个窗口10个样本）')
print('=' * 60)

for i in range(10):
    start_idx = 1800 + i * 10
    end_idx = start_idx + 10
    test_samples = df['0'][start_idx:end_idx]
    label_0 = sum(test_samples == 0)
    label_1 = sum(test_samples == 1)
    ratio = label_1 / 10
    print(f'窗口{i} (样本{start_idx}-{end_idx}): 0={label_0}, 1={label_1} ({ratio:.0%})')
