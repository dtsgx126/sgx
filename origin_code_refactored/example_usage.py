"""
示例脚本：展示如何使用转译后的模块

功能:
    演示订单簿重构和特征工程的基本用法
    
使用方法:
    python example_usage.py
"""
from pathlib import Path
from data_transformation import OrderBookTransformer, TrainTestBuilder


def example_order_book_transformation():
    """
    示例1: 订单簿重构
    """
    print("=" * 80)
    print("示例1: 订单簿重构")
    print("=" * 80)
    
    # 初始化转换器（3档订单簿）
    transformer = OrderBookTransformer(best_price_number=3)
    
    # 执行转换
    # 注意：需要替换为实际的数据路径
    try:
        output_file = transformer.transform(
            year=2014,
            month=1,
            day=2,
            path='/path/to/your/data/CN_Futures_',  # 替换为实际路径
            series='CNF14',
            output_dir='outputs/order_books'
        )
        print(f"\n✅ 订单簿快照已保存至: {output_file}")
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        print("请确保数据文件存在并更新路径")


def example_feature_engineering():
    """
    示例2: 特征工程
    """
    print("\n" + "=" * 80)
    print("示例2: 特征工程")
    print("=" * 80)
    
    # 初始化构建器
    builder = TrainTestBuilder(
        orderbook_depth=3,
        traded_time=600  # 10分钟预测窗口
    )
    
    # 构建特征
    # 注意：需要先执行订单簿重构
    try:
        feature_paths = builder.build_features(
            month=1,
            day=2,
            output_dir='outputs/features'
        )
        
        print(f"\n✅ 特征矩阵已保存:")
        print(f"   上午时段: {feature_paths['UP']}")
        print(f"   下午时段: {feature_paths['DOWN']}")
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        print("请先执行订单簿重构生成快照文件")


def check_environment():
    """
    检查运行环境
    """
    print("检查运行环境...")
    
    import sys
    print(f"Python版本: {sys.version}")
    
    try:
        import pandas as pd
        import numpy as np
        import tqdm
        print(f"pandas版本: {pd.__version__}")
        print(f"numpy版本: {np.__version__}")
        print(f"tqdm版本: {tqdm.__version__}")
        print("✅ 依赖库检查通过")
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    return True


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("Origin Code Refactored - 使用示例")
    print("=" * 80 + "\n")
    
    # 检查环境
    if not check_environment():
        exit(1)
    
    print("\n" + "=" * 80)
    print("注意事项:")
    print("=" * 80)
    print("1. 请确保已安装所有依赖: pip install -r requirements.txt")
    print("2. 将示例中的数据路径替换为实际路径")
    print("3. 订单簿重构需要先执行才能进行特征工程")
    print("4. 处理大文件时请注意内存占用")
    print("=" * 80 + "\n")
    
    # 运行示例（注释掉以避免文件不存在错误）
    # example_order_book_transformation()
    # example_feature_engineering()
    
    print("\n提示：取消注释上面的函数调用并提供正确的数据路径即可运行示例")
