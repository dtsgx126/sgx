def generate_precision_1_chart(pip: Model_Selection) -> None:
    """
    生成预测为1时真正为1的准确率图表
    
    参数:
        pip: 训练完成的Model_Selection实例
    """
    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")
    
    # 设置绘图风格
    sns.set_style("whitegrid")
    
    # 生成预测为1时真正为1的准确率图
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b']
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 1', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'precision_1_chart.png')}")
    
    # 生成预测为0时真正为0的准确率图
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.precision_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 0', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'precision_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'precision_0_chart.png')}")
    
    # 生成预测为1的个数图
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_1_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 1', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'pred_count_1_chart.png')}")
    
    # 生成预测为0的个数图
    plt.figure(figsize=(18, 6))
    for index, key in enumerate(pip.keys):
        plt.plot(np.array(pip.pred_count_0_day[key])[0], '-o', label=key, 
                color=color_[index], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 0', size=15)
    plt.savefig(os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.join(OUTPUT_DIR, 'pred_count_0_chart.png')}")


def save_model_results_to_csv(pip: Model_Selection) -> None:
    """
    保存模型运行结果到CSV文件
    
    参数:
        pip: 训练完成的Model_Selection实例
    """
    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")
    
    # 保存每个模型的详细结果
    for key in pip.keys:
        # 创建DataFrame存储每个模型的滚动窗口结果
        results_df = pd.DataFrame({
            'Rolling_Window_Index': range(len(pip.precision_1_day[key][0])),
            'CV_Accuracy': np.array(pip.cv_acc_day[key])[0],
            'Test_Accuracy': np.array(pip.acc_day[key])[0],
            'F1_Score': np.array(pip.fscore_day[key])[0],
            'Precision_1': np.array(pip.precision_1_day[key])[0],
            'Precision_0': np.array(pip.precision_0_day[key])[0],
            'Pred_Count_1': np.array(pip.pred_count_1_day[key])[0],
            'Pred_Count_0': np.array(pip.pred_count_0_day[key])[0]
        })
        
        # 保存到CSV文件
        csv_path = os.path.join(OUTPUT_DIR, f'{key}_detailed_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"  保存 {key} 详细结果: {csv_path}")
    
    # 保存所有模型的汇总结果
    all_results = []
    for key in pip.keys:
        model_results = {
            'Model': key,
            'CV_Accuracy_Mean': np.mean(pip.cv_acc_day[key][0]),
            'Test_Accuracy_Mean': np.mean(pip.acc_day[key][0]),
            'F1_Score_Mean': np.mean(pip.fscore_day[key][0]),
            'Precision_1_Mean': np.mean(pip.precision_1_day[key][0]),
            'Precision_0_Mean': np.mean(pip.precision_0_day[key][0]),
            'Pred_Count_1_Mean': np.mean(pip.pred_count_1_day[key][0]),
            'Pred_Count_0_Mean': np.mean(pip.pred_count_0_day[key][0])
        }
        all_results.append(model_results)
    
    all_results_df = pd.DataFrame(all_results)
    all_results_path = os.path.join(OUTPUT_DIR, 'all_models_summary.csv')
    all_results_df.to_csv(all_results_path, index=False)
    print(f"  保存所有模型汇总结果: {all_results_path}")
    
    # 保存完整的滚动窗口数据
    for key in pip.keys:
        # 保存完整的滚动窗口数据
        window_data = []
        for i in range(len(pip.precision_1_day[key][0])):
            window_data.append({
                'Rolling_Window': i,
                'Model': key,
                'CV_Accuracy': pip.cv_acc_day[key][0][i],
                'Test_Accuracy': pip.acc_day[key][0][i],
                'F1_Score': pip.fscore_day[key][0][i],
                'Precision_1': pip.precision_1_day[key][0][i],
                'Precision_0': pip.precision_0_day[key][0][i],
                'Pred_Count_1': pip.pred_count_1_day[key][0][i],
                'Pred_Count_0': pip.pred_count_0_day[key][0][i]
            })
        
        window_df = pd.DataFrame(window_data)
        window_path = os.path.join(OUTPUT_DIR, f'{key}_rolling_window_data.csv')
        window_df.to_csv(window_path, index=False)
        print(f"  保存 {key} 滚动窗口数据: {window_path}")


def plot_from_csv(csv_file_path: str, output_dir: str = './output/', model_name: str = 'Model') -> None:
    """
    从CSV文件绘制结果图
    
    参数:
        csv_file_path: CSV文件路径
        output_dir: 输出目录
        model_name: 模型名称
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 读取CSV文件
    df = pd.read_csv(csv_file_path)
    
    # 设置绘图风格
    sns.set_style("whitegrid")
    
    # 生成预测为1时真正为1的准确率图
    if 'Precision_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 1', size=15)
        plt.title(f'Precision for 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成精度1图表: {os.path.join(output_dir, f'{model_name}_precision_1_chart.png')}")
    
    # 生成预测为0时真正为0的准确率图
    if 'Precision_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Precision_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Precision for 0', size=15)
        plt.title(f'Precision for 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_precision_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成精度0图表: {os.path.join(output_dir, f'{model_name}_precision_0_chart.png')}")
    
    # 生成预测为1的个数图
    if 'Pred_Count_1' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_1'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 1', size=15)
        plt.title(f'Predicted Count 1 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成预测为1个数图表: {os.path.join(output_dir, f'{model_name}_pred_count_1_chart.png')}")
    
    # 生成预测为0的个数图
    if 'Pred_Count_0' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Pred_Count_0'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Predicted Count 0', size=15)
        plt.title(f'Predicted Count 0 - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成预测为0个数图表: {os.path.join(output_dir, f'{model_name}_pred_count_0_chart.png')}")
    
    # 生成准确率图
    if 'Test_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['Test_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('Test Accuracy', size=15)
        plt.title(f'Test Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成准确率图表: {os.path.join(output_dir, f'{model_name}_test_accuracy_chart.png')}")
    
    # 生成F1分数图
    if 'F1_Score' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['F1_Score'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('F1 Score', size=15)
        plt.title(f'F1 Score - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_f1_score_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成F1分数图表: {os.path.join(output_dir, f'{model_name}_f1_score_chart.png')}")
    
    # 生成交叉验证准确率图
    if 'CV_Accuracy' in df.columns:
        plt.figure(figsize=(18, 6))
        plt.plot(df['CV_Accuracy'], '-o', label=f'{model_name}', lw=1, markersize=3)
        plt.legend(loc=0)
        plt.xlabel('Rolling Window Index', size=15)
        plt.ylabel('CV Accuracy', size=15)
        plt.title(f'CV Accuracy - {model_name}', size=15)
        plt.savefig(os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  从CSV生成CV准确率图表: {os.path.join(output_dir, f'{model_name}_cv_accuracy_chart.png')}")


def plot_all_models_from_csv(detailed_results_dir: str = './output/', output_dir: str = './output/') -> None:
    """
    从所有模型的CSV文件绘制综合结果图
    
    参数:
        detailed_results_dir: 包含详细结果CSV文件的目录
        output_dir: 输出目录
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 搜索所有模型的详细结果CSV文件
    import glob
    csv_files = glob.glob(os.path.join(detailed_results_dir, '*_detailed_results.csv'))
    
    if not csv_files:
        print(f"未找到详细结果CSV文件在目录: {detailed_results_dir}")
        return
    
    # 设置绘图风格
    sns.set_style("whitegrid")
    
    # 读取所有模型数据并绘制综合图
    model_data = {}
    for csv_file in csv_files:
        model_name = os.path.basename(csv_file).replace('_detailed_results.csv', '')
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    # 绘制预测为1时真正为1的准确率对比图
    plt.figure(figsize=(18, 6))
    color_ = ['r', 'orange', 'y', 'g', 'b', 'purple', 'pink', 'gray', 'olive', 'cyan']
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Precision_1'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 1', size=15)
    plt.title('Precision for 1 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_precision_1_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型精度1对比图: {os.path.join(output_dir, 'all_models_precision_1_comparison.png')}")
    
    # 绘制预测为0时真正为0的准确率对比图
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Precision_0'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Precision for 0', size=15)
    plt.title('Precision for 0 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_precision_0_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型精度0对比图: {os.path.join(output_dir, 'all_models_precision_0_comparison.png')}")
    
    # 绘制预测为1的个数对比图
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Pred_Count_1'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 1', size=15)
    plt.title('Predicted Count 1 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_pred_count_1_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型预测为1个数对比图: {os.path.join(output_dir, 'all_models_pred_count_1_comparison.png')}")
    
    # 绘制预测为0的个数对比图
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Pred_Count_0'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Predicted Count 0', size=15)
    plt.title('Predicted Count 0 - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_pred_count_0_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型预测为0个数对比图: {os.path.join(output_dir, 'all_models_pred_count_0_comparison.png')}")
    
    # 绘制准确率对比图
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['Test_Accuracy'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('Test Accuracy', size=15)
    plt.title('Test Accuracy - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_test_accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型准确率对比图: {os.path.join(output_dir, 'all_models_test_accuracy_comparison.png')}")
    
    # 绘制F1分数对比图
    plt.figure(figsize=(18, 6))
    for idx, (model_name, df) in enumerate(model_data.items()):
        plt.plot(df['F1_Score'], '-o', label=model_name, 
                color=color_[idx % len(color_)], lw=1, markersize=3)
    plt.legend(loc=0)
    plt.xlabel('Rolling Window Index', size=15)
    plt.ylabel('F1 Score', size=15)
    plt.title('F1 Score - All Models Comparison', size=15)
    plt.savefig(os.path.join(output_dir, 'all_models_f1_score_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  保存所有模型F1分数对比图: {os.path.join(output_dir, 'all_models_f1_score_comparison.png')}")
