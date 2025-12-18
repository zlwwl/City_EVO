#!/usr/bin/env python3
"""
滚动预测验证脚本 (London 2015-2023)

功能：
1. 使用 2015-2021 年数据重新训练模型 (Peak 和 Average)。
2. 使用滚动预测方法预测 2022-2023 年数据。
   (2022年预测使用真实历史，2023年预测使用2022年的预测值作为历史输入)
3. 计算预测结果与真实数据的误差 (RMSE, MAE, MAPE)。

目录结构假设：
- 代码位于: .../流量文件/
- 数据位于: .../data/  (即代码目录的同级目录)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import argparse
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# --- 路径配置 ---
# 获取当前脚本所在目录 (流量文件)
CURRENT_DIR = Path(__file__).resolve().parent

# 将当前目录添加到 sys.path 以确保能导入同目录下的模块
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

# 确定数据目录位置
# 优先查找 ../data (同级目录)，其次查找 ./data (子目录)
if (CURRENT_DIR.parent / "data").exists():
    DATA_ROOT = CURRENT_DIR.parent / "data"
elif (CURRENT_DIR / "data").exists():
    DATA_ROOT = CURRENT_DIR / "data"
else:
    # 如果都找不到，默认使用相对路径 data，并打印警告
    DATA_ROOT = Path("data")
    print(f"警告: 未自动检测到 data 目录，默认使用相对路径: {DATA_ROOT.absolute()}")

print(f"代码目录: {CURRENT_DIR}")
print(f"数据目录: {DATA_ROOT}")

# 验证工作区 (生成在代码目录下)
VALIDATION_DIR = CURRENT_DIR / "Validation_Workspace"

# 导入模块 (需要在路径设置之后)
try:
    from monthly_data_processor import NormalPeriodMonthlyDataProcessor
    from monthly_trainer import NormalPeriodMonthlyTrainer
    from predict import TrafficPredictor
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 'monthly_data_processor.py', 'monthly_trainer.py', 'predict.py' 在同一目录下。")
    sys.exit(1)

# 全局配置
CITY = 'London'
TRAIN_START = 2015
TRAIN_END = 2021
VAL_START = 2022
VAL_END = 2023

class ValidationPredictor(TrafficPredictor):
    """
    继承 TrafficPredictor，重写路径配置以加载本次验证训练的模型
    """
    def __init__(self, city, node_feature_file, output_dir, seed=42, percentile=5, 
                 recovery_year=2021):
        # 强制 recovery_year 为 2021，这样预测将从 2022 开始
        super().__init__(city, node_feature_file, output_dir, seed, percentile, 
                         recovery_year=recovery_year, 
                         normal_period=f"{TRAIN_START}-{TRAIN_END}")
        
        # 修正预测结束年份为 2023
        self.end_predict_year = VAL_END
        self.num_years = self.end_predict_year - self.start_predict_year + 1

    def setup_file_paths(self):
        """重写路径，指向验证专用的模型目录和正确的数据目录"""
        # 模型路径指向 Validation_Workspace (在代码目录下)
        self.peak_model_path = VALIDATION_DIR / self.city / "peak" / "checkpoints" / "best_normal_period_model.pt"
        self.avg_model_path = VALIDATION_DIR / self.city / "average" / "checkpoints" / "best_normal_period_model.pt"
        
        # 数据路径使用全局检测到的 DATA_ROOT
        self.flow_path_peak = DATA_ROOT / self.city / "flow_peak_monthly.csv"
        self.flow_path_avg = DATA_ROOT / self.city / "flow_average_monthly.csv"
        self.adjacency_path = DATA_ROOT / self.city / "adj_matrix.npy"
        
        self.output_dir.mkdir(parents=True, exist_ok=True)

def train_validation_models():
    """使用 2015-2021 数据训练模型"""
    print(f"\n{'='*20} 阶段 1: 训练验证模型 ({TRAIN_START}-{TRAIN_END}) {'='*20}")
    
    modes = ['peak', 'average']
    
    for mode in modes:
        print(f"\n正在训练 {mode} 模式...")
        
        # 1. 数据处理
        # 临时覆盖输出目录到验证文件夹
        process_output_dir = VALIDATION_DIR / "Data" / CITY / mode
        
        # 构建源文件路径
        flow_path = DATA_ROOT / CITY / f"flow_{mode}_monthly.csv"
        node_info_path = DATA_ROOT / CITY / "node_feature.csv"
        adjacency_path = DATA_ROOT / CITY / "adj_matrix.npy"
        
        if not flow_path.exists():
            print(f"错误: 找不到流量文件: {flow_path}")
            return

        processor = NormalPeriodMonthlyDataProcessor(
            data_mode=mode,
            flow_path=str(flow_path),
            node_info_path=str(node_info_path),
            adjacency_path=str(adjacency_path),
            output_dir=process_output_dir,
            n_bootstrap=5, # 保持与原配置一致
            seq_len=6,
            pred_len=6,
            normal_start_year=TRAIN_START,
            normal_end_year=TRAIN_END,
            city=CITY
        )
        
        data_result = processor.process()
        
        # 2. 模型配置与训练
        config = {
            'city': CITY,
            'mode': mode,
            'normal_period': f"{TRAIN_START}-{TRAIN_END}",
            'd_model': 256,
            'num_heads': 8,
            'num_layers': 2,
            'dropout': 0.1,
            'num_epochs': 50, # 验证演示使用50轮，实际可调大
            'batch_size': 32,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'early_stopping_patience': 10,
            'no_cuda': False
        }
        
        # 初始化训练器
        trainer = NormalPeriodMonthlyTrainer(config)
        
        # 强制修改训练器的输出目录到 Validation_Workspace
        trainer.output_dir = VALIDATION_DIR / CITY / mode
        trainer.checkpoint_dir = trainer.output_dir / "checkpoints"
        trainer.results_dir = trainer.output_dir / "results"
        trainer.plots_dir = trainer.output_dir / "plots"
        
        # --- 修复部分：创建所有必要的目录 ---
        trainer.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        trainer.results_dir.mkdir(parents=True, exist_ok=True) # 新增：创建 results 目录
        trainer.plots_dir.mkdir(parents=True, exist_ok=True)   # 新增：创建 plots 目录
        
        # 加载数据并训练
        trainer.load_data(data_result['train_path'], data_result['val_path'])
        trainer.create_model()
        trainer.setup_training()
        trainer.create_dataloaders()
        trainer.train()

def run_rolling_prediction():
    """执行 2022-2023 的滚动预测"""
    print(f"\n{'='*20} 阶段 2: 执行滚动预测 ({VAL_START}-{VAL_END}) {'='*20}")
    
    node_feature_file = DATA_ROOT / CITY / "node_feature.csv"
    
    # 使用修改后的 ValidationPredictor
    # 注意：recovery_year=2021 意味着预测从 2021+1=2022 开始
    predictor = ValidationPredictor(
        city=CITY,
        node_feature_file=str(node_feature_file),
        output_dir=VALIDATION_DIR / "Predictions",
        seed=42,
        percentile=5,
        recovery_year=2021 
    )
    
    results, output_path = predictor.run()
    return pd.DataFrame(results)

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    # MAPE (避免除零)
    mask = y_true != 0
    if np.sum(mask) > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = 0.0
    
    return rmse, mae, mape

def evaluate_results(pred_df):
    """对比预测结果与真实数据"""
    print(f"\n{'='*20} 阶段 3: 误差评估 {'='*20}")
    
    # 加载真实数据
    peak_file = DATA_ROOT / CITY / "flow_peak_monthly.csv"
    avg_file = DATA_ROOT / CITY / "flow_average_monthly.csv"
    
    peak_true = pd.read_csv(peak_file, index_col=0)
    avg_true = pd.read_csv(avg_file, index_col=0)
    peak_true.index = pd.to_datetime(peak_true.index)
    avg_true.index = pd.to_datetime(avg_true.index)
    
    years = [2022, 2023]
    modes = ['peak', 'average']
    
    metrics_summary = []
    
    for mode in modes:
        print(f"\n--- {mode.upper()} 模式评估 ---")
        true_df_full = peak_true if mode == 'peak' else avg_true
        
        for year in years:
            # 1. 获取该年份的真实数据
            
            # 从真实数据中提取该年的所有月份
            year_mask = true_df_full.index.year == year
            year_true_monthly = true_df_full[year_mask]
            
            if year_true_monthly.empty:
                print(f"警告: 缺失 {year} 年真实数据")
                continue
            
            # 2. 根据 predict.py 的逻辑计算年度 Ground Truth
            if mode == 'peak':
                # 取该年所有月份的最大值
                y_true_nodes = year_true_monthly.max(axis=0).values
            else:
                # 取该年最后3个月的平均值
                if len(year_true_monthly) >= 3:
                    y_true_nodes = year_true_monthly.iloc[-3:].mean(axis=0).values
                else:
                    y_true_nodes = year_true_monthly.mean(axis=0).values
            
            # 3. 获取预测数据
            year_pred_df = pred_df[pred_df['year'] == year]
            
            # 确保节点顺序对齐
            aligned_preds = []
            aligned_trues = []
            
            # 遍历所有在真实数据中存在的节点
            for col in true_df_full.columns:
                origin_id = str(col)
                # 在预测结果中查找该节点
                node_pred = year_pred_df[year_pred_df['node_id'] == origin_id]
                
                if not node_pred.empty:
                    pred_val = node_pred[mode].values[0]
                    # 获取对应的真实值索引
                    col_idx = true_df_full.columns.get_loc(col)
                    true_val = y_true_nodes[col_idx]
                    
                    if not np.isnan(true_val):
                        aligned_preds.append(pred_val)
                        aligned_trues.append(true_val)
            
            y_pred = np.array(aligned_preds)
            y_true = np.array(aligned_trues)
            
            # 计算指标
            rmse, mae, mape = calculate_metrics(y_true, y_pred)
            
            print(f"年份 {year}: RMSE={rmse:.4f}, MAE={mae:.4f}, MAPE={mape:.2f}%")
            
            metrics_summary.append({
                'City': CITY,
                'Mode': mode,
                'Year': year,
                'RMSE': rmse,
                'MAE': mae,
                'MAPE': mape
            })
            
    # 保存评估报告
    metrics_df = pd.DataFrame(metrics_summary)
    report_path = VALIDATION_DIR / "validation_metrics.csv"
    metrics_df.to_csv(report_path, index=False)
    print(f"\n评估报告已保存至: {report_path}")
    print(metrics_df)

def main():
    # 检查数据目录是否存在
    if not DATA_ROOT.exists():
        print(f"错误: 找不到数据目录: {DATA_ROOT}。")
        print("请检查目录结构，确保 'data' 文件夹位于代码文件夹的同级目录或子目录。")
        return

    # 清理旧的验证工作区 (可选)
    if VALIDATION_DIR.exists():
        try:
            shutil.rmtree(VALIDATION_DIR)
        except Exception as e:
            print(f"警告: 无法清理旧工作区: {e}")
    
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    try:
        # 1. 训练
        train_validation_models()
        
        # 2. 预测
        pred_df = run_rolling_prediction()
        
        # 3. 评估
        evaluate_results(pred_df)
        
        print("\n验证流程全部完成。")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n程序执行出错: {e}")

if __name__ == "__main__":
    main()