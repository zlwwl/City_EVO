#!/usr/bin/env python3
"""
正常期交通流量预测主控制脚本

该脚本实现完整的正常期训练和预测流程：
1. 使用2015-2019年数据训练模型，学习正常的交通演变规律
2. 从2023年开始，按学到的正常规律预测未来交通流量
3. 支持多城市、多模式的批量处理

使用方法：
python normal_period_main.py --city London --mode train_and_predict
python normal_period_main.py --city London --mode train_only
python normal_period_main.py --city London --mode predict_only
"""

import argparse
import os
import sys
from pathlib import Path
import time
import json

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

from monthly_data_processor import NormalPeriodMonthlyDataProcessor
from monthly_trainer import NormalPeriodMonthlyTrainer
from predict import NormalPeriodTrafficPredictor

def setup_logging():
    """设置日志记录"""
    import logging
    
    # 创建日志目录
    log_dir = Path("logs/normal_period")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 配置日志
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"normal_period_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def get_city_specific_config(city):
    """获取城市特定配置"""
    city_configs = {
        'London': {
            'normal_start_year': 2015,
            'normal_end_year': 2019,
            'recovery_year': 2023
        },
        'California': {
            'normal_start_year': 2017,
            'normal_end_year': 2019,
            'recovery_year': 2021
        },
        'NewZealand': {
            'normal_start_year': 2013,
            'normal_end_year': 2019,
            'recovery_year': 2021
        }
    }
    return city_configs.get(city, {
        'normal_start_year': 2015,
        'normal_end_year': 2019,
        'recovery_year': 2023
    })

def get_default_config():
    """获取默认配置"""
    return {
        'seq_len': 6,
        'pred_len': 6,
        'n_bootstrap': 5,
        
        # 模型配置
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 2,
        'dropout': 0.1,
        
        # 训练配置
        'num_epochs': 100,
        'batch_size': 32,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'early_stopping_patience': 10,
        
        # 其他配置
        'seed': 42,
        'percentile': 5,
        'no_cuda': False
    }

def train_normal_period_model(city, data_mode, config, logger):
    """训练正常期模型"""
    logger.info(f"开始训练正常期模型: {city} - {data_mode}")
    
    try:
        # 设置文件路径
        flow_path = f"{city}/flow_{data_mode}_monthly.csv"
        node_info_path = f"{city}/node_feature.csv"
        adjacency_path = f"{city}/adj_matrix.npy"
        output_dir = f"NormalPeriod_Data/{city}/{data_mode}"
        
        # 检查文件是否存在
        required_files = [flow_path, node_info_path]
        for file_path in required_files:
            if not Path(file_path).exists():
                raise FileNotFoundError(f"Required file not found: {file_path}")
        
        logger.info(f"文件检查完成，开始数据处理...")
        
        # 1. 数据处理
        processor = NormalPeriodMonthlyDataProcessor(
            data_mode=data_mode,
            flow_path=flow_path,
            node_info_path=node_info_path,
            adjacency_path=adjacency_path,
            output_dir=output_dir,
            n_bootstrap=config['n_bootstrap'],
            seq_len=config['seq_len'],
            pred_len=config['pred_len'],
            normal_start_year=config['normal_start_year'],
            normal_end_year=config['normal_end_year']
        )
        
        data_result = processor.process()
        
        logger.info(f"数据处理完成:")
        logger.info(f"  训练数据: {data_result['train_path']}")
        logger.info(f"  验证数据: {data_result['val_path']}")
        logger.info(f"  正常期: {data_result['normal_period']}")
        logger.info(f"  总样本数: {data_result['total_samples']}")
        
        # 2. 模型训练
        train_config = config.copy()
        train_config['city'] = city
        train_config['mode'] = data_mode
        train_config['normal_period'] = data_result['normal_period']
        
        trainer = NormalPeriodMonthlyTrainer(
            config=train_config,
            pretrained_model_path=None  # 从头开始训练
        )
        
        # 加载数据
        data_info = trainer.load_data(data_result['train_path'], data_result['val_path'])
        
        # 创建模型
        trainer.create_model()
        
        # 设置训练组件
        trainer.setup_training()
        
        # 创建数据加载器
        trainer.create_dataloaders()
        
        # 开始训练
        logger.info(f"开始正常期模型训练...")
        best_val_loss, best_val_mae = trainer.train()
        
        logger.info(f"正常期模型训练完成:")
        logger.info(f"  最佳验证损失: {best_val_loss:.4f}")
        logger.info(f"  最佳验证MAE: {best_val_mae:.2f}")
        logger.info(f"  模型保存路径: {trainer.checkpoint_dir}")
        
        return {
            'success': True,
            'best_val_loss': best_val_loss,
            'best_val_mae': best_val_mae,
            'model_path': trainer.checkpoint_dir / "best_normal_period_model.pt",
            'normal_period': data_result['normal_period']
        }
        
    except Exception as e:
        logger.error(f"正常期模型训练失败: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

def predict_normal_period(city, poi_mode, config, logger):
    """使用正常期模型进行预测"""
    logger.info(f"开始正常期预测: {city} - {poi_mode}")
    
    try:
        # 检查模型是否存在
        peak_model_path = Path(f"NormalPeriod_Monthly/{city}/peak/checkpoints/best_normal_period_model.pt")
        avg_model_path = Path(f"NormalPeriod_Monthly/{city}/average/checkpoints/best_normal_period_model.pt")
        
        if not peak_model_path.exists():
            raise FileNotFoundError(f"Peak model not found: {peak_model_path}")
        if not avg_model_path.exists():
            raise FileNotFoundError(f"Average model not found: {avg_model_path}")
        
        logger.info("正常期模型文件检查完成")
        
        # 创建预测器
        predictor = NormalPeriodTrafficPredictor(
            city=city,
            poi_mode=poi_mode,
            seed=config['seed'],
            percentile=config['percentile'],
            recovery_year=config['recovery_year'],
            normal_period=f"{config['normal_start_year']}-{config['normal_end_year']}"
        )
        
        # 执行预测
        logger.info("开始执行正常期预测...")
        results, output_path = predictor.run()
        
        logger.info(f"正常期预测完成:")
        logger.info(f"  预测记录数: {len(results)}")
        logger.info(f"  预测年份范围: {config['recovery_year']+1} - {config['recovery_year']+predictor.num_years}")
        logger.info(f"  输出文件: {output_path}")
        
        return {
            'success': True,
            'num_predictions': len(results),
            'output_path': output_path,
            'prediction_years': f"{config['recovery_year']+1}-{config['recovery_year']+predictor.num_years}"
        }
        
    except Exception as e:
        logger.error(f"正常期预测失败: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

def run_single_city(city, mode, poi_mode, config, logger):
    """运行单个城市的完整流程"""
    logger.info(f"="*60)
    logger.info(f"开始处理城市: {city}")
    logger.info(f"模式: {mode}")
    logger.info(f"POI模式: {poi_mode}")
    logger.info(f"正常期: {config['normal_start_year']}-{config['normal_end_year']}")
    logger.info(f"恢复年份: {config['recovery_year']}")
    logger.info(f"="*60)
    
    results = {
        'city': city,
        'mode': mode,
        'poi_mode': poi_mode,
        'start_time': time.time(),
        'config': config
    }
    
    try:
        if mode in ['train_and_predict', 'train_only']:
            # 训练阶段
            logger.info("开始训练阶段...")
            
            # 训练peak模型
            logger.info("训练Peak模型...")
            peak_result = train_normal_period_model(city, 'peak', config, logger)
            results['peak_training'] = peak_result
            
            if not peak_result['success']:
                raise Exception(f"Peak模型训练失败: {peak_result['error']}")
            
            # 训练average模型
            logger.info("训练Average模型...")
            avg_result = train_normal_period_model(city, 'average', config, logger)
            results['average_training'] = avg_result
            
            if not avg_result['success']:
                raise Exception(f"Average模型训练失败: {avg_result['error']}")
            
            logger.info("两个模型训练完成!")
        
        if mode in ['train_and_predict', 'predict_only']:
            # 预测阶段
            logger.info("开始预测阶段...")
            
            predict_result = predict_normal_period(city, poi_mode, config, logger)
            results['prediction'] = predict_result
            
            if not predict_result['success']:
                raise Exception(f"预测失败: {predict_result['error']}")
            
            logger.info("预测完成!")
        
        results['success'] = True
        results['end_time'] = time.time()
        results['duration'] = results['end_time'] - results['start_time']
        
        logger.info(f"✅ {city} 处理完成! 耗时: {results['duration']:.2f}秒")
        
    except Exception as e:
        results['success'] = False
        results['error'] = str(e)
        results['end_time'] = time.time()
        results['duration'] = results['end_time'] - results['start_time']
        
        logger.error(f"❌ {city} 处理失败: {str(e)}")
    
    return results

def save_summary_report(all_results, output_dir):
    """保存汇总报告"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # 创建汇总报告
    summary = {
        'timestamp': timestamp,
        'total_cities': len(all_results),
        'successful_cities': len([r for r in all_results if r['success']]),
        'failed_cities': len([r for r in all_results if not r['success']]),
        'total_duration': sum([r['duration'] for r in all_results]),
        'results': all_results
    }
    
    # 保存JSON报告
    json_path = output_dir / f"normal_period_summary_{timestamp}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False, default=str)
    
    # 保存文本报告
    txt_path = output_dir / f"normal_period_summary_{timestamp}.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("正常期交通流量预测汇总报告\n")
        f.write("="*50 + "\n\n")
        f.write(f"生成时间: {timestamp}\n")
        f.write(f"处理城市总数: {summary['total_cities']}\n")
        f.write(f"成功城市数: {summary['successful_cities']}\n")
        f.write(f"失败城市数: {summary['failed_cities']}\n")
        f.write(f"总耗时: {summary['total_duration']:.2f}秒\n\n")
        
        f.write("详细结果:\n")
        f.write("-"*30 + "\n")
        
        for result in all_results:
            f.write(f"\n城市: {result['city']}\n")
            f.write(f"模式: {result['mode']}\n")
            f.write(f"POI模式: {result['poi_mode']}\n")
            f.write(f"状态: {'✅ 成功' if result['success'] else '❌ 失败'}\n")
            f.write(f"耗时: {result['duration']:.2f}秒\n")
            
            if result['success']:
                if 'peak_training' in result:
                    f.write(f"Peak训练MAE: {result['peak_training']['best_val_mae']:.2f}\n")
                if 'average_training' in result:
                    f.write(f"Average训练MAE: {result['average_training']['best_val_mae']:.2f}\n")
                if 'prediction' in result:
                    f.write(f"预测记录数: {result['prediction']['num_predictions']}\n")
                    f.write(f"预测年份: {result['prediction']['prediction_years']}\n")
            else:
                f.write(f"错误信息: {result.get('error', 'Unknown error')}\n")
            
            f.write("-"*30 + "\n")
    
    return json_path, txt_path

def main():
    parser = argparse.ArgumentParser(description='Normal Period Traffic Flow Prediction Main Script')
    
    # 基本参数
    parser.add_argument('--cities', nargs='+', default=['London'], 
                       choices=['London', 'California', 'NewZealand'],
                       help='Cities to process')
    parser.add_argument('--mode', choices=['train_only', 'predict_only', 'train_and_predict'], 
                       default='train_and_predict',
                       help='Processing mode')
    parser.add_argument('--poi_mode', choices=['base', 'update'], default='base',
                       help='POI mode for prediction')
    
    # 模型配置
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of transformer layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # 训练配置
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--early_stopping_patience', type=int, default= 10, help='Early stopping patience')
    
    # 数据配置
    parser.add_argument('--seq_len', type=int, default=6, help='Sequence length (months)')
    parser.add_argument('--pred_len', type=int, default=6, help='Prediction length (months)')
    parser.add_argument('--n_bootstrap', type=int, default=5, help='Bootstrap multiplier')
    
    # 其他配置
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--percentile', type=int, default=5, help='Percentile for negative value replacement')
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging()
    
    # 创建基础配置
    config = get_default_config()
    config.update({
        'seq_len': args.seq_len,
        'pred_len': args.pred_len,
        'n_bootstrap': args.n_bootstrap,
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'early_stopping_patience': args.early_stopping_patience,
        'seed': args.seed,
        'percentile': args.percentile,
        'no_cuda': args.no_cuda
    })
    
    logger.info("正常期交通流量预测主程序启动")
    logger.info(f"处理城市: {args.cities}")
    logger.info(f"处理模式: {args.mode}")
    logger.info(f"POI模式: {args.poi_mode}")
    
    # 处理所有城市
    all_results = []
    
    for city in args.cities:
        # 获取城市特定配置
        city_config = get_city_specific_config(city)
        
        # 合并配置
        final_config = config.copy()
        final_config.update(city_config)
        
        logger.info(f"城市 {city} 配置:")
        logger.info(f"  正常期: {final_config['normal_start_year']}-{final_config['normal_end_year']}")
        logger.info(f"  恢复年份: {final_config['recovery_year']}")
        
        result = run_single_city(city, args.mode, args.poi_mode, final_config, logger)
        all_results.append(result)
    
    # 保存汇总报告
    output_dir = Path("reports/normal_period")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    json_path, txt_path = save_summary_report(all_results, output_dir)
    
    # 打印最终汇总
    successful_cities = [r for r in all_results if r['success']]
    failed_cities = [r for r in all_results if not r['success']]
    
    logger.info("\n" + "="*60)
    logger.info("正常期交通流量预测完成汇总")
    logger.info("="*60)
    logger.info(f"总处理城市数: {len(all_results)}")
    logger.info(f"成功城市数: {len(successful_cities)}")
    logger.info(f"失败城市数: {len(failed_cities)}")
    
    if successful_cities:
        logger.info(f"\n✅ 成功城市: {[r['city'] for r in successful_cities]}")
    
    if failed_cities:
        logger.info(f"\n❌ 失败城市: {[r['city'] for r in failed_cities]}")
        for r in failed_cities:
            logger.info(f"   {r['city']}: {r.get('error', 'Unknown error')}")
    
    logger.info(f"\n📊 汇总报告已保存:")
    logger.info(f"   JSON: {json_path}")
    logger.info(f"   TXT: {txt_path}")
    
    total_time = sum([r['duration'] for r in all_results])
    logger.info(f"\n⏱️  总耗时: {total_time:.2f}秒")
    
    logger.info("\n🎉 正常期交通流量预测主程序完成!")

if __name__ == "__main__":
    main()