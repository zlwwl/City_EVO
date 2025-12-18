import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import json
from pathlib import Path
import os
import argparse
import sys
from models import STTransformer

class ModelTrainer:
    """模型训练器类 - 支持多城市训练"""
    
    def __init__(self, model, data_dict, config):
        """
        初始化训练器
        
        参数:
            model: ST-Transformer模型实例
            data_dict: 包含数据加载器和特征的字典
            config: 训练配置参数
        """
        self.model = model
        self.data_dict = data_dict
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_cuda', True) else 'cpu')
        
        # 从data_dict获取城市和模式信息
        self.city = data_dict.get('city', config.get('city', 'unknown'))
        self.data_mode = data_dict.get('data_mode', config.get('mode', 'unknown'))
        
        # 创建时间戳用于保存文件
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # 创建基于城市和模式的目录
        self.setup_directories()
        
        # 设置优化器和损失函数
        self.setup_training()
        
        # 准备模型
        self.prepare_model()
        
        # 记录训练损失
        self.train_losses = []
        self.val_losses = []
        
        print(f"初始化训练器完成")
        print(f"城市: {self.city}")
        print(f"模式: {self.data_mode}")
        print(f"设备: {self.device}")
    
    def setup_directories(self):
        """创建基于城市和模式的目录结构"""
        # 主目录 - Daily/城市/模式 的结构
        self.output_dir = Path(f"Daily/{self.city}/{self.data_mode}")
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # 子目录
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
        
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
        
        # 保存配置文件
        config_path = self.output_dir / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)
        
        print(f"创建训练输出目录: {self.output_dir}")
        print(f"  检查点目录: {self.checkpoint_dir}")
        print(f"  结果目录: {self.results_dir}")
        print(f"  图表目录: {self.plots_dir}")
    
    def prepare_model(self):
        """准备模型，包括移动到GPU和设置标准化参数"""
        self.model.to(self.device)
        self.model.set_standardization_params(
            self.data_dict['flow_mean'], 
            self.data_dict['flow_std']
        )
        
        # 保存标准化参数供损失计算使用
        self.flow_mean = torch.tensor(self.data_dict['flow_mean'], dtype=torch.float32, device=self.device)
        self.flow_std = torch.tensor(self.data_dict['flow_std'], dtype=torch.float32, device=self.device)
        
        # 计算模型参数数量
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"模型准备完成")
        print(f"  总参数数量: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  标准化参数: mean={self.data_dict['flow_mean']:.3f}, std={self.data_dict['flow_std']:.3f}")
        
    def setup_training(self):
        """设置训练组件"""
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 0.001),
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=self.config.get('lr_patience', 5),
            verbose=True
        )
        
        print(f"训练组件设置完成")
        print(f"  学习率: {self.config.get('learning_rate', 0.001)}")
        print(f"  权重衰减: {self.config.get('weight_decay', 1e-4)}")
        print(f"  早停耐心: {self.config.get('early_stopping_patience', 10)}")
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        train_loader = self.data_dict['train_loader']
        
        for batch_data in tqdm(train_loader, desc=f"Training {self.city}-{self.data_mode}"):
            # 解包数据
            batch_x, batch_time, batch_y = batch_data
            
            # 移动数据到设备
            batch_x = batch_x.to(self.device)
            batch_time = batch_time.to(self.device)
            batch_y = batch_y.to(self.device)
            node_features = torch.FloatTensor(self.data_dict['node_features']).to(self.device)
            adj_matrix = self.data_dict['adj_matrix'].to(self.device) if self.data_dict['adj_matrix'] is not None else None
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(batch_x, batch_time, node_features, adj_matrix)
            
            # 将输出重新标准化以便与标准化的目标值计算MSE
            outputs_norm = (outputs - self.flow_mean) / self.flow_std
            
            # 计算MSE损失
            loss = self.criterion(outputs_norm, batch_y)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            # 更新参数
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """在验证集上评估模型"""
        self.model.eval()
        total_loss = 0
        val_loader = self.data_dict['val_loader']
        
        with torch.no_grad():
            for batch_data in tqdm(val_loader, desc="Validation"):
                # 解包数据
                batch_x, batch_time, batch_y = batch_data
                
                # 移动数据到设备
                batch_x = batch_x.to(self.device)
                batch_time = batch_time.to(self.device)
                batch_y = batch_y.to(self.device)
                node_features = torch.FloatTensor(self.data_dict['node_features']).to(self.device)
                adj_matrix = self.data_dict['adj_matrix'].to(self.device) if self.data_dict['adj_matrix'] is not None else None
                
                # 前向传播
                outputs = self.model(batch_x, batch_time, node_features, adj_matrix)
                
                # 将输出重新标准化以便与标准化的目标值计算MSE
                outputs_norm = (outputs - self.flow_mean) / self.flow_std
                
                # 计算MSE损失
                loss = self.criterion(outputs_norm, batch_y)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def evaluate_on_test(self):
        """在测试集上评估模型"""
        self.model.eval()
        total_loss = 0
        test_loader = self.data_dict['test_loader']
        all_preds = []
        all_targets = []
        all_preds_norm = []
        all_targets_norm = []
        
        with torch.no_grad():
            for batch_data in tqdm(test_loader, desc="Test Evaluation"):
                # 解包数据
                batch_x, batch_time, batch_y = batch_data
                
                # 移动数据到设备
                batch_x = batch_x.to(self.device)
                batch_time = batch_time.to(self.device)
                batch_y = batch_y.to(self.device)
                node_features = torch.FloatTensor(self.data_dict['node_features']).to(self.device)
                adj_matrix = self.data_dict['adj_matrix'].to(self.device) if self.data_dict['adj_matrix'] is not None else None
                
                # 前向传播
                outputs = self.model(batch_x, batch_time, node_features, adj_matrix)
                
                # 准备反标准化数据用于保存
                batch_y_denorm = batch_y * self.flow_std + self.flow_mean
                
                # 将输出重新标准化以便与标准化的目标值计算MSE
                outputs_norm = (outputs - self.flow_mean) / self.flow_std
                
                # 计算损失
                loss = self.criterion(outputs_norm, batch_y)
                total_loss += loss.item()
                
                # 收集预测和目标值
                all_preds.append(outputs.cpu().numpy())
                all_targets.append(batch_y_denorm.cpu().numpy())
                all_preds_norm.append(outputs_norm.cpu().numpy())
                all_targets_norm.append(batch_y.cpu().numpy())
        
        # 合并所有批次的预测和目标值
        predictions = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        predictions_norm = np.concatenate(all_preds_norm, axis=0)
        targets_norm = np.concatenate(all_targets_norm, axis=0)
        
        # 计算RMSE (在标准化尺度)
        rmse = np.sqrt(np.mean((predictions_norm - targets_norm) ** 2))
        
        # 计算MAPE (仅用于报告)
        denominator = np.maximum(targets, 100.0)
        mape = np.mean(np.abs((targets - predictions) / denominator)) * 100
        
        # 计算MAE
        mae = np.mean(np.abs(targets - predictions))
        
        metrics = {
            'city': self.city,
            'data_mode': self.data_mode,
            'test_loss': total_loss / len(test_loader),
            'test_rmse': float(rmse),
            'test_mape': float(mape),
            'test_mae': float(mae),
            'node_count': self.data_dict['node_count'],
            'flow_mean': float(self.data_dict['flow_mean']),
            'flow_std': float(self.data_dict['flow_std'])
        }
        
        print(f"\n{self.city}-{self.data_mode} 测试集评估结果:")
        print("-" * 50)
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                print(f"{metric_name}: {metric_value:.4f}")
            else:
                print(f"{metric_name}: {metric_value}")
        
        return metrics
    
    def train(self):
        """执行完整的训练过程"""
        best_val_loss = float('inf')
        early_stopping_counter = 0
        
        print(f"\n开始训练 {self.city}-{self.data_mode} 模型...")
        print("=" * 60)
        
        for epoch in range(self.config.get('num_epochs', 100)):
            # 训练一个epoch
            train_loss = self.train_epoch()
            
            # 验证
            val_loss = self.validate()
            
            # 更新学习率
            self.scheduler.step(val_loss)
            
            # 记录进度
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch + 1}/{self.config.get('num_epochs', 100)} - "
                  f"训练损失: {train_loss:.4f} - "
                  f"验证损失: {val_loss:.4f} - "
                  f"学习率: {current_lr:.6f}")
            
            # 检查是否是最佳模型
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                early_stopping_counter = 0
                
                # 保存最佳模型 - 增强版保存信息
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'config': self.config,
                    'city': self.city,
                    'data_mode': self.data_mode,
                    'flow_mean': float(self.data_dict['flow_mean']),
                    'flow_std': float(self.data_dict['flow_std']),
                    'node_count': self.data_dict['node_count'],
                    'input_dim': self.data_dict['input_dim'],
                    'timestamp': self.timestamp
                }
                
                torch.save(checkpoint, self.checkpoint_dir / "best_model.pt")
                
                print(f"✓ 保存新的最佳模型，验证损失：{val_loss:.4f}")
            else:
                early_stopping_counter += 1
            
            # 早停检查
            if early_stopping_counter >= self.config.get('early_stopping_patience', 10):
                print(f"触发早停，在第 {epoch + 1} 个epoch结束训练")
                break
        
        print("训练完成！")
        
        # 加载最佳模型进行测试
        checkpoint = torch.load(self.checkpoint_dir / "best_model.pt")
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # 测试集评估
        test_metrics = self.evaluate_on_test()
        
        # 保存测试结果
        results_file = self.results_dir / f"test_results_{self.city}_{self.data_mode}_{self.timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(test_metrics, f, indent=4)
        
        # 保存训练历史
        training_history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': float(best_val_loss),
            'config': self.config,
            'city': self.city,
            'data_mode': self.data_mode
        }
        
        history_file = self.results_dir / f"training_history_{self.city}_{self.data_mode}_{self.timestamp}.json"
        with open(history_file, 'w') as f:
            json.dump(training_history, f, indent=4)
        
        # 绘制并保存损失曲线
        self.plot_loss_curves()
        
        print(f"\n训练结果保存到: {self.output_dir}")
        
        return best_val_loss, test_metrics
    
    def plot_loss_curves(self):
        """绘制并保存损失曲线"""
        plt.figure(figsize=(12, 8))
        
        # 主图 - 损失曲线
        plt.subplot(2, 1, 1)
        plt.plot(self.train_losses, label='Training Loss', color='blue', alpha=0.7)
        plt.plot(self.val_losses, label='Validation Loss', color='red', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(f'{self.city}-{self.data_mode} Model Training Loss Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图 - 最近几个epoch的详细视图
        plt.subplot(2, 1, 2)
        if len(self.train_losses) > 10:
            start_idx = max(0, len(self.train_losses) - 20)
            epochs = range(start_idx, len(self.train_losses))
            plt.plot(epochs, self.train_losses[start_idx:], label='Training Loss', color='blue', alpha=0.7)
            plt.plot(epochs, self.val_losses[start_idx:], label='Validation Loss', color='red', alpha=0.7)
            plt.xlabel('Epoch')
            plt.ylabel('MSE Loss')
            plt.title('Last 20 Epochs Loss Details')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图像
        plot_file = self.plots_dir / f"loss_curves_{self.city}_{self.data_mode}_{self.timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线保存到: {plot_file}")


def create_default_config():
    """创建默认训练配置"""
    return {
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'early_stopping_patience': 10,
        'lr_patience': 5,
        'use_cuda': True,
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 2,
        'dropout': 0.1,
        'pred_len': 28
    }


def load_config(config_path):
    """从文件加载配置"""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"配置文件加载成功: {config_path}")
        return config
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        print("使用默认配置")
        return create_default_config()


def main():
    """命令行接口"""
    parser = argparse.ArgumentParser(
        description='Traffic Model Trainer - 支持多城市模型训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本训练
  python trainer.py --city London --mode peak
  python trainer.py --city California --mode average
  
  # 自定义配置
  python trainer.py --city London --mode peak --config my_config.json
  
  # 端到端训练（数据处理+模型训练）
  python trainer.py --city London --mode peak --data_root ./data --end_to_end
        """
    )
    
    # 必需参数
    parser.add_argument('--city', required=True, 
                       choices=['London', 'California', 'NewZealand'],
                       help='城市名称')
    parser.add_argument('--mode', required=True, 
                       choices=['peak', 'average'],
                       help='数据模式 (peak: 峰值, average: 平均)')
    
    # 配置参数
    parser.add_argument('--config', default=None,
                       help='配置文件路径 (JSON格式)')
    
    # 数据参数 (用于端到端训练)
    parser.add_argument('--data_root', default='.',
                       help='数据根目录路径')
    parser.add_argument('--end_to_end', action='store_true',
                       help='端到端训练（包含数据处理）')
    
    # 训练参数覆盖
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=None,
                       help='学习率')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小')
    
    args = parser.parse_args()
    
    try:
        print("=" * 80)
        print(f"交通模型训练器 - {args.city} 城市 ({args.mode} 模式)")
        print("=" * 80)
        
        # 加载配置
        if args.config:
            config = load_config(args.config)
        else:
            config = create_default_config()
        
        # 从命令行参数覆盖配置
        config['city'] = args.city
        config['mode'] = args.mode
        if args.epochs is not None:
            config['num_epochs'] = args.epochs
        if args.lr is not None:
            config['learning_rate'] = args.lr
        
        # 端到端训练
        if args.end_to_end:
            print("执行端到端训练（数据处理+模型训练）...")
            
            # 导入数据处理器
            from data_processor import TrafficDataProcessor
            
            # 数据处理
            print("\n1. 数据处理阶段")
            print("-" * 40)
            processor = TrafficDataProcessor(
                city=args.city,
                data_mode=args.mode,
                data_root=args.data_root,
                seq_len=config.get('seq_len', 28),
                pred_len=config.get('pred_len', 28)
            )
            data_dict = processor.load_and_process()

            # print(data_dict)
            
            print("\n2. 模型训练阶段")
            print("-" * 40)
        else:
            print("请先使用 data_processor.py 处理数据，或使用 --end_to_end 选项")
            sys.exit(1)
        
        # 创建模型
        model = STTransformer(
            num_nodes=data_dict['node_count'],
            input_dim=data_dict['input_dim'],
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            num_layers=config['num_layers'],
            dropout=config['dropout'],
            pred_len=config['pred_len']
        )
        
        # 创建训练器
        trainer = ModelTrainer(model, data_dict, config)
        
        # 开始训练
        best_val_loss, test_metrics = trainer.train()
        
        print("\n" + "=" * 80)
        print("训练完成！")
        print("=" * 80)
        print(f"最佳验证损失: {best_val_loss:.4f}")
        print(f"测试集MAE: {test_metrics['test_mae']:.4f}")
        print(f"测试集RMSE: {test_metrics['test_rmse']:.4f}")
        print(f"模型保存路径: {trainer.checkpoint_dir / 'best_model.pt'}")
        
        return trainer, best_val_loss, test_metrics
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()