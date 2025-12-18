import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import time
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# 导入模型
from models import DualStreamSTTransformer


class NormalPeriodMonthlyTrainer:
    """正常期月级别模型训练器"""
    
    def __init__(self, config, pretrained_model_path=None):
        """
        初始化正常期月级别模型训练器
        
        参数:
            config: 训练配置
            pretrained_model_path: 预训练模型路径（可选）
        """
        self.config = config
        self.pretrained_model_path = Path(pretrained_model_path) if pretrained_model_path else None
        self.device = torch.device('cuda' if torch.cuda.is_available() and not config.get('no_cuda', False) else 'cpu')
        
        # 从配置中获取城市和模式信息
        self.city = config.get('city', 'unknown')
        self.mode = config.get('mode', 'unknown')
        self.normal_period = config.get('normal_period', '2015-2019')
        
        # 创建输出目录
        self.setup_directories()
        
        print(f"Initializing Normal Period Monthly Model Trainer")
        print(f"City: {self.city}")
        print(f"Mode: {self.mode}")
        print(f"Normal Period: {self.normal_period}")
        print(f"Device: {self.device}")
        if self.pretrained_model_path:
            print(f"Pretrained Model: {self.pretrained_model_path}")
    
    def setup_directories(self):
        """创建必要的目录结构"""
        # 创建正常期专用目录
        self.output_dir = Path(f"NormalPeriod_Monthly/{self.city}/{self.mode}")
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
        
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
        
        # 保存配置文件
        config_path = self.output_dir / "normal_period_training_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=4, ensure_ascii=False)
        
        print(f"Created normal period training output directory: {self.output_dir}")
        print(f"  Checkpoints: {self.checkpoint_dir}")
        print(f"  Results: {self.results_dir}")
        print(f"  Plots: {self.plots_dir}")
    
    def load_data(self, train_path, val_path):
        """加载正常期训练和验证数据"""
        print(f"Loading normal period training and validation data...")
        
        # 加载训练数据
        train_data = np.load(train_path)
        self.train_x = torch.FloatTensor(train_data['input_data'])
        self.train_time = torch.FloatTensor(train_data['time_encoding'])
        self.train_y = torch.FloatTensor(train_data['target'])
        self.node_features = torch.FloatTensor(train_data['node_features'])
        
        # 获取标准化参数
        self.flow_mean = float(train_data['flow_stats'][0])
        self.flow_std = float(train_data['flow_stats'][1])
        
        # 验证正常期信息
        if 'normal_period' in train_data:
            loaded_normal_period = str(train_data['normal_period'])
            print(f"Loaded normal period: {loaded_normal_period}")
            if loaded_normal_period != self.normal_period:
                print(f"Warning: Config normal period ({self.normal_period}) differs from data ({loaded_normal_period})")
        
        # 加载POI特征
        if 'poi_features' in train_data:
            self.train_poi = torch.FloatTensor(train_data['poi_features'])
            self.poi_dim = self.train_poi.shape[2]
        else:
            print("Warning: POI features not found, using zero features")
            self.train_poi = torch.zeros(self.train_x.shape[0], self.train_x.shape[2], 12)
            self.poi_dim = 12
        
        print(f"POI feature dimension: {self.poi_dim}")
        
        # 加载验证数据
        val_data = np.load(val_path)
        self.val_x = torch.FloatTensor(val_data['input_data'])
        self.val_time = torch.FloatTensor(val_data['time_encoding'])
        self.val_y = torch.FloatTensor(val_data['target'])
        
        if 'poi_features' in val_data:
            self.val_poi = torch.FloatTensor(val_data['poi_features'])
        else:
            self.val_poi = torch.zeros(self.val_x.shape[0], self.val_x.shape[2], 12)
        
        # 记录数据维度
        self.data_info = {
            'num_nodes': len(self.node_features),
            'seq_len': self.train_x.shape[1],
            'pred_len': self.train_y.shape[1],
            'input_dim': 1 + self.train_time.shape[2] + 1, # 流量 + 时间编码 + 节点特征
            'poi_dim': self.poi_dim,
            'normal_period': self.normal_period
        }
        
        print(f"Normal period training set: {self.train_x.shape[0]} samples")
        print(f"Normal period validation set: {self.val_x.shape[0]} samples")
        print(f"Data dimensions: {self.data_info}")
        
        # 数据质量检查
        print(f"Training data quality check:")
        print(f"  Input range: [{self.train_x.min().item():.3f}, {self.train_x.max().item():.3f}]")
        print(f"  Target range: [{self.train_y.min().item():.3f}, {self.train_y.max().item():.3f}]")
        print(f"  Flow stats: mean={self.flow_mean:.3f}, std={self.flow_std:.3f}")
        
        return self.data_info
    
    def create_model(self):
        """创建正常期月级别双流模型"""
        print(f"Creating normal period monthly dual-stream model...")
        
        # 使用双流架构
        self.model = DualStreamSTTransformer(
            num_nodes=self.data_info['num_nodes'],
            input_dim=self.data_info['input_dim'],
            d_model=self.config['d_model'],
            num_heads=self.config['num_heads'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout'],
            poi_dim=self.poi_dim,
            pred_len=self.data_info['pred_len']
        ).to(self.device)
        
        # 如果有预训练模型，加载部分参数
        if self.pretrained_model_path and self.pretrained_model_path.exists():
            print(f"Loading pretrained model parameters: {self.pretrained_model_path}")
            try:
                checkpoint = torch.load(self.pretrained_model_path, map_location=self.device)
                
                # 只加载流量流部分的参数
                pretrained_dict = checkpoint['model_state_dict']
                model_dict = self.model.state_dict()
                
                # 筛选并加载流量流相关参数
                loaded_params = 0
                for k, v in pretrained_dict.items():
                    # 将预训练模型参数映射到流量流参数
                    if k in model_dict and model_dict[k].shape == v.shape:
                        model_dict[k] = v
                        loaded_params += 1
                    elif k.startswith('input_embedding'):
                        # 输入嵌入层映射到流量嵌入层
                        new_k = k.replace('input_embedding', 'flow_embedding')
                        if new_k in model_dict and model_dict[new_k].shape == v.shape:
                            model_dict[new_k] = v
                            loaded_params += 1
                    elif k.startswith('transformer_blocks'):
                        # Transformer块映射到流量Transformer块
                        new_k = k.replace('transformer_blocks', 'flow_transformer_blocks')
                        if new_k in model_dict and model_dict[new_k].shape == v.shape:
                            model_dict[new_k] = v
                            loaded_params += 1
                
                # 加载参数
                self.model.load_state_dict(model_dict, strict=False)
                print(f"Successfully loaded {loaded_params} pretrained parameters")
                
            except Exception as e:
                print(f"Warning: Failed to load pretrained model: {str(e)}")
                print("Training from scratch...")
        else:
            print("No pretrained model provided, training from scratch...")
        
        # 设置标准化参数
        self.model.set_standardization_params(self.flow_mean, self.flow_std)
        
        # 计算参数数量
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Normal period model created successfully")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Normalization parameters: mean={self.flow_mean:.3f}, std={self.flow_std:.3f}")
    
    def setup_training(self):
        """设置训练组件"""
        # 设置损失函数
        self.criterion = nn.MSELoss()
        
        # 设置优化器 - 正常期数据训练可能需要更保守的学习率
        base_lr = self.config['learning_rate']
        adjusted_lr = base_lr * 0.8  # 降低学习率以更好地学习正常期规律
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=adjusted_lr,
            weight_decay=self.config['weight_decay']
        )
        
        # 学习率调度器 - 更耐心的调度
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.6,  # 更温和的衰减
            patience=5,  # 更长的耐心
            verbose=True,
            min_lr=1e-6
        )
        
        # 记录训练历史
        self.train_losses = []
        self.val_losses = []
        self.val_maes = []
        
        print(f"Normal period training components initialized")
        print(f"  Adjusted learning rate: {adjusted_lr} (base: {base_lr})")
        print(f"  Weight decay: {self.config['weight_decay']}")
        print(f"  Early stopping patience: {self.config['early_stopping_patience']}")
    
    def create_dataloaders(self):
        """创建数据加载器"""
        from torch.utils.data import TensorDataset, DataLoader
        
        # 训练集 - 使用较小的batch size以更好地学习正常期规律
        batch_size = min(self.config['batch_size'], 16)  # 限制最大batch size
        
        train_dataset = TensorDataset(
            self.train_x.to(self.device), 
            self.train_time.to(self.device), 
            self.train_poi.to(self.device), 
            self.train_y.to(self.device)
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        # 验证集
        val_dataset = TensorDataset(
            self.val_x.to(self.device), 
            self.val_time.to(self.device), 
            self.val_poi.to(self.device), 
            self.val_y.to(self.device)
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        print(f"Data loaders created: {len(self.train_loader)} train batches, {len(self.val_loader)} validation batches")
        print(f"Using batch size: {batch_size}")
    
    def train(self):
        """执行正常期模型训练"""
        print("Starting normal period model training...")
        
        # 确保节点特征在设备上
        self.node_features = self.node_features.to(self.device)
        
        # 初始化早停变量
        best_val_loss = float('inf')
        early_stopping_counter = 0
        
        # 训练循环
        for epoch in range(self.config['num_epochs']):
            # 训练模式
            self.model.train()
            total_loss = 0
            
            # 训练一个epoch
            for batch_x, batch_time, batch_poi, batch_y in tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training"):
                self.optimizer.zero_grad()
                
                # 前向传播
                outputs = self.model(batch_x, batch_time, self.node_features, batch_poi)
                
                # 计算损失
                loss = self.criterion(outputs, batch_y)
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪 - 对正常期训练更保守
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                
                # 更新参数
                self.optimizer.step()
                
                total_loss += loss.item()
            
            # 计算平均训练损失
            avg_train_loss = total_loss / len(self.train_loader)
            self.train_losses.append(avg_train_loss)
            
            # 验证
            self.model.eval()
            val_loss = 0
            val_mae = 0
            
            with torch.no_grad():
                for batch_x, batch_time, batch_poi, batch_y in tqdm(self.val_loader, desc="Validation"):
                    # 前向传播
                    outputs = self.model(batch_x, batch_time, self.node_features, batch_poi)
                    
                    # 计算损失 - 使用标准化状态的输出和目标
                    loss = self.criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    # 计算MAE - 需要先反标准化再计算
                    denorm_outputs = outputs * self.flow_std + self.flow_mean
                    denorm_targets = batch_y * self.flow_std + self.flow_mean
                    mae = torch.abs(denorm_outputs - denorm_targets).mean().item()
                    val_mae += mae
            
            # 计算平均验证损失和MAE
            avg_val_loss = val_loss / len(self.val_loader)
            avg_val_mae = val_mae / len(self.val_loader)
            
            self.val_losses.append(avg_val_loss)
            self.val_maes.append(avg_val_mae)
            
            # 更新学习率
            self.scheduler.step(avg_val_loss)
            
            # 打印进度
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{self.config['num_epochs']} - "
                  f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
                  f"Val MAE: {avg_val_mae:.2f}, LR: {current_lr:.6f}")
            
            # 检查是否是最佳模型
            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
                early_stopping_counter = 0
                
                # 保存最佳模型
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'val_mae': avg_val_mae,
                    'config': self.config,
                    'city': self.city,
                    'data_mode': self.mode,
                    'flow_mean': self.flow_mean,
                    'flow_std': self.flow_std,
                    'node_count': self.data_info['num_nodes'],
                    'input_dim': self.data_info['input_dim'],
                    'poi_dim': self.poi_dim,
                    'normal_period': self.normal_period,
                    'training_type': 'normal_period',
                    'timestamp': time.strftime("%Y%m%d_%H%M%S")
                }
                
                torch.save(checkpoint, self.checkpoint_dir / "best_normal_period_model.pt")
                
                print(f"✓ Saved new best normal period model - Val Loss: {avg_val_loss:.4f}, MAE: {avg_val_mae:.2f}")
            else:
                early_stopping_counter += 1
            
            # 早停检查
            if early_stopping_counter >= self.config['early_stopping_patience']:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        print("Normal period training completed!")
        
        # 保存训练历史
        training_history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_maes': self.val_maes,
            'best_val_loss': float(best_val_loss),
            'config': self.config,
            'city': self.city,
            'data_mode': self.mode,
            'normal_period': self.normal_period,
            'training_type': 'normal_period'
        }
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        history_file = self.results_dir / f"normal_period_training_history_{self.city}_{self.mode}_{timestamp}.json"
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(training_history, f, indent=4, ensure_ascii=False)
        
        # 绘制训练曲线
        self.plot_curves()
        
        print(f"\nNormal period training results saved to: {self.output_dir}")
        
        return best_val_loss, self.val_maes[-1] if self.val_maes else avg_val_mae
    
    def plot_curves(self):
        """绘制训练和验证曲线"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        plt.figure(figsize=(15, 10))
        
        # 训练和验证损失
        plt.subplot(2, 2, 1)
        plt.plot(self.train_losses, 'b-', label='Training Loss', alpha=0.7)
        plt.plot(self.val_losses, 'r-', label='Validation Loss', alpha=0.7)
        plt.title(f'{self.city}-{self.mode} Normal Period Training Loss Curves\n({self.normal_period})')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 验证MAE
        plt.subplot(2, 2, 2)
        plt.plot(self.val_maes, 'g-', label='Validation MAE', alpha=0.7)
        plt.title('Validation MAE During Normal Period Training')
        plt.xlabel('Epoch')
        plt.ylabel('Mean Absolute Error')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 损失曲线对比（最后50个epoch）
        plt.subplot(2, 2, 3)
        if len(self.train_losses) > 50:
            plt.plot(self.train_losses[-50:], 'b-', label='Training Loss (Last 50 epochs)', alpha=0.7)
            plt.plot(self.val_losses[-50:], 'r-', label='Validation Loss (Last 50 epochs)', alpha=0.7)
            plt.title('Loss Curves - Last 50 Epochs')
        else:
            plt.plot(self.train_losses, 'b-', label='Training Loss', alpha=0.7)
            plt.plot(self.val_losses, 'r-', label='Validation Loss', alpha=0.7)
            plt.title('Loss Curves - All Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 训练统计
        plt.subplot(2, 2, 4)
        plt.text(0.1, 0.8, f"Training Summary", fontsize=14, fontweight='bold')
        plt.text(0.1, 0.7, f"City: {self.city}", fontsize=12)
        plt.text(0.1, 0.6, f"Mode: {self.mode}", fontsize=12)
        plt.text(0.1, 0.5, f"Normal Period: {self.normal_period}", fontsize=12)
        plt.text(0.1, 0.4, f"Best Val Loss: {min(self.val_losses):.4f}", fontsize=12)
        plt.text(0.1, 0.3, f"Best Val MAE: {min(self.val_maes):.2f}", fontsize=12)
        plt.text(0.1, 0.2, f"Training Samples: {len(self.train_x)}", fontsize=12)
        plt.text(0.1, 0.1, f"Total Epochs: {len(self.train_losses)}", fontsize=12)
        plt.axis('off')
        
        # 保存图表
        plt.tight_layout()
        plot_file = self.plots_dir / f"normal_period_training_{self.city}_{self.mode}_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Normal period training curves saved to: {plot_file}")