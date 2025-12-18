import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import datetime
import os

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

class NormalPeriodMonthlyDataProcessor:
    """
    正常期月级别数据处理器
    只使用2015-2019年的数据进行训练，学习正常的交通演变规律
    """
    
    def __init__(self, data_mode, flow_path, node_info_path, adjacency_path, 
                 output_dir, n_bootstrap=5, seq_len=6, pred_len=6,
                 normal_start_year=None, normal_end_year=None, city=None):
        """
        初始化正常期月级别数据处理器
        
        参数:
            data_mode: 数据模式 - 'peak' 或 'average'
            flow_path: 月级别流量数据CSV路径
            node_info_path: 节点信息CSV路径（包含POI特征）
            adjacency_path: 邻接矩阵文件路径
            output_dir: 输出目录
            n_bootstrap: 数据增强倍数
            seq_len: 序列长度(月)
            pred_len: 预测长度(月)
            normal_start_year: 正常期开始年份
            normal_end_year: 正常期结束年份
            city: 城市名称（用于获取默认配置）
        """
        self.data_mode = data_mode
        self.flow_path = Path(flow_path)
        self.node_info_path = Path(node_info_path)
        self.adjacency_path = Path(adjacency_path)
        self.output_dir = Path(output_dir)
        self.n_bootstrap = n_bootstrap
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.total_seq_len = seq_len * 2  # 历史同期+当前
        
        # 正常期定义 - 如果没有提供参数，则从城市配置获取
        if normal_start_year is None or normal_end_year is None:
            if city is not None:
                city_config = get_city_specific_config(city)
                self.normal_start_year = normal_start_year or city_config['normal_start_year']
                self.normal_end_year = normal_end_year or city_config['normal_end_year']
            else:
                # 默认值
                self.normal_start_year = normal_start_year or 2015
                self.normal_end_year = normal_end_year or 2019
        else:
            self.normal_start_year = normal_start_year
            self.normal_end_year = normal_end_year
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"初始化正常期月级别数据处理器 - 模式: {data_mode}")
        print(f"正常期: {self.normal_start_year}-{self.normal_end_year}")
        print(f"流量数据: {self.flow_path}")
        print(f"节点信息: {self.node_info_path}")
        print(f"邻接矩阵: {self.adjacency_path}")
        print(f"输出目录: {self.output_dir}")
        print(f"Boosting倍数: {self.n_bootstrap}")
    
    def process(self):
        """处理数据并生成月级别训练样本"""
        # 加载节点信息和POI特征
        self.load_node_info_and_poi()
        
        # 加载并过滤月级别流量数据（仅使用正常期数据）
        self.load_and_filter_monthly_data()
        
        # 生成时间编码
        self.generate_time_encoding()
        
        # 生成月级别样本
        self.generate_samples()
        
        # 标准化数据
        self.standardize_data()
        
        # 数据增强和划分
        train_path, val_path = self.boost_and_split_data()
        
        return {
            'train_path': train_path,
            'val_path': val_path,
            'normal_period': f"{self.normal_start_year}-{self.normal_end_year}",
            'total_samples': len(self.input_data)
        }
    
    def load_node_info_and_poi(self):
        """加载节点信息和POI特征"""
        print("加载节点信息和POI特征...")
        node_df = pd.read_csv(self.node_info_path)
        
        print(f"节点信息文件形状: {node_df.shape}")
        print(f"可用列: {node_df.columns.tolist()}")
        
        # 检查必要的列是否存在
        required_columns = ['SiteID', 'origin_id', 'NumberOfLanes']
        missing_columns = [col for col in required_columns if col not in node_df.columns]
        if missing_columns:
            raise ValueError(f"节点信息文件缺少必要列: {missing_columns}")
        
        # 处理origin_id可能包含字母的情况
        node_df['origin_id'] = node_df['origin_id'].astype(str)
        
        # 使用origin_id作为节点标识，获取唯一的节点ID和车道数
        unique_nodes = node_df.groupby('origin_id').first().reset_index()
        
        self.origin_ids = unique_nodes['origin_id'].values
        self.lanes = unique_nodes['NumberOfLanes'].values
        
        # 创建origin_id到SiteID的映射
        self.origin_to_site_mapping = {}
        for _, row in unique_nodes.iterrows():
            origin_id_str = str(row['origin_id'])
            try:
                site_id = int(row['SiteID'])
            except ValueError:
                site_id = hash(str(row['SiteID'])) % 10000
                print(f"警告: SiteID '{row['SiteID']}' 包含非数字字符，使用哈希值 {site_id}")
            
            self.origin_to_site_mapping[origin_id_str] = site_id
        
        # 标准化车道数
        lanes_mean = self.lanes.mean()
        lanes_std = self.lanes.std()
        if lanes_std == 0:
            lanes_std = 1.0
        self.lanes = (self.lanes - lanes_mean) / lanes_std
        
        print(f"节点数量: {len(self.origin_ids)}")
        print(f"车道数标准化: mean={lanes_mean:.2f}, std={lanes_std:.2f}")
        
        # 处理POI特征 - 只使用正常期的POI数据
        poi_columns = ['Commercial_10km', 'Logistics_10km', 'Residential_10km', 
                      'Tourism_10km', 'Transit_Hub_10km', 'Transport_10km']
        
        # 获取正常期内的POI年份
        all_years = sorted(node_df['Year'].unique())
        normal_poi_years = [year for year in all_years 
                           if self.normal_start_year <= year <= self.normal_end_year]
        
        print(f"所有POI年份: {all_years}")
        print(f"正常期POI年份: {normal_poi_years}")
        
        if not normal_poi_years:
            raise ValueError(f"在正常期 {self.normal_start_year}-{self.normal_end_year} 内未找到POI数据")
        
        # 为每个节点创建POI特征矩阵
        num_nodes = len(self.origin_ids)
        
        # 创建POI特征字典，只包含正常期年份
        self.poi_data = {}
        for year in normal_poi_years:
            year_data = node_df[node_df['Year'] == year]
            self.poi_data[year] = {}
            
            for origin_id in self.origin_ids:
                node_data = year_data[year_data['origin_id'].astype(str) == origin_id]
                if len(node_data) > 0:
                    poi_features = node_data[poi_columns].values[0]
                else:
                    # 如果某年没有该节点的数据，用零填充
                    poi_features = np.zeros(len(poi_columns))
                
                self.poi_data[year][origin_id] = poi_features
        
        print(f"正常期POI特征处理完成，包含 {len(poi_columns)} 个POI类别")
    
    def load_and_filter_monthly_data(self):
        """加载并过滤月级别流量数据，只保留正常期数据"""
        print(f"加载月级别流量数据: {self.flow_path}")
        
        if not self.flow_path.exists():
            raise FileNotFoundError(f"流量数据文件不存在: {self.flow_path}")
        
        monthly_df = pd.read_csv(self.flow_path, index_col=0)
        monthly_df.index = pd.to_datetime(monthly_df.index)
        
        print(f"原始月级别数据形状: {monthly_df.shape}")
        print(f"原始数据时间范围: {monthly_df.index.min()} 到 {monthly_df.index.max()}")
        
        # 过滤正常期数据
        normal_mask = (monthly_df.index.year >= self.normal_start_year) & \
                     (monthly_df.index.year <= self.normal_end_year)
        
        self.monthly_df = monthly_df[normal_mask].copy()
        
        print(f"过滤后正常期数据形状: {self.monthly_df.shape}")
        print(f"正常期数据时间范围: {self.monthly_df.index.min()} 到 {self.monthly_df.index.max()}")
        
        if len(self.monthly_df) == 0:
            raise ValueError(f"在正常期 {self.normal_start_year}-{self.normal_end_year} 内未找到流量数据")
        
        # 检查数据质量
        years_in_data = sorted(self.monthly_df.index.year.unique())
        print(f"实际包含的年份: {years_in_data}")
        
        # 计算每年的月份数量
        for year in years_in_data:
            year_data = self.monthly_df[self.monthly_df.index.year == year]
            print(f"  {year}年: {len(year_data)} 个月")
        
        # 检查origin_id列是否存在
        missing_nodes = []
        available_nodes = []
        
        for origin_id in self.origin_ids:
            if origin_id in self.monthly_df.columns:
                available_nodes.append(origin_id)
            else:
                missing_nodes.append(origin_id)
        
        if missing_nodes:
            print(f"警告: 以下origin_id在流量数据中不存在: {missing_nodes[:5]}{'...' if len(missing_nodes) > 5 else ''}")
        
        print(f"找到 {len(available_nodes)} 个有效节点")
        
        # 提取流量数据并转为numpy数组
        flow_data = []
        valid_origin_ids = []
        
        for origin_id in self.origin_ids:
            if origin_id in self.monthly_df.columns:
                flow_data.append(self.monthly_df[origin_id].values)
                valid_origin_ids.append(origin_id)
            else:
                # 对缺失节点填充零值
                flow_data.append(np.zeros(len(self.monthly_df)))
                valid_origin_ids.append(origin_id)
        
        # 更新节点列表
        self.node_ids = valid_origin_ids
        
        # 转为[time, nodes]形式
        self.flow_data = np.stack(flow_data, axis=1)
        self.timestamps = self.monthly_df.index.values
        self.monthly_years = pd.DatetimeIndex(self.timestamps).year
        
        print(f"正常期流量数据形状: {self.flow_data.shape}")
        print(f"实际使用节点数: {len(self.node_ids)}")
        
        # 数据质量检查
        print(f"流量数据统计:")
        print(f"  最小值: {self.flow_data.min():.2f}")
        print(f"  最大值: {self.flow_data.max():.2f}")
        print(f"  平均值: {self.flow_data.mean():.2f}")
        print(f"  标准差: {self.flow_data.std():.2f}")
    
    def generate_time_encoding(self):
        """生成月级别的时间编码"""
        print("生成时间编码...")
        self.time_encoding = np.zeros((len(self.timestamps), 4))
        
        for i, ts in enumerate(self.timestamps):
            if not isinstance(ts, pd.Timestamp):
                ts = pd.Timestamp(ts)
            
            # 季度编码
            quarter = (ts.month - 1) // 3 + 1
            self.time_encoding[i, 0] = np.sin(2 * np.pi * quarter / 4)
            self.time_encoding[i, 1] = np.cos(2 * np.pi * quarter / 4)
            
            # 月份编码
            month = ts.month
            self.time_encoding[i, 2] = np.sin(2 * np.pi * month / 12)
            self.time_encoding[i, 3] = np.cos(2 * np.pi * month / 12)
    
    def generate_samples(self):
        """生成月级别预测样本（基于正常期数据）- 修正历史同期逻辑"""
        print("生成正常期月级别预测样本...")
        
        # 计算可生成的样本总数
        # 需要确保有足够的历史数据（至少6个月的历史数据用于历史同期）
        min_required = 6 + self.total_seq_len + self.pred_len  # 修改：只需要6个月历史
        total_samples = len(self.timestamps) - min_required + 1
        
        if total_samples <= 0:
            print(f"数据信息:")
            print(f"  总时间点数: {len(self.timestamps)}")
            print(f"  最小需求: {min_required} (6个月历史 + {self.total_seq_len}序列 + {self.pred_len}预测)")
            raise ValueError(f"正常期数据量不足，无法生成样本。需要至少 {min_required} 个月的数据，但只有 {len(self.timestamps)} 个月")
        
        print(f"可生成样本数: {total_samples}")
        
        # 初始化存储数组
        self.input_data = np.zeros((total_samples, self.total_seq_len, self.flow_data.shape[1]))
        self.time_encodings = np.zeros((total_samples, self.total_seq_len, 4))
        self.targets = np.zeros((total_samples, self.pred_len, self.flow_data.shape[1]))
        
        # 记录样本年份信息用于POI特征
        self.sample_years = []
        
        # 生成样本
        valid_samples = 0
        for i in range(total_samples):
            idx = i + 6  # 确保有足够的历史数据，修改：只需要6个月历史
            
            # 检查是否有足够的数据
            if idx + self.seq_len + self.pred_len > len(self.timestamps):
                continue
            
            # 收集当前序列（最近几个月）
            recent_seq = self.flow_data[idx:idx + self.seq_len]
            
            # 收集历史序列（半年前的同期）- 核心修改：从12改为6
            hist_start = idx - 6  # 修改：减6个月而不是12个月
            if hist_start < 0:
                continue
            historical_seq = self.flow_data[hist_start:hist_start + self.seq_len]
            
            # 拼接为[历史同期, 当前]格式
            self.input_data[valid_samples] = np.concatenate([historical_seq, recent_seq], axis=0)
            
            # 收集时间编码
            recent_time = self.time_encoding[idx:idx + self.seq_len]
            historical_time = self.time_encoding[hist_start:hist_start + self.seq_len]
            self.time_encodings[valid_samples] = np.concatenate([historical_time, recent_time], axis=0)
            
            # 收集目标值（未来几个月）
            self.targets[valid_samples] = self.flow_data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
            
            # 记录年份信息用于POI特征匹配
            pred_last_month_idx = idx + self.seq_len + self.pred_len - 1
            if pred_last_month_idx < len(self.monthly_years):
                current_year = self.monthly_years[pred_last_month_idx]
                last_year = current_year - 1
            else:
                current_year = self.monthly_years[-1]
                last_year = current_year - 1
            
            self.sample_years.append({
                'current_year': current_year,
                'last_year': last_year
            })
            
            valid_samples += 1
        
        # 截取有效样本
        self.input_data = self.input_data[:valid_samples]
        self.time_encodings = self.time_encodings[:valid_samples]
        self.targets = self.targets[:valid_samples]
        self.sample_years = self.sample_years[:valid_samples]
        
        print(f"样本生成完成，有效样本数: {len(self.input_data)}")
        
        # 样本质量检查
        print(f"样本质量统计:")
        print(f"  输入数据形状: {self.input_data.shape}")
        print(f"  目标数据形状: {self.targets.shape}")
        print(f"  输入数据范围: [{self.input_data.min():.2f}, {self.input_data.max():.2f}]")
        print(f"  目标数据范围: [{self.targets.min():.2f}, {self.targets.max():.2f}]")
        
        # 生成POI特征
        self.generate_poi_features()
    
    def generate_poi_features(self):
        """为每个样本生成对应的POI特征（仅使用正常期POI数据）"""
        print("生成样本对应的正常期POI特征...")
        
        num_samples = len(self.sample_years)
        num_nodes = len(self.node_ids)
        poi_dim = 12  # 6个POI类别 × 2年 = 12
        
        self.poi_features = np.zeros((num_samples, num_nodes, poi_dim))
        
        available_years = list(self.poi_data.keys())
        print(f"可用POI年份: {available_years}")
        
        for i, year_info in enumerate(self.sample_years):
            current_year = year_info['current_year']
            last_year = year_info['last_year']
            
            # 找到最接近的可用年份（限制在正常期内）
            closest_current = min(available_years, key=lambda x: abs(x - current_year))
            closest_last = min(available_years, key=lambda x: abs(x - last_year))
            
            for j, origin_id in enumerate(self.node_ids):
                # 当前年POI特征 (前6维)
                if origin_id in self.poi_data[closest_current]:
                    self.poi_features[i, j, :6] = self.poi_data[closest_current][origin_id]
                
                # 历史年POI特征 (后6维)
                if origin_id in self.poi_data[closest_last]:
                    self.poi_features[i, j, 6:] = self.poi_data[closest_last][origin_id]
        
        # 标准化POI特征
        poi_mean = self.poi_features.mean(axis=(0, 1), keepdims=True)
        poi_std = self.poi_features.std(axis=(0, 1), keepdims=True)
        poi_std[poi_std == 0] = 1.0  # 避免除零
        self.poi_features = (self.poi_features - poi_mean) / poi_std
        
        print(f"正常期POI特征生成完成，形状: {self.poi_features.shape}")
        print(f"POI特征统计: mean={poi_mean.mean():.3f}, std={poi_std.mean():.3f}")
    
    def standardize_data(self):
        """标准化流量数据"""
        print("标准化正常期流量数据...")
        
        # 计算整个数据的均值和标准差
        self.flow_mean = np.mean(self.input_data)
        self.flow_std = np.std(self.input_data)
        
        if self.flow_std == 0:
            self.flow_std = 1.0
            print("警告: 数据标准差为0，设置为1.0")
        
        # 保存标准化参数
        self.flow_stats = np.array([self.flow_mean, self.flow_std])
        
        # 标准化输入和目标
        self.input_data = (self.input_data - self.flow_mean) / self.flow_std
        self.targets = (self.targets - self.flow_mean) / self.flow_std
        
        print(f"正常期数据标准化完成，均值: {self.flow_mean:.3f}, 标准差: {self.flow_std:.3f}")
    
    def boost_and_split_data(self):
        """数据增强和划分"""
        print(f"使用Boosting采样进行数据增强，倍数: {self.n_bootstrap}...")
        
        orig_samples = len(self.input_data)
        
        # 初始化增强后的数组
        boosted_input = self.input_data.copy()
        boosted_time = self.time_encodings.copy()
        boosted_target = self.targets.copy()
        boosted_poi = self.poi_features.copy()
        
        for i in range(self.n_bootstrap - 1):  # 已经有一份原始数据
            print(f"生成第 {i + 1} 批增强样本...")
            
            # 有放回地随机抽样
            indices = np.random.choice(orig_samples, size=orig_samples, replace=True)
            
            # 添加微小扰动以增加多样性（对正常期数据）
            noise_scale = 0.005  # 减小扰动幅度，保持正常期数据特征
            sampled_input = self.input_data[indices] * (1 + np.random.normal(0, noise_scale, self.input_data[indices].shape))
            sampled_target = self.targets[indices] * (1 + np.random.normal(0, noise_scale, self.targets[indices].shape))
            sampled_time = self.time_encodings[indices].copy()
            sampled_poi = self.poi_features[indices].copy()
            
            # 拼接到增强数据中
            boosted_input = np.concatenate([boosted_input, sampled_input], axis=0)
            boosted_time = np.concatenate([boosted_time, sampled_time], axis=0)
            boosted_target = np.concatenate([boosted_target, sampled_target], axis=0)
            boosted_poi = np.concatenate([boosted_poi, sampled_poi], axis=0)
        
        # 更新数据
        self.input_data = boosted_input
        self.time_encodings = boosted_time
        self.targets = boosted_target
        self.poi_features = boosted_poi
        
        print(f"数据增强后样本数: {len(self.input_data)} (原始: {orig_samples})")
        
        # 划分训练集和验证集
        print("划分数据为训练集和验证集...")
        total_samples = len(self.input_data)
        indices = np.random.permutation(total_samples)
        
        # 计算训练集大小 (85% 训练, 15% 验证 - 正常期数据相对较少)
        train_size = int(total_samples * 0.85)
        
        # 划分索引
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        # 训练集
        train_input = self.input_data[train_indices]
        train_time = self.time_encodings[train_indices]
        train_target = self.targets[train_indices]
        train_poi = self.poi_features[train_indices]
        
        # 验证集
        val_input = self.input_data[val_indices]
        val_time = self.time_encodings[val_indices]
        val_target = self.targets[val_indices]
        val_poi = self.poi_features[val_indices]
        
        print(f"训练集样本数: {len(train_input)}")
        print(f"验证集样本数: {len(val_input)}")
        
        # 保存到临时文件
        train_path = self.output_dir / "normal_period_train_data.npz"
        val_path = self.output_dir / "normal_period_val_data.npz"
        
        # 按节点ID顺序排列节点特征（车道数）
        ordered_lanes = []
        for origin_id in self.node_ids:
            if origin_id in self.origin_ids:
                idx = list(self.origin_ids).index(origin_id)
                ordered_lanes.append(self.lanes[idx])
            else:
                ordered_lanes.append(0.0)
        
        ordered_lanes = np.array(ordered_lanes)
        
        # 保存训练集（添加正常期标识）
        np.savez(
            train_path,
            input_data=train_input,
            time_encoding=train_time,
            node_features=ordered_lanes,
            target=train_target,
            poi_features=train_poi,
            flow_stats=self.flow_stats,
            normal_period=f"{self.normal_start_year}-{self.normal_end_year}",
            data_mode=self.data_mode
        )
        
        # 保存验证集
        np.savez(
            val_path,
            input_data=val_input,
            time_encoding=val_time,
            node_features=ordered_lanes,
            target=val_target,
            poi_features=val_poi,
            flow_stats=self.flow_stats,
            normal_period=f"{self.normal_start_year}-{self.normal_end_year}",
            data_mode=self.data_mode
        )
        
        print(f"正常期训练数据保存完成:")
        print(f"  训练数据: {train_path}")
        print(f"  验证数据: {val_path}")
        print(f"  正常期: {self.normal_start_year}-{self.normal_end_year}")
        
        return train_path, val_path