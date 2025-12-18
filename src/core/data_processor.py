import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import argparse
import sys

class TrafficDataProcessor:
    """交通数据处理类，处理CSV数据 - 支持多城市"""
    
    def __init__(self, city, data_mode, data_root=".", seq_len=28, pred_len=28, 
                 test_ratio=0.2, val_ratio=0.2):
        self.city = city
        self.data_mode = data_mode
        self.data_root = Path(data_root)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.test_ratio = test_ratio
        self.val_ratio = val_ratio
        
        self._build_paths()
    
    def _build_paths(self):
        """根据城市和模式自动构建数据路径"""
        city_path = self.data_root / self.city
        self.flow_path = city_path / f"flow_{self.data_mode}_daily.csv"
        self.node_info_path = city_path / f"node_feature.csv"
        self.adjacency_path = city_path / f"adj_matrix.npy"
    
    def load_and_process(self):
        """加载并处理所有数据"""
        # 加载流量数据
        flow_df = self.load_flow_data()
        self.all_dates = flow_df.index
        
        # 加载节点信息
        self.node_features = self.load_node_info()
        
        # 加载邻接矩阵
        self.adj_matrix = self.load_adjacency_matrix()
        
        # 生成训练样本
        self.data_x, self.data_y, self.data_time, self.sample_dates = self.generate_samples(flow_df)
        
        # 划分数据集
        return self.split_dataset()
    
    def load_flow_data(self):
        """加载流量数据CSV文件"""
        df = pd.read_csv(self.flow_path, index_col=0)
        df.index = pd.to_datetime(df.index)
        # 流量CSV的列名是origin_id，保持为字符串
        self.flow_node_ids = [str(col) for col in df.columns]
        return df
    
    def load_node_info(self):
        """加载节点信息"""
        node_df = pd.read_csv(self.node_info_path)
        
        print(f"节点信息文件形状: {node_df.shape}")
        print(f"可用列: {node_df.columns.tolist()}")
        
        # 检查必要的列是否存在
        required_columns = ['SiteID', 'origin_id', 'NumberOfLanes']
        missing_columns = [col for col in required_columns if col not in node_df.columns]
        if missing_columns:
            raise ValueError(f"节点信息文件缺少必要列: {missing_columns}")
        
        # 提取车道数作为节点特征
        lanes_column = 'NumberOfLanes'
        lanes = node_df[lanes_column].values
        
        # 标准化车道数
        lanes_normalized = (lanes - lanes.mean()) / lanes.std()
        
        # 创建origin_id到SiteID的映射（用于邻接矩阵索引）
        self.origin_to_site_mapping = {}
        for _, row in node_df.iterrows():
            self.origin_to_site_mapping[str(row['origin_id'])] = int(row['SiteID'])
        
        # 按流量数据中的origin_id顺序排列特征
        ordered_features = []
        valid_nodes = []
        
        for origin_id in self.flow_node_ids:
            # 在节点信息中查找对应的origin_id
            node_data = node_df[node_df['origin_id'].astype(str) == origin_id]
            if len(node_data) > 0:
                lane_value = node_data[lanes_column].values[0]
                lane_normalized = (lane_value - lanes.mean()) / lanes.std()
                ordered_features.append(lane_normalized)
                valid_nodes.append(origin_id)
            else:
                print(f"警告: origin_id {origin_id} 在节点信息中未找到，使用默认值")
                ordered_features.append(0.0)
                valid_nodes.append(origin_id)
        
        # 更新有效的节点ID列表
        self.node_ids = valid_nodes
        
        print(f"成功匹配 {len(valid_nodes)} 个节点的特征信息")
        
        return np.array(ordered_features)
    
    def load_adjacency_matrix(self):
        """加载邻接矩阵"""
        adj = np.load(self.adjacency_path)
        
        # 邻接矩阵的索引对应SiteID顺序，需要根据origin_id重新排列
        # 创建重新排列的邻接矩阵
        num_nodes = len(self.node_ids)
        reordered_adj = np.zeros((num_nodes, num_nodes))
        
        for i, origin_id_i in enumerate(self.node_ids):
            if origin_id_i in self.origin_to_site_mapping:
                site_id_i = self.origin_to_site_mapping[origin_id_i]
                for j, origin_id_j in enumerate(self.node_ids):
                    if origin_id_j in self.origin_to_site_mapping:
                        site_id_j = self.origin_to_site_mapping[origin_id_j]
                        # 检查索引是否在原始邻接矩阵范围内
                        if site_id_i < adj.shape[0] and site_id_j < adj.shape[1]:
                            reordered_adj[i, j] = adj[site_id_i, site_id_j]
        
        print(f"邻接矩阵重新排列完成，形状: {reordered_adj.shape}")
        
        return torch.FloatTensor(reordered_adj)
    
    def generate_samples(self, df):
        """生成训练样本并记录预测窗口最后一天的日期"""
        # 确保列的顺序与node_ids一致
        ordered_columns = [str(node_id) for node_id in self.node_ids]
        flow_data = df[ordered_columns].values  # [time, nodes]
        
        # 计算时间编码
        time_encoding = np.zeros((len(df.index), 4))
        for i, ts in enumerate(df.index):
            # 周内编码
            day_of_week = ts.dayofweek
            time_encoding[i, 0] = np.sin(2 * np.pi * day_of_week / 7)
            time_encoding[i, 1] = np.cos(2 * np.pi * day_of_week / 7)
            
            # 月度编码
            month = ts.month
            time_encoding[i, 2] = np.sin(2 * np.pi * month / 12)
            time_encoding[i, 3] = np.cos(2 * np.pi * month / 12)
        
        # 标准化流量数据
        self.flow_mean = flow_data.mean()
        self.flow_std = flow_data.std()
        
        if self.flow_std == 0:
            self.flow_std = 1.0
        
        flow_data_normalized = (flow_data - self.flow_mean) / self.flow_std
        
        # 创建滑动窗口样本
        total_samples = len(df) - self.seq_len - self.pred_len + 1
        
        data_x = []
        data_y = []
        data_time = []
        sample_dates = []
        
        for i in range(total_samples):
            x_start = i
            x_end = i + self.seq_len
            y_start = x_end
            y_end = y_start + self.pred_len
            
            data_x.append(flow_data_normalized[x_start:x_end])
            data_y.append(flow_data_normalized[y_start:y_end])
            data_time.append(time_encoding[x_start:x_end])
            
            # 记录预测窗口最后一天的日期
            pred_end_date = df.index[y_end - 1]
            sample_dates.append(pred_end_date)
        
        return np.array(data_x), np.array(data_y), np.array(data_time), sample_dates
    
    def split_dataset(self):
        """划分训练、验证和测试集"""
        total_samples = len(self.data_x)
        test_size = int(total_samples * self.test_ratio)
        val_size = int(total_samples * self.val_ratio)
        train_size = total_samples - test_size - val_size
        
        # 创建索引
        train_indices = list(range(0, train_size))
        val_indices = list(range(train_size, train_size + val_size))
        test_indices = list(range(train_size + val_size, total_samples))
        
        # 创建张量数据集
        train_x = torch.FloatTensor(self.data_x[train_indices])
        train_y = torch.FloatTensor(self.data_y[train_indices])
        train_time = torch.FloatTensor(self.data_time[train_indices])
        
        val_x = torch.FloatTensor(self.data_x[val_indices])
        val_y = torch.FloatTensor(self.data_y[val_indices])
        val_time = torch.FloatTensor(self.data_time[val_indices])
        
        test_x = torch.FloatTensor(self.data_x[test_indices])
        test_y = torch.FloatTensor(self.data_y[test_indices])
        test_time = torch.FloatTensor(self.data_time[test_indices])
        
        # 创建数据集
        train_dataset = TensorDataset(train_x, train_time, train_y)
        # print(train_dataset[0][0].shape)
        # print(train_dataset[0][1])
        # print(train_dataset[0][1].shape)
        # print(train_dataset[0][2].shape)
        
        val_dataset = TensorDataset(val_x, val_time, val_y)
        test_dataset = TensorDataset(test_x, test_time, test_y)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
        
        return {
            'train_loader': train_loader,
            'val_loader': val_loader,
            'test_loader': test_loader,
            'node_features': self.node_features,
            'adj_matrix': self.adj_matrix,
            'flow_mean': self.flow_mean,
            'flow_std': self.flow_std,
            'node_count': len(self.node_ids),
            'input_dim': 1 + 4 + 1,  # 流量 + 时间编码 + 节点特征
            'city': self.city,
            'data_mode': self.data_mode
        }


def main():
    """命令行接口"""
    parser = argparse.ArgumentParser(description='Traffic Data Processor - 支持多城市交通数据处理')
    
    parser.add_argument('--city', required=True, choices=['London', 'California', 'NewZealand'], help='城市名称')
    parser.add_argument('--mode', required=True, choices=['peak', 'average'], help='数据模式 (peak: 峰值, average: 平均)')
    parser.add_argument('--data_root', default='.', help='数据根目录路径 (默认: 当前目录)')
    parser.add_argument('--seq_len', type=int, default=28, help='输入序列长度 (默认: 28)')
    parser.add_argument('--pred_len', type=int, default=28, help='预测序列长度 (默认: 28)')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='测试集比例 (默认: 0.2)')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='验证集比例 (默认: 0.2)')
    
    args = parser.parse_args()
    
    try:
        processor = TrafficDataProcessor(
            city=args.city,
            data_mode=args.mode,
            data_root=args.data_root,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            test_ratio=args.test_ratio,
            val_ratio=args.val_ratio
        )
        
        data_dict = processor.load_and_process()
        return data_dict    
            
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()