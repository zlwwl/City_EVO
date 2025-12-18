import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """位置编码模块"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    """多头注意力模块"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('scale', torch.sqrt(torch.FloatTensor([self.head_dim])))

    def forward(self, query, key, value, mask=None, adj_matrix=None):
        batch_size = query.shape[0]

        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if adj_matrix is not None:
            adj_matrix = adj_matrix.unsqueeze(1)
            adj_matrix = adj_matrix.expand(-1, self.num_heads, -1, -1)
            scores = scores * adj_matrix

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        x = torch.matmul(attention, V)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, self.d_model)
        x = self.out_linear(x)

        return x

class STTransformerBlock(nn.Module):
    """时空Transformer块"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(STTransformerBlock, self).__init__()
        self.d_model = d_model

        self.spatial_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.temporal_attention = MultiHeadAttention(d_model, num_heads, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj_matrix=None):
        batch_size, seq_len, num_nodes, _ = x.size()

        # 空间注意力
        x_space = x.reshape(batch_size * seq_len, num_nodes, -1)
        if adj_matrix is not None:
            adj_matrix = adj_matrix.unsqueeze(0).expand(batch_size * seq_len, -1, -1)
        space_out = self.spatial_attention(x_space, x_space, x_space, adj_matrix=adj_matrix)
        space_out = space_out.reshape(batch_size, seq_len, num_nodes, -1)
        x = self.norm1(x + self.dropout(space_out))

        # 时间注意力
        x_time = x.permute(0, 2, 1, 3)
        x_time = x_time.reshape(batch_size * num_nodes, seq_len, -1)
        time_out = self.temporal_attention(x_time, x_time, x_time)
        time_out = time_out.reshape(batch_size, num_nodes, seq_len, -1)
        time_out = time_out.permute(0, 2, 1, 3)
        x = self.norm2(x + self.dropout(time_out))

        # 前馈网络
        ff_out = self.ff(x.reshape(-1, self.d_model))
        ff_out = ff_out.reshape(batch_size, seq_len, num_nodes, -1)
        x = self.norm3(x + self.dropout(ff_out))

        return x

class STTransformer(nn.Module):
    """完整的时空Transformer模型 - 日级别模型"""
    def __init__(self, num_nodes, input_dim, d_model=256, num_heads=8, num_layers=2, dropout=0.1, pred_len=28):
        super(STTransformer, self).__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.d_model = d_model
        self.pred_len = pred_len

        # 注册标准化参数缓冲区
        self.register_buffer('flow_mean', torch.tensor(0.0))
        self.register_buffer('flow_std', torch.tensor(1.0))

        # 输入特征转换
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model)

        # Transformer层
        self.transformer_blocks = nn.ModuleList([
            STTransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # 预测头
        self.prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def set_standardization_params(self, mean, std):
        """设置标准化参数，用于预测值的反标准化"""
        self.flow_mean = torch.tensor(mean, dtype=torch.float32)
        self.flow_std = torch.tensor(std, dtype=torch.float32)

    def forward(self, x, time_encoding, node_features, adj_matrix=None):
        batch_size, seq_len, _ = x.size()

        # 准备输入特征
        x = x.unsqueeze(-1)  # [batch_size, seq_len, num_nodes, 1]
        time_encoding = time_encoding.unsqueeze(2).expand(-1, -1, self.num_nodes, -1)
        node_features = node_features.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        node_features = node_features.expand(batch_size, seq_len, -1, -1)

        # 连接基本特征
        base_features = torch.cat([x, time_encoding, node_features], dim=-1)

        # 特征转换
        x = self.input_embedding(base_features)

        # 应用位置编码
        x = x.permute(0, 2, 1, 3)
        x_reshaped = x.reshape(-1, seq_len, self.d_model)
        x_reshaped = self.pos_encoding(x_reshaped)
        x = x_reshaped.reshape(batch_size, self.num_nodes, seq_len, self.d_model)
        x = x.permute(0, 2, 1, 3)

        # ST-Transformer层处理
        for block in self.transformer_blocks:
            x = block(x, adj_matrix)

        # 提取预测窗口
        x = x[:, -self.pred_len:, :, :]

        # 生成预测
        predictions = self.prediction_head(x.reshape(-1, self.d_model))
        predictions = predictions.reshape(batch_size, self.pred_len, self.num_nodes)

        # 反标准化预测结果
        predictions = predictions * self.flow_std + self.flow_mean

        return predictions

class DualStreamSTTransformer(nn.Module):
    """双流时空Transformer模型 - 月级别模型
    
    一个流处理流量特征，一个流处理POI特征，通过加权融合两个预测结果
    """
    def __init__(self, num_nodes, input_dim, d_model, num_heads, num_layers, dropout, poi_dim, pred_len):
        super(DualStreamSTTransformer, self).__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.d_model = d_model
        self.poi_dim = poi_dim
        self.pred_len = pred_len
        
        # 注册标准化参数缓冲区
        self.register_buffer('flow_mean', torch.tensor(0.0))
        self.register_buffer('flow_std', torch.tensor(1.0))
        
        # ========== 流量流组件 ==========
        # 流量输入特征转换
        self.flow_embedding = nn.Linear(input_dim, d_model)
        
        # 位置编码 (两个流共享)
        self.pos_encoding = PositionalEncoding(d_model)
        
        # 流量流Transformer块
        self.flow_transformer_blocks = nn.ModuleList([
            STTransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # 流量流BatchNorm
        self.flow_bn = nn.BatchNorm1d(d_model)
        
        # 流量流预测头
        self.flow_prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.pred_len),
            # nn.ReLU()  # 确保流量输出非负
        )
        
        # ========== POI流组件 ==========
        # POI特征嵌入层
        self.poi_embedding = nn.Sequential(
            nn.Linear(poi_dim, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
        # POI流Transformer块
        self.poi_transformer_blocks = nn.ModuleList([
            STTransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # POI流BatchNorm
        self.poi_bn = nn.BatchNorm1d(d_model)
        
        # POI流预测头
        self.poi_prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.pred_len),
            # nn.ReLU()  # 确保流量输出非负
        )
        
        # ========== 融合机制 ==========
        # 权重生成器 - 基于两个流的预测结果
        self.weight_generator = nn.Sequential(
            nn.Linear(self.pred_len * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)  # 确保权重和为1
        )
    
    def set_standardization_params(self, mean, std):
        """设置标准化参数，用于预测值的反标准化"""
        self.flow_mean = torch.tensor(mean, dtype=torch.float32)
        self.flow_std = torch.tensor(std, dtype=torch.float32)
    
    def forward(self, x, time_encoding, node_features, poi_features=None, adj_matrix=None):
        """双流前向传播"""
        batch_size, seq_len, num_nodes = x.size()
        
        # ====================== 流量流处理 ======================
        # 准备流量输入特征
        x_flow = x.unsqueeze(-1)  # [batch_size, seq_len, num_nodes, 1]
        time_encoding_expand = time_encoding.unsqueeze(2).expand(-1, -1, self.num_nodes, -1)
        node_features_expand = node_features.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
        node_features_expand = node_features_expand.unsqueeze(-1)  # [batch_size, seq_len, num_nodes, 1]
        
        # 连接基本特征
        base_features = torch.cat([x_flow, time_encoding_expand, node_features_expand], dim=-1)
        
        # 特征转换
        flow_x = self.flow_embedding(base_features)
        
        # 应用位置编码
        flow_x = flow_x.permute(0, 2, 1, 3)
        flow_x_reshaped = flow_x.reshape(-1, seq_len, self.d_model)
        flow_x_reshaped = self.pos_encoding(flow_x_reshaped)
        flow_x = flow_x_reshaped.reshape(batch_size, self.num_nodes, seq_len, self.d_model)
        flow_x = flow_x.permute(0, 2, 1, 3)
        
        # 流量流Transformer层处理
        for block in self.flow_transformer_blocks:
            flow_x = block(flow_x, adj_matrix)
        
        # 聚合所有时间步信息
        flow_global = flow_x.mean(dim=1)  # [batch_size, num_nodes, d_model]
        
        # 应用BN层
        flow_flat = flow_global.reshape(-1, self.d_model)
        flow_bn = self.flow_bn(flow_flat)
        flow_features = flow_bn.reshape(batch_size, num_nodes, self.d_model)
        
        # 流量流预测头
        flow_flat = flow_features.reshape(-1, self.d_model)
        flow_predictions = self.flow_prediction_head(flow_flat)
        flow_predictions = flow_predictions.reshape(batch_size, num_nodes, self.pred_len)
        
        # 转置为期望的输出形状 [batch_size, pred_len, num_nodes]
        flow_predictions = flow_predictions.permute(0, 2, 1)
        
        # ====================== POI流处理 ======================
        if poi_features is not None:
            # 扩展POI特征以匹配序列长度
            poi_x = poi_features.unsqueeze(1).expand(-1, seq_len, -1, -1)
            
            # 特征嵌入
            poi_x_flat = poi_x.reshape(-1, self.poi_dim)
            poi_x_embedded = self.poi_embedding(poi_x_flat)
            poi_x = poi_x_embedded.reshape(batch_size, seq_len, num_nodes, self.d_model)
            
            # 应用位置编码
            poi_x = poi_x.permute(0, 2, 1, 3)
            poi_x_reshaped = poi_x.reshape(-1, seq_len, self.d_model)
            poi_x_reshaped = self.pos_encoding(poi_x_reshaped)
            poi_x = poi_x_reshaped.reshape(batch_size, num_nodes, seq_len, self.d_model)
            poi_x = poi_x.permute(0, 2, 1, 3)
            
            # POI流Transformer层处理
            for block in self.poi_transformer_blocks:
                poi_x = block(poi_x, adj_matrix)
            
            # 聚合所有时间步信息
            poi_global = poi_x.mean(dim=1)  # [batch_size, num_nodes, d_model]
            
            # 应用BN层
            poi_flat = poi_global.reshape(-1, self.d_model)
            poi_bn = self.poi_bn(poi_flat)
            poi_features_processed = poi_bn.reshape(batch_size, num_nodes, self.d_model)
            
            # POI流预测头
            poi_flat = poi_features_processed.reshape(-1, self.d_model)
            poi_predictions = self.poi_prediction_head(poi_flat)
            poi_predictions = poi_predictions.reshape(batch_size, num_nodes, self.pred_len)
            
            # 转置为期望的输出形状 [batch_size, pred_len, num_nodes]
            poi_predictions = poi_predictions.permute(0, 2, 1)
            
            # ====================== 融合两个流的预测 ======================
            # 为每个节点生成融合权重
            # 先扁平化预测结果用于权重生成
            flow_pred_flat = flow_predictions.reshape(batch_size * num_nodes, -1)
            poi_pred_flat = poi_predictions.reshape(batch_size * num_nodes, -1)
            
            # 拼接两个预测结果
            combined_preds = torch.cat([flow_pred_flat, poi_pred_flat], dim=1)
            
            # 生成权重
            weights = self.weight_generator(combined_preds)  # [batch_size*num_nodes, 2]
            
            # 分离两个流的权重
            flow_weight = weights[:, 0].unsqueeze(1)  # [batch_size*num_nodes, 1]
            poi_weight = weights[:, 1].unsqueeze(1)   # [batch_size*num_nodes, 1]
            
            # 加权融合预测结果
            weighted_flow = flow_pred_flat * flow_weight
            weighted_poi = poi_pred_flat * poi_weight
            
            # 求和得到最终预测
            final_predictions = weighted_flow + weighted_poi
            
            # 恢复形状
            final_predictions = final_predictions.reshape(batch_size, self.pred_len, num_nodes)
        else:
            print("找不到对应POI")
        
        return final_predictions