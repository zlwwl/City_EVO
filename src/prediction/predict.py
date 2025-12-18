# (除了run函数，其他部分与之前版本相同，为完整性一并提供)
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import time
import math
import os
import random

def set_global_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

class PositionalEncoding(nn.Module):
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
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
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
        Q = self.q_linear(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if adj_matrix is not None:
            adj_matrix = adj_matrix.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            scores = scores * adj_matrix
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attention = torch.softmax(scores, dim=-1)
        if not self.training:
            x = torch.matmul(attention, V)
        else:
            x = torch.matmul(self.dropout(attention), V)

        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.out_linear(x)

class STTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(STTransformerBlock, self).__init__()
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
        
        x_space = x.reshape(batch_size * seq_len, num_nodes, -1)
        if adj_matrix is not None:
            adj_matrix = adj_matrix.unsqueeze(0).expand(batch_size * seq_len, -1, -1)
        space_out = self.spatial_attention(x_space, x_space, x_space, adj_matrix=adj_matrix)
        space_out = space_out.reshape(batch_size, seq_len, num_nodes, -1)
        x = self.norm1(x + (space_out if not self.training else self.dropout(space_out)))

        x_time = x.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, seq_len, -1)
        time_out = self.temporal_attention(x_time, x_time, x_time)
        time_out = time_out.reshape(batch_size, num_nodes, seq_len, -1).permute(0, 2, 1, 3)
        x = self.norm2(x + (time_out if not self.training else self.dropout(time_out)))

        ff_out = self.ff(x.reshape(-1, x.size(-1))).reshape(x.shape)
        x = self.norm3(x + (ff_out if not self.training else self.dropout(ff_out)))
        
        return x

class DualStreamSTTransformer(nn.Module):
    def __init__(self, num_nodes, input_dim, d_model, num_heads, num_layers, dropout, poi_dim, pred_len):
        super(DualStreamSTTransformer, self).__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model
        self.poi_dim = poi_dim
        self.pred_len = pred_len
        
        self.register_buffer('flow_mean', torch.tensor(0.0))
        self.register_buffer('flow_std', torch.tensor(1.0))
        
        self.flow_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.flow_transformer_blocks = nn.ModuleList([
            STTransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)
        ])
        self.flow_bn = nn.BatchNorm1d(d_model)
        self.flow_prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_len)
        )
        
        self.poi_embedding = nn.Sequential(
            nn.Linear(poi_dim, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.poi_transformer_blocks = nn.ModuleList([
            STTransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)
        ])
        self.poi_bn = nn.BatchNorm1d(d_model)
        self.poi_prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_len)
        )
        
        self.weight_generator = nn.Sequential(
            nn.Linear(pred_len * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
    
    def set_standardization_params(self, mean, std):
        self.flow_mean = torch.tensor(mean, dtype=torch.float32)
        self.flow_std = torch.tensor(std, dtype=torch.float32)
    
    def forward(self, x, time_encoding, node_features, poi_features, adj_matrix=None):
        batch_size, seq_len, num_nodes = x.size()
        
        x_flow = x.unsqueeze(-1)
        time_encoding_expand = time_encoding.unsqueeze(2).expand(-1, -1, self.num_nodes, -1)
        node_features_expand = node_features.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1).unsqueeze(-1)
        base_features = torch.cat([x_flow, time_encoding_expand, node_features_expand], dim=-1)
        
        flow_x = self.flow_embedding(base_features)
        flow_x = flow_x.permute(0, 2, 1, 3)
        flow_x_reshaped = flow_x.reshape(-1, seq_len, self.d_model)
        flow_x_reshaped = self.pos_encoding(flow_x_reshaped)
        flow_x = flow_x_reshaped.reshape(batch_size, self.num_nodes, seq_len, self.d_model).permute(0, 2, 1, 3)
        
        for block in self.flow_transformer_blocks:
            flow_x = block(flow_x, adj_matrix)
        
        flow_global = flow_x.mean(dim=1)
        flow_flat = flow_global.reshape(-1, self.d_model)
        flow_bn = self.flow_bn(flow_flat)
        flow_features = flow_bn.reshape(batch_size, num_nodes, self.d_model)
        flow_predictions = self.flow_prediction_head(flow_features.reshape(-1, self.d_model))
        flow_predictions = flow_predictions.reshape(batch_size, num_nodes, self.pred_len).permute(0, 2, 1)
        
        poi_x = poi_features.unsqueeze(1).expand(-1, seq_len, -1, -1)
        poi_x_flat = poi_x.reshape(-1, self.poi_dim)
        poi_x_embedded = self.poi_embedding(poi_x_flat)
        poi_x = poi_x_embedded.reshape(batch_size, seq_len, num_nodes, self.d_model)
        
        poi_x = poi_x.permute(0, 2, 1, 3)
        poi_x_reshaped = poi_x.reshape(-1, seq_len, self.d_model)
        poi_x_reshaped = self.pos_encoding(poi_x_reshaped)
        poi_x = poi_x_reshaped.reshape(batch_size, num_nodes, seq_len, self.d_model).permute(0, 2, 1, 3)
        
        for block in self.poi_transformer_blocks:
            poi_x = block(poi_x, adj_matrix)
        
        poi_global = poi_x.mean(dim=1)
        poi_flat = poi_global.reshape(-1, self.d_model)
        poi_bn = self.poi_bn(poi_flat)
        poi_features_processed = poi_bn.reshape(batch_size, num_nodes, self.d_model)
        poi_predictions = self.poi_prediction_head(poi_features_processed.reshape(-1, self.d_model))
        poi_predictions = poi_predictions.reshape(batch_size, num_nodes, self.pred_len).permute(0, 2, 1)
        
        flow_pred_flat = flow_predictions.reshape(batch_size * num_nodes, -1)
        poi_pred_flat = poi_predictions.reshape(batch_size * num_nodes, -1)
        combined_preds = torch.cat([flow_pred_flat, poi_pred_flat], dim=1)
        weights = self.weight_generator(combined_preds)
        
        final_predictions = (flow_pred_flat * weights[:, 0].unsqueeze(1) + 
                           poi_pred_flat * weights[:, 1].unsqueeze(1))
        final_predictions = final_predictions.reshape(batch_size, self.pred_len, num_nodes)
        
        final_predictions = final_predictions * self.flow_std + self.flow_mean
        
        return final_predictions

def get_city_specific_config(city):
    city_configs = {
        'London': {'normal_start_year': 2015, 'normal_end_year': 2019, 'recovery_year': 2023},
        'California': {'normal_start_year': 2017, 'normal_end_year': 2019, 'recovery_year': 2021},
        'NewZealand': {'normal_start_year': 2013, 'normal_end_year': 2019, 'recovery_year': 2021}
    }
    return city_configs.get(city, {'normal_start_year': 2015, 'normal_end_year': 2019, 'recovery_year': 2023})

class TrafficPredictor:
    def __init__(self, city, node_feature_file, output_dir, seed=42, percentile=5, 
                 recovery_year=None, normal_period=None):
        set_global_seeds(seed)
        
        self.city = city
        self.node_feature_file = node_feature_file
        self.output_dir = Path(output_dir)
        self.percentile = percentile
        
        city_config = get_city_specific_config(city)
        self.recovery_year = recovery_year if recovery_year is not None else city_config['recovery_year']
        self.normal_period = normal_period if normal_period is not None else f"{city_config['normal_start_year']}-{city_config['normal_end_year']}"
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.start_predict_year = self.recovery_year + 1
        self.end_predict_year = 2035
        self.num_years = self.end_predict_year - self.start_predict_year + 1
        
        self.setup_file_paths()
        self.seq_len = 6
        self.pred_len = 6
        self.flow_mean = {'peak': 0.0, 'average': 0.0}
        self.flow_std = {'peak': 1.0, 'average': 1.0}
        self.predicted_months = {'peak': {}, 'average': {}}
        self.historical_percentiles = {'peak': None, 'average': None}
        
        print(f"Initializing Predictor for {city}")
        
        self.load_node_feature_data()
    
    def setup_file_paths(self):
        self.peak_model_path = Path(f"Monthly/{self.city}/peak/checkpoints/best_normal_period_model.pt")
        self.avg_model_path = Path(f"Monthly/{self.city}/average/checkpoints/best_normal_period_model.pt")
        self.flow_path_peak = Path(f"data/{self.city}/flow_peak_monthly.csv")
        self.flow_path_avg = Path(f"data/{self.city}/flow_average_monthly.csv")
        self.adjacency_path = Path(f"data/{self.city}/adj_matrix.npy")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_node_feature_data(self):
        if not Path(self.node_feature_file).exists():
            raise FileNotFoundError(f"指定的节点特征文件未找到: {self.node_feature_file}")
        
        self.poi_df = pd.read_csv(self.node_feature_file)
        self.poi_df['origin_id'] = self.poi_df['origin_id'].astype(str).str.strip()
        self.poi_df['Year'] = self.poi_df['Year'].astype(int)
        
        self.available_years = sorted(self.poi_df['Year'].unique())
        self.last_available_feature_year = max(self.available_years)

    def compute_historical_percentiles(self):
        for mode in ['peak', 'average']:
            flow_df = self.peak_df if mode == 'peak' else self.avg_df
            self.process_monthly_data(flow_df)
            node_percentiles = np.zeros(len(self.node_ids))
            
            for i, origin_id in enumerate(self.node_ids):
                if origin_id in self.monthly_df.columns:
                    valid_data = self.monthly_df[origin_id].values[self.monthly_df[origin_id].values > 0]
                    if len(valid_data) > 0:
                        node_percentiles[i] = np.percentile(valid_data, self.percentile)
                    else:
                        node_percentiles[i] = 1.0
                else:
                    node_percentiles[i] = 1.0
            
            self.historical_percentiles[mode] = node_percentiles
    
    def apply_negative_value_correction(self, predictions, mode):
        percentiles = self.historical_percentiles[mode]
        corrected_predictions = predictions.copy()
        negative_mask = corrected_predictions < 0
        
        if np.any(negative_mask):
            corrected_predictions[negative_mask] = np.interp(np.where(negative_mask)[0], np.arange(len(percentiles)), percentiles)
        
        return corrected_predictions
    
    def run(self):
        self.load_node_info()
        self.load_flow_data()
        self.compute_historical_percentiles()
        
        print(f"Starting prediction from recovery year: {self.current_year}")
        # --- MODIFICATION: Replaced looping print with a single summary print ---
        print(f"\n======= Predicting traffic flow from {self.start_predict_year} to {self.end_predict_year} =======")
        
        results = []
        for year_idx in range(self.num_years):
            target_year = self.current_year + year_idx
            # --- MODIFICATION: Removed the print statement from the loop ---
            # print(f"\n======= Predicting Year {target_year+1} =======")
            
            peak_results = self.predict_for_year(target_year, 'peak')
            avg_results = self.predict_for_year(target_year, 'average')
            
            for node_idx, origin_id in enumerate(self.node_ids):
                results.append({
                    'node_id': origin_id,
                    'year': target_year + 1,
                    'peak': int(peak_results['final_result'][node_idx]),
                    'average': int(avg_results['final_result'][node_idx])
                })
            
            for i, date in enumerate(self.predict_dates):
                month_key = date.strftime('%Y-%m')
                self.predicted_months['peak'][month_key] = peak_results['monthly_predictions'][i]
                self.predicted_months['average'][month_key] = avg_results['monthly_predictions'][i]
        
        output_path = self.save_results(results)
        return results, output_path
    
    def load_node_info(self):
        self.poi_df['origin_id'] = self.poi_df['origin_id'].astype(str).str.strip()
        unique_nodes = self.poi_df.groupby('origin_id').first().reset_index()
        self.node_ids = unique_nodes['origin_id'].values
    
    def load_flow_data(self):
        self.peak_df = pd.read_csv(self.flow_path_peak, index_col=0)
        self.peak_df.index = pd.to_datetime(self.peak_df.index)
        self.avg_df = pd.read_csv(self.flow_path_avg, index_col=0)
        self.avg_df.index = pd.to_datetime(self.avg_df.index)
        
        self.current_year = self.recovery_year
        peak_years, avg_years = set(self.peak_df.index.year), set(self.avg_df.index.year)
        if self.current_year not in peak_years or self.current_year not in avg_years:
            available_years = sorted(list(peak_years & avg_years))
            if available_years:
                self.current_year = max(available_years)
                print(f"Warning: Recovery year not in data. Using latest available year: {self.current_year}")
            else:
                raise ValueError("No common years found in peak and average data")
    
    def predict_for_year(self, year, mode):
        # print(f"Predicting {mode} mode for year {year+1}") # Optional: can be uncommented for debugging
        
        model_path = self.peak_model_path if mode == 'peak' else self.avg_model_path
        flow_df = self.peak_df if mode == 'peak' else self.avg_df
        
        self.process_monthly_data(flow_df)
        self.generate_time_encoding()
        model = self.load_normal_period_model(model_path, mode)
        
        self.predict_dates = [pd.Timestamp(f"{year+1}-{month:02d}-01") for month in range(1, 13)]
        
        node_features = self.get_lane_features(year+1)
        poi_features = self.get_poi_features(year+1, year)
        
        first_inputs = self.prepare_prediction_input(year, phase=1)
        first_pred = self.predict_phase(model, first_inputs, poi_features, node_features, mode)
        first_pred = self.apply_negative_value_correction(first_pred, mode)
        
        second_inputs = self.prepare_prediction_input(year, phase=2, first_pred=first_pred)
        second_pred = self.predict_phase(model, second_inputs, poi_features, node_features, mode)
        second_pred = self.apply_negative_value_correction(second_pred, mode)
        
        all_predictions = np.concatenate([first_pred, second_pred], axis=0)
        
        final_results = np.max(all_predictions, axis=0) if mode == 'peak' else np.mean(all_predictions[-3:], axis=0)
        final_results = self.apply_negative_value_correction(final_results, mode)
        
        return {'monthly_predictions': all_predictions, 'final_result': final_results}
    
    def load_normal_period_model(self, model_path, mode):
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        config = checkpoint.get('config', {})
        self.flow_mean[mode] = checkpoint.get('flow_mean', 0.0)
        self.flow_std[mode] = checkpoint.get('flow_std', 1.0)
        self.current_mode = mode
        
        model = DualStreamSTTransformer(
            num_nodes=len(self.node_ids), input_dim=1 + 4 + 1,
            d_model=config.get('d_model', 256), num_heads=config.get('num_heads', 8),
            num_layers=config.get('num_layers', 2), dropout=config.get('dropout', 0.1),
            poi_dim=12, pred_len=self.pred_len).to(self.device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.set_standardization_params(self.flow_mean[mode], self.flow_std[mode])
        return model
    
    def predict_phase(self, model, inputs, poi_features, node_features, mode):
        input_seq = np.concatenate([inputs['hist_seq'], inputs['recent_seq']], axis=0)
        input_time = np.concatenate([inputs['hist_time'], inputs['recent_time']], axis=0)
        input_seq = (input_seq - self.flow_mean[mode]) / self.flow_std[mode]
        
        input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).to(self.device)
        time_tensor = torch.FloatTensor(input_time).unsqueeze(0).to(self.device)
        poi_tensor = torch.FloatTensor(poi_features).to(self.device)
        
        with torch.no_grad():
            pred = model(input_tensor, time_tensor, node_features, poi_tensor)
        return pred.squeeze().cpu().numpy()
    
    def process_monthly_data(self, df):
        self.monthly_df = df.copy()
        self.timestamps = self.monthly_df.index.values
        flow_data = [self.monthly_df.get(origin_id, pd.Series(np.zeros(len(self.timestamps)))).values for origin_id in self.node_ids]
        self.flow_data = np.stack(flow_data, axis=1)
    
    def generate_time_encoding(self):
        dates = pd.to_datetime(self.timestamps)
        quarters = (dates.month - 1) // 3 + 1
        months = dates.month
        self.time_encoding = np.c_[np.sin(2 * np.pi * quarters / 4), np.cos(2 * np.pi * quarters / 4),
                                   np.sin(2 * np.pi * months / 12), np.cos(2 * np.pi * months / 12)]
    
    def prepare_prediction_input(self, year, phase, first_pred=None):
        if phase == 1:
            if year == self.recovery_year:
                year_indices = [i for i, date in enumerate(self.timestamps) if pd.Timestamp(date).year == year]
                recent_seq, recent_time = (self.flow_data[year_indices[6:12]], self.time_encoding[year_indices[6:12]])
                hist_seq, hist_time = (self.flow_data[year_indices[0:6]], self.time_encoding[year_indices[0:6]])
            else:
                recent_seq = np.array([self.predicted_months[self.current_mode][f"{year}-{7+i:02d}"] for i in range(6)])
                hist_seq = np.array([self.predicted_months[self.current_mode][f"{year}-{1+i:02d}"] for i in range(6)])
                recent_time, hist_time = self.generate_time_codes(year, 7, 12), self.generate_time_codes(year, 1, 6)
        else:
            recent_seq, recent_time = first_pred, self.generate_time_codes(year + 1, 1, 6)
            if year == self.recovery_year:
                year_indices = [i for i, date in enumerate(self.timestamps) if pd.Timestamp(date).year == year]
                hist_seq, hist_time = (self.flow_data[year_indices[0:6]], self.time_encoding[year_indices[0:6]])
            else:
                hist_seq = np.array([self.predicted_months[self.current_mode][f"{year}-{1+i:02d}"] for i in range(6)])
                hist_time = self.generate_time_codes(year, 1, 6)
        return {'hist_seq': hist_seq, 'hist_time': hist_time, 'recent_seq': recent_seq, 'recent_time': recent_time}
    
    def generate_time_codes(self, year, start_month, end_month):
        time_codes = []
        for month in range(start_month, start_month + 6):
            effective_month = month if month <= 12 else month - 12
            quarter = (effective_month - 1) // 3 + 1
            time_codes.append([np.sin(2*np.pi*quarter/4), np.cos(2*np.pi*quarter/4),
                               np.sin(2*np.pi*effective_month/12), np.cos(2*np.pi*effective_month/12)])
        return np.array(time_codes)

    def get_lane_features(self, year):
        if year in self.available_years:
            use_year = year
        else:
            use_year = self.last_available_feature_year
            # print(f"    - (Info) Year {year} not found in feature file, using features from {use_year} instead.")

        year_poi = self.poi_df[self.poi_df['Year'] == use_year]
        if year_poi.empty:
            raise ValueError(f"在节点特征文件中找不到年份 {use_year} 的车道数据。")
        
        lanes_map = year_poi.set_index('origin_id')['NumberOfLanes']
        lanes = lanes_map.reindex(self.node_ids).fillna(1.0).values
        
        lanes_normalized = (lanes - lanes.mean()) / (lanes.std() if lanes.std() > 0 else 1.0)
        return torch.FloatTensor(lanes_normalized).to(self.device)

    def get_poi_features(self, current_year, prev_year):
        if current_year in self.available_years:
            use_current_year = current_year
        else:
            use_current_year = self.last_available_feature_year
            # print(f"    - (Info) Current year {current_year} not found, using features from {use_current_year}.")

        if prev_year in self.available_years:
            use_prev_year = prev_year
        else:
            use_prev_year = self.last_available_feature_year
            # print(f"    - (Info) Previous year {prev_year} not found, using features from {use_prev_year}.")
            
        current_poi = self.poi_df[self.poi_df['Year'] == use_current_year]
        if current_poi.empty:
            raise ValueError(f"在节点特征文件中找不到年份 {use_current_year} 的POI数据。")
        prev_poi = self.poi_df[self.poi_df['Year'] == use_prev_year]
        if prev_poi.empty:
            raise ValueError(f"在节点特征文件中找不到年份 {use_prev_year} 的POI数据。")
            
        poi_columns = ['Commercial_10km', 'Logistics_10km', 'Residential_10km', 
                      'Tourism_10km', 'Transit_Hub_10km', 'Transport_10km']
        
        current_map = current_poi.set_index('origin_id')[poi_columns]
        prev_map = prev_poi.set_index('origin_id')[poi_columns]
        
        current_features = current_map.reindex(self.node_ids).fillna(0).values
        prev_features = prev_map.reindex(self.node_ids).fillna(0).values
        
        poi_features = np.concatenate([current_features, prev_features], axis=1)
        poi_features = poi_features[np.newaxis, :, :]
        
        poi_mean = poi_features.mean(axis=(0, 1), keepdims=True)
        poi_std = poi_features.std(axis=(0, 1), keepdims=True)
        poi_std[poi_std == 0] = 1.0
        return (poi_features - poi_mean) / poi_std
    
    def save_results(self, results):
        df = pd.DataFrame(results)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        simple_output_path = self.output_dir / "flow_yearly_predict.csv"
        df.to_csv(simple_output_path, index=False)
        print(f"Prediction results saved to: {simple_output_path}")
        
        backup_filename = f"flow_yearly_predict_{timestamp}.csv"
        backup_path = self.output_dir / backup_filename
        df.to_csv(backup_path, index=False)
        
        return simple_output_path

def main():
    parser = argparse.ArgumentParser(description='Traffic Flow Prediction with Updated Features')
    parser.add_argument('--city', type=str, required=True, choices=['London', 'California', 'NewZealand'], 
                       help='City to predict')
    parser.add_argument('--node-feature-file', '-f', type=str, required=True,
                       help='包含历史和未来年份规划的节点特征文件路径 (例如: node_feature_updated.csv)')
    parser.add_argument('--output-dir', '-o', type=str, default=".",
                       help='保存预测结果的输出目录')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--percentile', type=int, default=5, help='Percentile for negative value replacement')
    
    args = parser.parse_args()
    
    city_config = get_city_specific_config(args.city)
    
    try:
        predictor = TrafficPredictor(
            city=args.city,
            node_feature_file=args.node_feature_file,
            output_dir=args.output_dir,
            seed=args.seed,
            percentile=args.percentile,
            recovery_year=city_config['recovery_year'],
            normal_period=f"{city_config['normal_start_year']}-{city_config['normal_end_year']}"
        )
        
        results, output_path = predictor.run()
        
        print(f"\n[SUCCESS] {args.city} prediction completed: {len(results)} records saved")
        
    except Exception as e:
        print(f"\n[ERROR] {args.city} prediction failed: {e}")

if __name__ == "__main__":
    main()