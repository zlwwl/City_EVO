from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import json
import os

# 确保您的项目中可以导入这些配置项
from city_config import CITY_PROFILES, CITY_PARAMETERS, SERVICE_VOLUME_TABLE

#辅助函数计算交通压力
def _calculate_capacity(lanes: int, truck_percent: float, ffs: float) -> float:
    """使用HCM公式计算道路小时设计容量"""
    # 将FFS从km/h转换为mph (HCM公式基于mph)
    free_flow_speed_mph = ffs * 0.621371
    effective_ffs = min(70, free_flow_speed_mph)
    
    numerator = 2200 + 10 * (effective_ffs - 50)
    denominator = 1 + (truck_percent / 100)
    ci = numerator / denominator
    total_capacity = ci * lanes
    return max(1.0, total_capacity)

#辅助函数判定道路服务水平（LOS）
def _determine_service_level(
    average_flow: float,
    num_lanes: int,
    truck_percent: float,
    volume_table: Dict
) -> str:
    """根据日均流量、车道数和卡车比例判断道路服务水平 (LOS)"""
    if num_lanes not in volume_table:
        return "N/A (车道数未在量表中定义)"

    lane_data = volume_table[num_lanes]
    
    volume_thresholds = None
    for truck_range, thresholds in lane_data.items():
        if truck_range[0] <= truck_percent < truck_range[1]:
            volume_thresholds = thresholds
            break
    
    if not volume_thresholds:
        return "N/A (卡车比例范围未定义)"

    levels = sorted(volume_thresholds.items(), key=lambda item: item[1])
    
    if average_flow <= levels[0][1]:
        return "A"
        
    for i in range(len(levels)):
        level, max_volume = levels[i]
        if average_flow <= max_volume:
            return level
            
    return "F"


def _determine_service_level_detail(
    average_flow: float,
    num_lanes: int,
    truck_percent: float,
    volume_table: Dict
) -> Tuple[str, Optional[float], Optional[str]]:
    """返回服务水平及对应的阈值信息"""
    service_level = _determine_service_level(average_flow, num_lanes, truck_percent, volume_table)

    if not isinstance(service_level, str) or service_level.startswith("N/A"):
        return service_level, None, None

    lane_data = volume_table.get(num_lanes)
    if not lane_data:
        return service_level, None, None

    volume_thresholds = None
    for truck_range, thresholds in lane_data.items():
        if truck_range[0] <= truck_percent < truck_range[1]:
            volume_thresholds = thresholds
            break

    if not volume_thresholds:
        return service_level, None, None

    levels = sorted(volume_thresholds.items(), key=lambda item: item[1])
    first_threshold = levels[0][1]

    if service_level == "A":
        return service_level, first_threshold, f"{first_threshold:.0f}"

    for level, max_volume in levels:
        if service_level == level:
            return service_level, max_volume, f"{max_volume:.0f}"

    # 对于F级，表示超过最高阈值
    last_threshold = levels[-1][1]
    if service_level == "F":
        return service_level, last_threshold, f">{last_threshold:.0f}"

    return service_level, None, None

#计算函数返回区域得分，交通压力，高压力区域判定以及道路服务水平判定
def calculate_region_metrics(
    city_name: str,
    node_feature_file: str,
    historical_flow_file: str,
    future_flow_file: str,
    year: int
) -> Dict[str, Dict[str, Any]]:
    """
    计算指定城市和年份下，各区域的核心分析指标。
    (版本更新：已根据要求，将单向数据乘以2以匹配双向服务量表)
    """
    print(f"--- 为城市 '{city_name}' 在 {year} 年进行区域指标计算 ---")

    # --- 1 & 2. 数据加载和准备 (此部分无变化) ---
    try:
        city_profile = CITY_PROFILES[city_name]
        city_params = CITY_PARAMETERS[city_name]
        df_nodes_all = pd.read_csv(node_feature_file)
        df_flow_hist = pd.read_csv(historical_flow_file)
        df_flow_future = pd.read_csv(future_flow_file)
    except FileNotFoundError as e:
        print(f"错误: 找不到数据文件 - {e}")
        return {}
    except KeyError:
        print(f"错误: 在 city_config.py 中未找到城市 '{city_name}' 的配置。")
        return {}
        
    df_flow_all = pd.concat([df_flow_hist, df_flow_future], ignore_index=True)
    df_flow_year = df_flow_all[df_flow_all['year'] == year].copy() 
    
    if df_flow_year.empty:
        print(f"警告: 流量数据中找不到 {year} 年的数据。")
        return {}

    available_years = sorted([y for y in df_nodes_all['Year'].unique() if y <= year], reverse=True)
    if not available_years:
        print(f"错误: 找不到年份小于等于 {year} 的节点特征数据。")
        return {}
    latest_feature_year = available_years[0]
    df_nodes = df_nodes_all[df_nodes_all['Year'] == latest_feature_year].copy()

    df_nodes['origin_id'] = df_nodes['origin_id'].astype(str)
    df_flow_year['node_id'] = df_flow_year['node_id'].astype(str)
    
    df_merged = pd.merge(df_nodes, df_flow_year, left_on='origin_id', right_on='node_id', how='left')
    df_merged[['average', 'peak']] = df_merged[['average', 'peak']].fillna(0)

    # --- 3. 核心计算 ---
    results = {}
    
    daily_flow_min, daily_flow_max = df_merged['average'].min(), df_merged['average'].max()
    poi_columns = list(city_profile['poi_column_mapping'].values())
    df_merged['poi_total'] = df_merged[poi_columns].sum(axis=1)
    poi_total_min, poi_total_max = df_merged['poi_total'].min(), df_merged['poi_total'].max()

    for _, row in df_merged.iterrows():
        region_id = row['origin_id']
        lanes = int(row['NumberOfLanes'])
        
        # 潜力得分和交通压力的计算仍基于原始单向数据
        capacity = _calculate_capacity(lanes, city_params['truck_percent'], city_params['FFS'])
        traffic_pressure = round(row['peak'] / capacity, 4) if capacity > 0 else 0
        
        vdaily_norm = (row['average'] - daily_flow_min) / (daily_flow_max - daily_flow_min) if daily_flow_max > daily_flow_min else 0
        poi_total_norm = (row['poi_total'] - poi_total_min) / (poi_total_max - poi_total_min) if poi_total_max > poi_total_min else 0
        s_vitality = (1 - city_profile['w_p']) * vdaily_norm + city_profile['w_p'] * poi_total_norm
        v_c_ratio = traffic_pressure
        sigmoid_term = 1 / (1 + np.exp(-city_profile['k'] * (v_c_ratio - city_profile['t'])))
        f_health = 1 - sigmoid_term
        potential_score = round(s_vitality * f_health, 4)

        # --- 修改点：在判断服务水平前，将流量和车道数转换为双向 ---
        two_way_average_flow = row['average'] * 2
        two_way_lanes = lanes * 2
        
        # 使用转换后的双向数据进行判断
        service_level, service_threshold_value, service_threshold_text = _determine_service_level_detail(
            average_flow=two_way_average_flow,
            num_lanes=two_way_lanes,
            truck_percent=city_params['truck_percent'],
            volume_table=SERVICE_VOLUME_TABLE
        )

        results[region_id] = {
            "potential_score": potential_score,
            "traffic_pressure": traffic_pressure,
            "is_high_pressure": traffic_pressure > 0.8,
            "service_level": service_level,
            "two_way_average_flow": two_way_average_flow,
            "two_way_lanes": two_way_lanes,
            "service_level_threshold_value": service_threshold_value,
            "service_level_threshold_text": service_threshold_text
        }
        
    return results

def get_neighborhood_by_ids(
    city_name: str,
    region_ids: List[str],
    data_dir: str = "./data",
    output_file: str = None
) -> Dict[str, List[str]]:
    """
    根据给定的区域ID列表，从带权重的邻接矩阵中提取其连接权重最高的3个邻近区域。

    Args:
        city_name (str): 城市名称 (例如: "London")。
        region_ids (List[str]): 需要查询邻居的区域ID列表。
        data_dir (str, optional): 包含城市数据文件夹的根目录。默认为 "./data"。
        output_file (str, optional): 如果提供，则将结果保存为JSON文件的路径。默认为 None。

    Returns:
        Dict[str, List[str]]: 一个字典，键是输入的区域ID，值是其权重最高的3个相邻区域ID的列表。
    """
    print(f"--- 开始为城市 '{city_name}' 提取 {len(region_ids)} 个区域的TOP3邻接关系 ---")
    
    # 1. 构建文件路径 (无变化)
    city_data_path = os.path.join(data_dir, city_name)
    adj_matrix_path = os.path.join(city_data_path, "adj_matrix.npy")
    node_feature_path = os.path.join(city_data_path, "node_feature.csv")

    # 2. 加载数据 (无变化)
    try:
        adj_matrix = np.load(adj_matrix_path)
        df_nodes = pd.read_csv(node_feature_path)
        # 使用最新的节点特征来获取ID顺序
        df_nodes = df_nodes.sort_values('Year', ascending=False).drop_duplicates('origin_id')
    except FileNotFoundError as e:
        print(f"[✗] 错误: 找不到所需文件 - {e}")
        return {}

    # 3. 创建ID与矩阵索引之间的映射关系 (无变化)
    all_ids = df_nodes['origin_id'].astype(str).tolist()
    id_to_index = {id_val: i for i, id_val in enumerate(all_ids)}
    
    if adj_matrix.shape[0] != len(all_ids):
        print(f"[✗] 错误: 邻接矩阵的维度 ({adj_matrix.shape[0]}) 与节点数 ({len(all_ids)}) 不匹配。")
        return {}

    # --- 4. 核心逻辑 (已按您的原始逻辑修改) ---
    neighborhood = {}
    for target_id in region_ids:
        target_id_str = str(target_id)
        if target_id_str not in id_to_index:
            print(f"[!] 警告: 区域ID '{target_id_str}' 在节点列表中未找到，已跳过。")
            neighborhood[target_id_str] = []
            continue
            
        # a. 找到目标ID在矩阵中的索引
        target_idx = id_to_index[target_id_str]
        
        # b. 在邻接矩阵中找到所有邻居的索引 (值 > 0)
        all_neighbor_indices = np.where(adj_matrix[target_idx] > 0)[0]
        
        # c. 如果没有邻居，则直接返回空列表
        if len(all_neighbor_indices) == 0:
            neighborhood[target_id_str] = []
            continue

        # d. 提取这些邻居对应的连接权重值
        neighbor_weights = adj_matrix[target_idx][all_neighbor_indices]
        
        # e. 根据权重值降序排序，获取排序后的索引
        sorted_indices = np.argsort(neighbor_weights)[::-1]
        
        # f. 选取权重最高的前3个邻居的原始索引
        top_3_indices = all_neighbor_indices[sorted_indices[:3]]
        
        # g. 将这3个邻居的索引转换回区域ID
        top_3_neighbor_ids = [all_ids[i] for i in top_3_indices]
        
        neighborhood[target_id_str] = top_3_neighbor_ids

    # 5. 如果指定了输出路径，则保存为JSON文件 (无变化)
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(neighborhood, f, indent=2, ensure_ascii=False)
            print(f"[✓] 邻接关系已成功保存到: {output_file}")
        except Exception as e:
            print(f"[✗] 保存JSON文件时出错: {e}")

    return neighborhood

def get_poi_and_lanes_for_ids(
    region_ids: List[str],
    year: int,
    node_feature_file: str
) -> Dict[str, Dict[str, Any]]:
    """
    根据给定的区域ID列表和年份，从节点特征文件中提取车道数和各类POI数据。

    Args:
        region_ids (List[str]): 需要提取特征的区域ID列表。
        year (int): 目标年份。
        node_feature_file (str): 节点特征文件 (node_feature.csv) 的路径。

    Returns:
        Dict[str, Dict[str, Any]]: 一个字典，键为区域ID，值为包含该区域车道数和POI信息的字典。
    """
    print(f"--- 正在从 '{os.path.basename(node_feature_file)}' 文件中为 {len(region_ids)} 个区域提取 {year} 年的特征 ---")
    
    try:
        df_nodes = pd.read_csv(node_feature_file)
    except FileNotFoundError:
        print(f"[✗] 错误: 找不到节点特征文件: {node_feature_file}")
        return {}

    # 确保ID为字符串类型以便匹配
    df_nodes['origin_id'] = df_nodes['origin_id'].astype(str)
    
    # 1. 筛选指定年份的数据
    df_year = df_nodes[df_nodes['Year'] == year]
    if df_year.empty:
        print(f"[!] 警告: 在节点特征文件中找不到 {year} 年的数据。")
        return {}

    # 2. 筛选出ID在列表中的区域
    # 使用 .isin() 方法进行高效筛选
    df_filtered = df_year[df_year['origin_id'].isin(region_ids)]
    
    if df_filtered.empty:
        print(f"[!] 警告: 在 {year} 年的数据中，未找到任何一个指定的区域ID。")
        return {}

    # 3. 定义需要提取的POI列
    poi_columns = [
        'Commercial_10km', 'Logistics_10km', 'Residential_10km',
        'Tourism_10km', 'Transit_Hub_10km', 'Transport_10km'
    ]

    # 4. 遍历筛选后的数据并构建结果字典
    results = {}
    for _, row in df_filtered.iterrows():
        origin_id = row['origin_id']
        features = {}
        
        # 提取车道数
        if 'NumberOfLanes' in row:
            features['NumberOfLanes'] = int(row['NumberOfLanes'])
        
        # 提取所有POI数据
        for poi_col in poi_columns:
            if poi_col in row:
                features[poi_col] = int(row[poi_col])
        
        results[origin_id] = features
    
    print(f"[✓] 成功提取了 {len(results)} 个区域的特征。")
    return results

def apply_multi_year_adjustments(
    adjustments_file: str,
    original_node_file: str,
    output_dir: str
) -> str:
    """
    应用多年度规划方案，生成一个包含历史和未来年份数据的、更新后的节点特征文件。

    Args:
        adjustments_file (str): 多年度规划方案的JSON文件路径。
        original_node_file (str): 原始的节点特征CSV文件路径。
        output_dir (str): 保存更新后文件的目录。

    Returns:
        str: 成功生成的新文件的完整路径，如果失败则返回None。
    """
    try:
        # 1. 加载规划方案和原始节点数据
        with open(adjustments_file, 'r', encoding='utf-8') as f:
            plan_data = json.load(f).get("multi_year_plan", {})
        
        df_original = pd.read_csv(original_node_file)
        print("  [i] 已成功加载规划方案和原始节点特征文件。")

    except FileNotFoundError as e:
        print(f"[✗] 错误: 找不到输入文件 - {e}")
        return None
    except Exception as e:
        print(f"[✗] 错误: 加载文件时出错 - {e}")
        return None

    # 2. 准备一个DataFrame来应用更改，初始状态为原始数据
    df_evolving = df_original.copy()
    
    # 3. 按年份顺序遍历规划方案并应用调整
    #    sorted(plan_data.items()) 可以确保我们按 2026, 2028, 2030... 的顺序进行
    for year_str, yearly_plan in sorted(plan_data.items()):
        year = int(year_str)
        print(f"  [->] 正在应用 {year} 年的规划调整...")

        # 找到应用当年变更的基准数据（优先使用已生成的最近年份）
        candidate_years = [y for y in df_evolving['Year'].unique() if y <= year]
        if candidate_years:
            base_year = max(candidate_years)
        else:
            base_year = df_evolving['Year'].min()

        df_base_for_year = df_evolving[df_evolving['Year'] == base_year].copy()
        
        # 将基准数据的年份更新为当前规划年份
        df_base_for_year['Year'] = year
        
        # 应用当前年份的所有调整
        num_changes_applied = 0
        for region_id, plan_details in yearly_plan.items():
            adjustments = plan_details.get("adjustments", {})
            
            # 找到要修改的行
            target_index = df_base_for_year[df_base_for_year['origin_id'].astype(str) == str(region_id)].index
            
            if not target_index.empty:
                # 对每个参数进行更新
                for param, values in adjustments.items():
                    if 'new_value' in values:
                        df_base_for_year.loc[target_index, param] = values['new_value']
                num_changes_applied += 1

        # 移除已有的同年份数据，避免重复
        df_evolving = df_evolving[df_evolving['Year'] != year]

        # 将应用了变更的新年份数据添加回主DataFrame
        df_evolving = pd.concat([df_evolving, df_base_for_year], ignore_index=True)
        print(f"      应用了 {num_changes_applied} 个区域的变更。")

    # 4. 保存最终的、包含所有年份的DataFrame
    new_filename = "node_feature_updated.csv"
    output_path = os.path.join(output_dir, new_filename)
    
    try:
        df_evolving.to_csv(output_path, index=False)
        return output_path
    except Exception as e:
        print(f"[✗] 错误: 保存更新后的文件时出错 - {e}")
        return None 
