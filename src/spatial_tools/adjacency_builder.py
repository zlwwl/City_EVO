import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
from geopy.distance import geodesic

def calculate_geo_distance_matrix(coords):
    """计算地理距离矩阵（单位：公里）"""
    n = len(coords)
    dist_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i+1, n):
            dist = geodesic(coords[i], coords[j]).kilometers
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
    
    return dist_matrix

def build_base_connectivity(coords, distance_threshold=8.0, min_neighbors=3, max_neighbors=8):
    """基于经纬度构建基础连接关系
    
    Args:
        coords: 坐标数组 [(lat, lon), ...]
        distance_threshold: 距离阈值（公里）
        min_neighbors: 每个节点最少连接数
        max_neighbors: 每个节点最多连接数
    
    Returns:
        numpy.ndarray: 基础邻接矩阵
        numpy.ndarray: 距离矩阵
    """
    n = len(coords)
    base_adj = np.zeros((n, n))
    
    print(f"计算地理距离矩阵...")
    dist_matrix = calculate_geo_distance_matrix(coords)
    
    print(f"构建基础连接关系...")
    print(f"- 距离阈值: {distance_threshold} 公里")
    print(f"- 每节点连接数: {min_neighbors}-{max_neighbors}")
    
    for i in range(n):
        # 获取距离排序（排除自身）
        distances = dist_matrix[i]
        sorted_indices = np.argsort(distances)[1:]  # 排除自身
        
        # 距离阈值内的所有节点
        threshold_neighbors = []
        for j in sorted_indices:
            if distances[j] <= distance_threshold:
                threshold_neighbors.append(j)
        
        # 确保每个节点至少有min_neighbors个连接
        guaranteed_neighbors = sorted_indices[:min_neighbors].tolist()
        
        # 限制最大连接数
        all_neighbors = list(set(threshold_neighbors + guaranteed_neighbors))
        all_neighbors = sorted(all_neighbors, key=lambda x: distances[x])
        final_neighbors = all_neighbors[:max_neighbors]
        
        # 建立连接
        for j in final_neighbors:
            base_adj[i, j] = 1.0
            base_adj[j, i] = 1.0
    
    # 输出连接统计
    connections_per_node = np.sum(base_adj, axis=1)
    print(f"连接统计:")
    print(f"- 平均每节点连接数: {np.mean(connections_per_node):.2f}")
    print(f"- 连接数范围: {int(np.min(connections_per_node))}-{int(np.max(connections_per_node))}")
    
    return base_adj, dist_matrix

def identify_corridors_by_geography(coords, base_adj, corridor_distance=100.0):
    """基于地理位置识别高速公路走廊
    
    Args:
        coords: 坐标数组
        base_adj: 基础邻接矩阵
        corridor_distance: 走廊内最大距离（公里）
    
    Returns:
        list: 走廊节点列表的列表
    """
    print("基于地理位置识别高速公路走廊...")
    
    # 使用NetworkX创建图
    G = nx.from_numpy_array(base_adj)
    
    # 获取连通分量
    connected_components = list(nx.connected_components(G))
    
    corridors = []
    
    for component in connected_components:
        component_indices = list(component)
        
        if len(component_indices) <= 3:
            corridors.append(component_indices)
            continue
        
        # 提取该连通分量的坐标
        component_coords = np.array([coords[i] for i in component_indices])
        
        try:
            # 使用主成分分析找到主要方向
            from sklearn.decomposition import PCA
            
            # 转换为适合PCA的格式 (纬度、经度)
            pca_coords = np.array([[coord[0], coord[1]] for coord in component_coords])
            
            pca = PCA(n_components=1)
            pca.fit(pca_coords)
            principal_direction = pca.components_[0]
            
            # 计算在主方向上的投影
            projections = np.dot(pca_coords, principal_direction)
            
            # 按投影排序，形成线性走廊
            sorted_indices = np.argsort(projections)
            sorted_component = [component_indices[i] for i in sorted_indices]
            
            corridors.append(sorted_component)
            
        except Exception as e:
            print(f"走廊识别错误: {e}")
            corridors.append(component_indices)
    
    print(f"识别到 {len(corridors)} 个高速公路走廊")
    
    # 打印走廊信息
    for i, corridor in enumerate(corridors):
        print(f"- 走廊 {i+1}: {len(corridor)} 个节点")
    
    return corridors

def build_enhanced_adjacency(node_info_path, output_path, visualize=True, 
                           distance_threshold=8.0, corridor_distance=100.0):
    """构建基于经纬度的增强版邻接矩阵
    
    Args:
        node_info_path: 节点信息文件路径
        output_path: 输出文件路径
        visualize: 是否生成可视化对比图
        distance_threshold: 基础连接距离阈值（公里）
        corridor_distance: 走廊连接距离阈值（公里）
    
    Returns:
        numpy.ndarray: 增强版邻接矩阵
    """
    print(f"开始构建基于经纬度的增强版邻接矩阵...")
    print(f"节点信息: {node_info_path}")
    print(f"输出路径: {output_path}")
    print(f"距离阈值: {distance_threshold} 公里")
    
    # 加载节点信息
    node_df = pd.read_csv(node_info_path)
    print(f"原始数据行数: {len(node_df)}")
    
    # 处理重复年份数据：每个SiteID只保留最新年份的数据
    if 'Year' in node_df.columns:
        print(f"检测到年份列，进行去重处理...")
        print(f"年份范围: {node_df['Year'].min()} - {node_df['Year'].max()}")
        print(f"唯一节点数: {node_df['SiteID'].nunique()}")
        
        # 去重：每个SiteID只保留最新年份的数据
        node_df = node_df.loc[node_df.groupby('SiteID')['Year'].idxmax()].reset_index(drop=True)
        print(f"去重后数据行数: {len(node_df)}")
    
    # 按SiteID排序
    if 'SiteID' in node_df.columns:
        node_df = node_df.sort_values('SiteID').reset_index(drop=True)
        
        # 重新编号SiteID为连续的0到n-1
        node_df['SiteID'] = range(len(node_df))
        print(f"重新编号后节点数: {len(node_df)}")
    
    # 检测坐标列
    print(f"CSV文件的列名: {node_df.columns.tolist()}")
    
    # 检测经度列
    lon_candidates = ['GPS_Longitude', 'Longitude', 'longitude', 'lon', 'LON']
    lon_column = None
    for col in lon_candidates:
        if col in node_df.columns:
            lon_column = col
            break
    
    if lon_column is None:
        raise ValueError(f"无法找到经度列。请确保CSV文件包含以下列之一: {lon_candidates}")
    
    # 检测纬度列
    lat_candidates = ['GPS_Latitude', 'Latitude', 'latitude', 'lat', 'LAT']
    lat_column = None
    for col in lat_candidates:
        if col in node_df.columns:
            lat_column = col
            break
    
    if lat_column is None:
        raise ValueError(f"无法找到纬度列。请确保CSV文件包含以下列之一: {lat_candidates}")
    
    print(f"使用坐标列: {lat_column}, {lon_column}")
    
    # 提取坐标 (纬度, 经度)
    coords = [(row[lat_column], row[lon_column]) for _, row in node_df.iterrows()]
    
    # 显示坐标范围
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    print(f"坐标范围:")
    print(f"- 纬度: {min(lats):.6f} ~ {max(lats):.6f}")
    print(f"- 经度: {min(lons):.6f} ~ {max(lons):.6f}")
    
    # 确保输出目录存在
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 构建基础邻接矩阵（使用新西兰优化参数）
    print("\n=== 构建基础连接层 ===")
    base_adj, dist_matrix = build_base_connectivity(
        coords, 
        distance_threshold=distance_threshold,
        min_neighbors=3,  # 新西兰优化参数
        max_neighbors=8   # 新西兰优化参数
    )
    
    # 添加二级连接层
    print("\n=== 添加二级连接层 ===")
    graph = nx.from_numpy_array(base_adj)
    second_level = np.zeros_like(base_adj)
    
    for i in tqdm(range(len(coords)), desc="处理二级连接"):
        neighbors = list(graph.neighbors(i))
        for n1 in neighbors:
            n1_neighbors = list(graph.neighbors(n1))
            for n2 in n1_neighbors:
                if n2 != i and base_adj[i, n2] == 0:
                    # 二级连接权重=0.5
                    second_level[i, n2] = 0.5
                    second_level[n2, i] = 0.5
    
    second_connections = np.sum(second_level > 0) // 2
    print(f"添加了 {second_connections} 个二级连接")
    
    # 识别走廊并添加走廊连接层
    print("\n=== 识别走廊连接层 ===")
    corridors = identify_corridors_by_geography(coords, base_adj, corridor_distance)
    
    corridor_level = np.zeros_like(base_adj)
    
    for corridor in corridors:
        if len(corridor) <= 3:
            continue
            
        # 在同一走廊内，距离较近的节点可以建立弱连接
        for i, node1 in enumerate(corridor):
            for node2 in corridor[i+1:]:
                if (base_adj[node1, node2] == 0 and 
                    second_level[node1, node2] == 0 and
                    dist_matrix[node1, node2] <= corridor_distance):
                    # 走廊连接权重=0.3
                    corridor_level[node1, node2] = 0.3
                    corridor_level[node2, node1] = 0.3
    
    corridor_connections = np.sum(corridor_level > 0) // 2
    print(f"添加了 {corridor_connections} 个走廊连接")
    
    # 整合多层连接
    print("\n=== 生成最终邻接矩阵 ===")
    multi_level_adj = base_adj + second_level + corridor_level
    
    # 应用距离衰减因子（使用新西兰优化参数）
    max_dist = np.max(dist_matrix)
    if max_dist > 0:
        norm_dist = dist_matrix / max_dist
        # 使用更温和的衰减因子 -1.0（新西兰优化参数）
        distance_factor = np.exp(-1.0 * norm_dist)
    else:
        distance_factor = np.ones_like(dist_matrix)
    
    # 生成最终邻接矩阵
    final_adj = multi_level_adj * distance_factor
    
    # 设置最小连接强度保护
    for i in range(len(coords)):
        for j in range(len(coords)):
            if base_adj[i, j] > 0:
                # 直接相连，强度至少0.7
                final_adj[i, j] = max(final_adj[i, j], 0.7)
            elif second_level[i, j] > 0:
                # 二级连接，强度至少0.3
                final_adj[i, j] = max(final_adj[i, j], 0.3)
            elif corridor_level[i, j] > 0:
                # 走廊连接，强度至少0.1
                final_adj[i, j] = max(final_adj[i, j], 0.1)
    
    # 确保对称性
    final_adj = (final_adj + final_adj.T) / 2
    
    # 保存结果
    np.save(output_path, final_adj)
    print(f"增强版邻接矩阵已保存至: {output_path}")
    
    # 输出统计信息
    print(f"\n=== 邻接矩阵统计 ===")
    print(f"矩阵维度: {final_adj.shape}")
    print(f"非零元素数: {np.count_nonzero(final_adj)}")
    print(f"稀疏度: {np.count_nonzero(final_adj) / (final_adj.shape[0] * final_adj.shape[1]):.4f}")
    print(f"连接强度范围: {final_adj[final_adj > 0].min():.4f} ~ {final_adj.max():.4f}")
    
    # 可视化对比
    if visualize:
        viz_path = str(output_path).replace('.npy', '_comparison.png')
        plot_adjacency_comparison(base_adj, final_adj, viz_path)
    
    # 保存去重后的节点信息
    filtered_nodes_path = str(output_path).replace('.npy', '_nodes_used.csv')
    node_df.to_csv(filtered_nodes_path, index=False)
    print(f"使用的节点信息已保存至: {filtered_nodes_path}")
    
    return final_adj

def plot_adjacency_comparison(original_adj, enhanced_adj, output_path):
    """可视化对比原始和增强版邻接矩阵"""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # 绘制原始邻接矩阵
    im1 = ax1.imshow(original_adj, cmap='Blues')
    ax1.set_title("Base Connection Matrix")
    ax1.set_xlabel("Node Index")
    ax1.set_ylabel("Node Index")
    fig.colorbar(im1, ax=ax1)
    
    # 绘制增强版邻接矩阵
    im2 = ax2.imshow(enhanced_adj, cmap='Blues')
    ax2.set_title("Enhanced Adjacency Matrix")
    ax2.set_xlabel("Node Index")
    ax2.set_ylabel("Node Index")
    fig.colorbar(im2, ax=ax2)
    
    # 绘制差异矩阵
    diff_matrix = enhanced_adj - original_adj
    im3 = ax3.imshow(diff_matrix, cmap='RdBu_r')
    ax3.set_title("Enhanced Connections (Blue=Added)")
    ax3.set_xlabel("Node Index")
    ax3.set_ylabel("Node Index")
    fig.colorbar(im3, ax=ax3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"邻接矩阵对比图已保存至: {output_path}")

if __name__ == "__main__":
    # 处理新西兰数据（使用新西兰优化参数）
    input_file = "NewZealand/node_feature.csv"  # 修改为新西兰路径
    output_file = "NewZealand/adj_matrix.npy"   # 修改为新西兰路径
    
    print("=== 处理新西兰交通网络数据（优化版本） ===")
    
    # 构建增强版邻接矩阵
    enhanced_adj = build_enhanced_adjacency(
        node_info_path=input_file,
        output_path=output_file,
        visualize=True,
        distance_threshold=8.0,   # 新西兰优化：8公里基础连接阈值
        corridor_distance=100.0   # 新西兰优化：100公里走廊距离阈值
    )
    
    print("=== 新西兰交通网络邻接矩阵构建完成 ===")