import pandas as pd
import matplotlib.pyplot as plt
from math import radians, cos, sin, asin, sqrt
import os

def haversine_distance(lng1, lat1, lng2, lat2):
    """计算两点间的地理距离（公里）"""
    # 将经纬度转换为弧度
    lng1, lat1, lng2, lat2 = map(radians, [lng1, lat1, lng2, lat2])
    
    # Haversine公式
    dlng = lng2 - lng1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlng/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # 地球平均半径，单位为公里
    
    return c * r

def filter_points_by_distance(df, distance_km=10.0, lng_col='LON', lat_col='LAT'):
    """筛选点，确保任意两点之间的距离大于阈值"""
    # 复制数据
    data = df.copy()
    
    # 初始化已选点列表和索引列表
    selected_points = []
    selected_indices = []
    
    # 获取所有点的坐标
    all_coords = data[[lng_col, lat_col]].values
    
    # 从第一个点开始
    selected_points.append(all_coords[0])
    selected_indices.append(0)
    
    # 遍历其余所有点
    for i in range(1, len(data)):
        point = all_coords[i]
        
        # 检查当前点与所有已选点的距离
        is_valid = True
        for selected_point in selected_points:
            dist = haversine_distance(point[0], point[1], selected_point[0], selected_point[1])
            if dist < distance_km:
                is_valid = False
                break
        
        # 如果当前点与所有已选点的距离都大于阈值，则保留
        if is_valid:
            selected_points.append(point)
            selected_indices.append(i)
    
    # 返回过滤后的DataFrame
    filtered_df = data.iloc[selected_indices].reset_index(drop=True)
    
    print(f"原始点数: {len(df)} → 过滤后点数: {len(filtered_df)} (保留 {len(filtered_df)/len(df)*100:.1f}%)")
    
    return filtered_df

def filter_new_zealand_nodes():
    """直接对NewZealand节点应用距离筛选"""
    # 读取节点特征文件
    nodes_file = 'NewZealand/node_feature.csv'
    nodes_df = pd.read_csv(nodes_file)
    
    print(f"读取到{len(nodes_df)}个节点")
    
    # 直接对所有节点应用10km距离筛选
    filtered_result = filter_points_by_distance(nodes_df, distance_km=10.0, lng_col='LON', lat_col='LAT')
    
    # 保存结果
    output_file = 'NewZealand/filtered_nodes_10km.csv'
    filtered_result.to_csv(output_file, index=False)
    print(f"筛选结果已保存到: {output_file}")
    
    # 可视化结果 - 创建两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 第一个子图：显示原始点
    ax1.scatter(nodes_df['LON'], nodes_df['LAT'], s=10, color='blue')
    ax1.set_title(f'原始: {len(nodes_df)} 个点')
    ax1.set_xlabel('经度')
    ax1.set_ylabel('纬度')
    ax1.grid(True, alpha=0.3)
    
    # 第二个子图：显示筛选后的点
    ax2.scatter(filtered_result['LON'], filtered_result['LAT'], s=10, color='red')
    ax2.set_title(f'筛选后: {len(filtered_result)} 个点')
    ax2.set_xlabel('经度')
    ax2.set_ylabel('纬度')
    ax2.grid(True, alpha=0.3)
    
    # 保存图表
    plt.tight_layout()
    plt.savefig('NewZealand/nodes_comparison.png', dpi=300)
    print("可视化结果已保存到: NewZealand/nodes_comparison.png")

if __name__ == "__main__":
    filter_new_zealand_nodes()