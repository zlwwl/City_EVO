import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_london_distance_matrix(file_path):
    """分析伦敦距离矩阵，为参数调整提供数据支撑"""
    
    print("=== 伦敦交通网络距离矩阵分析 ===")
    
    # 读取距离矩阵
    df = pd.read_csv(file_path, index_col=0)
    print(f"节点数量: {len(df)}")
    
    # 转换为numpy数组
    dist_matrix = df.values
    
    # 提取所有非零距离
    distances = dist_matrix[dist_matrix > 0]
    print(f"总距离对数: {len(distances)}")
    print(f"距离范围: {distances.min():.4f} ~ {distances.max():.4f} 公里")
    print(f"平均距离: {distances.mean():.4f} 公里")
    print(f"中位数距离: {np.median(distances):.4f} 公里")
    
    # 距离分布统计
    print(f"\n=== 距离分布统计 ===")
    ranges = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100)]
    for min_d, max_d in ranges:
        count = np.sum((distances >= min_d) & (distances < max_d))
        pct = count / len(distances) * 100
        print(f"{min_d}-{max_d}公里: {count:4d} 对 ({pct:5.1f}%)")
    
    # 百分位数分析
    print(f"\n=== 距离百分位数 ===")
    percentiles = [5, 10, 25, 50, 75, 90, 95, 99]
    for p in percentiles:
        value = np.percentile(distances, p)
        print(f"{p:2d}%: {value:6.4f} 公里")
    
    # 每个节点的最近邻居分析
    print(f"\n=== 最近邻居分析 ===")
    n_neighbors = [1, 2, 3, 4, 5, 10]
    
    nearest_stats = {}
    for k in n_neighbors:
        k_nearest = []
        for i in range(len(dist_matrix)):
            row = dist_matrix[i]
            row_sorted = np.sort(row[row > 0])  # 排除0值并排序
            if len(row_sorted) >= k:
                k_nearest.append(row_sorted[k-1])  # 第k近的邻居
        
        if k_nearest:
            nearest_stats[k] = {
                'mean': np.mean(k_nearest),
                'median': np.median(k_nearest),
                'std': np.std(k_nearest),
                'min': np.min(k_nearest),
                'max': np.max(k_nearest)
            }
            
            print(f"第{k}近邻: 平均={nearest_stats[k]['mean']:.4f}, "
                  f"中位数={nearest_stats[k]['median']:.4f}, "
                  f"范围=[{nearest_stats[k]['min']:.4f}, {nearest_stats[k]['max']:.4f}]")
    
    # 连接密度分析（不同距离阈值下的连接数）
    print(f"\n=== 连接密度分析 ===")
    thresholds = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]
    
    for threshold in thresholds:
        # 计算在该阈值下每个节点的平均连接数
        connections = []
        for i in range(len(dist_matrix)):
            count = np.sum((dist_matrix[i] > 0) & (dist_matrix[i] <= threshold))
            connections.append(count)
        
        avg_connections = np.mean(connections)
        min_connections = np.min(connections)
        max_connections = np.max(connections)
        
        print(f"阈值{threshold:4.1f}公里: 平均连接={avg_connections:5.1f}, "
              f"范围=[{min_connections:2d}, {max_connections:2d}]")
    
    # 基于分析结果的参数建议
    print(f"\n=== 参数建议 ===")
    
    # 基础连接阈值建议
    p25_dist = np.percentile(distances, 25)
    first_neighbor_avg = nearest_stats[1]['mean']
    second_neighbor_avg = nearest_stats[2]['mean']
    
    print(f"建议参数:")
    print(f"1. distance_threshold (基础连接): {first_neighbor_avg*1.2:.1f} 公里")
    print(f"   理由: 第1近邻平均距离({first_neighbor_avg:.3f}) × 1.2")
    
    print(f"2. min_neighbors: 2-3")
    print(f"   理由: 确保网络连通性，避免孤立节点")
    
    print(f"3. max_neighbors: 4-6")  
    print(f"   理由: 基于第5近邻距离({nearest_stats[5]['mean']:.3f})控制过度连接")
    
    corridor_threshold = np.percentile(distances, 75)
    print(f"4. corridor_distance: {corridor_threshold:.1f} 公里")
    print(f"   理由: 75%百分位数距离，覆盖大部分中等距离连接")
    
    # 可视化
    create_distance_plots(distances, nearest_stats, thresholds)
    
    return {
        'distances': distances,
        'nearest_stats': nearest_stats,
        'suggested_params': {
            'distance_threshold': round(first_neighbor_avg * 1.2, 1),
            'min_neighbors': 2,
            'max_neighbors': 5,
            'corridor_distance': round(corridor_threshold, 1)
        }
    }

def create_distance_plots(distances, nearest_stats, thresholds):
    """创建距离分析可视化图表"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 距离分布直方图
    ax1.hist(distances, bins=50, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Distance (km)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distance Distribution Histogram')
    ax1.axvline(np.mean(distances), color='red', linestyle='--', label=f'Mean: {np.mean(distances):.2f}')
    ax1.axvline(np.median(distances), color='green', linestyle='--', label=f'Median: {np.median(distances):.2f}')
    ax1.legend()
    
    # 累积分布函数
    sorted_distances = np.sort(distances)
    cumulative = np.arange(1, len(sorted_distances) + 1) / len(sorted_distances)
    ax2.plot(sorted_distances, cumulative)
    ax2.set_xlabel('Distance (km)')
    ax2.set_ylabel('Cumulative Probability')
    ax2.set_title('Distance Cumulative Distribution Function')
    ax2.grid(True, alpha=0.3)
    
    # 最近邻居距离对比
    k_values = list(nearest_stats.keys())
    means = [nearest_stats[k]['mean'] for k in k_values]
    medians = [nearest_stats[k]['median'] for k in k_values]
    
    ax3.plot(k_values, means, 'o-', label='Mean', linewidth=2, markersize=6)
    ax3.plot(k_values, medians, 's-', label='Median', linewidth=2, markersize=6)
    ax3.set_xlabel('k-th Nearest Neighbor')
    ax3.set_ylabel('Distance (km)')
    ax3.set_title('k-Nearest Neighbor Distance Analysis')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 连接密度随阈值变化（需要重新计算）
    # 这部分需要距离矩阵，暂时用示例数据
    ax4.text(0.5, 0.5, 'Connection Density Analysis\n(Requires Full Distance Matrix)', 
             ha='center', va='center', transform=ax4.transAxes, fontsize=12)
    ax4.set_title('Connection Density vs Distance Threshold')
    
    plt.tight_layout()
    plt.savefig('london_distance_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

# 使用示例
if __name__ == "__main__":
    # 分析距离矩阵
    results = analyze_london_distance_matrix('NewZealand/distance_matrix.csv')
    
    print(f"\n=== 最终建议参数 ===")
    params = results['suggested_params']
    for key, value in params.items():
        print(f"{key}: {value}")