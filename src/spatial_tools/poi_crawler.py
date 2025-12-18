import os
import osmnx as ox
import pandas as pd
import time
import numpy as np
from datetime import datetime

# 定义要查询的标签集合名称
tags_names = [
    'Commercial',     # 商业
    'Logistics',      # 物流
    'Tourism',        # 旅游
    'Transport',      # 交通
    'Transit_Hub',    # 交通枢纽
    'Residential'     # 居住地
]

# 定义要查询的标签集合（修正后的对应关系）
tags_collections = [
    # Commercial - 商业
    {
        'amenity': ['bar', 'biergarten', 'cafe', 'fast_food', 'food_court', 
                   'ice_cream', 'pub', 'restaurant', 'cinema', 'theatre']
    },
    # Logistics - 物流
    {
        'amenity': ['post_office', 'post_depot'],
        'building': ['warehouse', 'industrial'],
        'industrial': True,
        'landuse': ['industrial', 'port'],
        'man_made': ['crane', 'storage_tank'],
        'office': ['logistics', 'freight']
    },
    # Tourism - 旅游  
    {
        'tourism': ['alpine_hut', 'apartment', 'aquarium', 'artwork', 'attraction', 
                   'hotel', 'museum', 'zoo', 'viewpoint', 'theme_park']
    },
    # Transport - 交通
    {
        'amenity': ['bus_station', 'car_rental', 'car_sharing', 'car_wash', 
                   'parking', 'parking_entrance', 'parking_space', 'taxi', 'weighbridge']
    },
    # Transit_Hub - 交通枢纽
    {
        'public_transport': ['stop_position', 'platform', 'station', 'stop_area'],
        'aeroway': ['aerodrome']
    },
    # Residential - 住宅
    {
        'place': ['city', 'borough', 'suburb', 'quarter', 'neighbourhood', 
                  'city_block', 'plot', 'town', 'village', 'hamlet', 
                  'isolated_dwelling', 'farm', 'allotments']
    }
]

# 定义获取 POI 数据的函数
def get_poi_data(center_point, dist, tags, year, retries=3):
    """获取POI数据，根据年份动态设置查询时间"""
    
    # 🔥 关键修复：禁用缓存
    ox.settings.use_cache = False
    
    # 根据年份设置查询时间点
    query_date = f"{int(year)}-01-01T00:00:00Z"
    ox.settings.overpass_settings = f'[out:json][timeout:90][date:"{query_date}"]'
    
    for attempt in range(retries):
        try:
            print(f"正在查询中心点 {center_point}，距离 {dist} 米，年份 {year} (尝试 {attempt + 1}/{retries})")
            gdf = ox.features.features_from_point(center_point=center_point, dist=dist, tags=tags)
            poi_count = gdf.shape[0] 
            print(f"✅ 查询成功！找到 {poi_count} 条 POI 数据")
            return poi_count  # 成功查询，返回实际数量（可能为0）
        except Exception as e:
            error_msg = str(e)
            if "No matching features" in error_msg:
                print(f"✅ 查询成功但没有匹配的POI，返回 0")
                return 0  # 查询成功但没有找到匹配的特征，返回0
            else:
                print(f"❌ 网络/服务器错误，正在重试 {attempt + 1}/{retries}...")
                print(f"错误信息: {e}")
                if attempt < retries - 1:
                    wait_time = (attempt + 1) * 3  # 递增等待: 3s, 6s, 9s
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
    
    print("❌ 所有重试都失败，无法确定是否有POI，设置为空值")
    return np.nan  # 网络/服务器问题导致的失败，返回NaN

def process_poi_data():
    """主处理函数"""
    
    # 🔥 在函数开始就禁用缓存
    print("🚀 禁用OSMnx缓存以确保重新查询")
    ox.settings.use_cache = False
    
    # 读取输入数据
    input_filename = "London_poi.csv"  # 根据您的文件名调整
    output_filename = 'London_poi_re.csv'  # 使用新的输出文件名
    dist = 10000  # 10公里
    
    print(f"开始处理文件: {input_filename}")
    df = pd.read_csv(input_filename)
    total_rows = len(df)
    print(f"总共 {total_rows} 行数据")
    
    # 如果输出文件已存在，读取已有进度
    if os.path.exists(output_filename):
        print(f"发现已存在的输出文件: {output_filename}")
        df = pd.read_csv(output_filename)
    
    # 按POI类别循环处理（核心改进）
    for i, tag_collection in enumerate(tags_collections):
        name = tags_names[i]
        feature_name = f'{name}_10km'  # 匹配您CSV中的列名格式
        
        print(f"\n📍 开始处理POI类别: {name} ({i+1}/{len(tags_collections)})")
        print("="*50)
        
        # 找出该列为空的所有行（智能跳过机制）
        if feature_name in df.columns:
            empty_mask = df[feature_name].isna() | (df[feature_name] == '') | (df[feature_name] == ' ')
            rows_to_process = df[empty_mask].index.tolist()
        else:
            # 如果列不存在，创建新列并处理所有行
            df[feature_name] = np.nan
            rows_to_process = df.index.tolist()
        
        if not rows_to_process:
            print(f"✅ POI类别 {name} 已全部处理完成，跳过")
            continue
            
        print(f"📊 需要处理 {len(rows_to_process)} 行数据")
        
        # 处理该类别中为空的行
        processed_count = 0
        success_count = 0
        
        for idx, row_index in enumerate(rows_to_process):
            row = df.iloc[row_index]
            center_point = (row['GPS_Latitude'], row['GPS_Longitude'])
            year = row['Year']
            
            print(f"\n处理进度: {idx+1}/{len(rows_to_process)} - 行 {row_index+1}, 年份 {year}")
            print(f"坐标: {center_point}")
            
            # 获取POI数据
            poi_count = get_poi_data(center_point, dist, tag_collection, year)
            
            if pd.isna(poi_count):
                # 网络/服务器错误，无法确定结果
                print(f"❌ 爬取失败，保持为NaN（无法确定是否有POI）")
            else:
                # 查询成功，更新数据（可能为0）
                df.at[row_index, feature_name] = poi_count
                success_count += 1
                if poi_count == 0:
                    print(f"✅ 查询成功，该位置没有此类POI（设为0）")
                else:
                    print(f"✅ 查询成功，找到 {poi_count} 个POI")
            
            processed_count += 1
            
            # 添加请求间隔，避免API限制
            time.sleep(2)  # 增加到2秒间隔
            
            # 每5行显示一次进度
            if (idx + 1) % 5 == 0:
                success_rate = (success_count / processed_count) * 100
                print(f"📈 已处理 {idx+1}/{len(rows_to_process)} 行，成功率: {success_rate:.1f}%")
        
        # 处理完该POI类别后保存一次（批量保存优化）
        df.to_csv(output_filename, index=False)
        success_rate = (success_count / processed_count) * 100 if processed_count > 0 else 0
        print(f"✅ POI类别 {name} 处理完成:")
        print(f"   - 处理: {processed_count} 行")
        print(f"   - 成功: {success_count} 行")
        print(f"   - 成功率: {success_rate:.1f}%")
        print(f"   - 已保存到: {output_filename}")
        print(f"完成进度: {i+1}/{len(tags_collections)} 个POI类别")
    
    print(f"\n🎉 全部数据处理完成！")
    print(f"输出文件: {output_filename}")
    print(f"总共处理了 {len(tags_collections)} 个POI类别")

def check_progress():
    """检查处理进度的辅助函数"""
    output_filename = 'London_poi_re.csv'
    
    if not os.path.exists(output_filename):
        print("输出文件不存在，尚未开始处理")
        return
    
    df = pd.read_csv(output_filename)
    
    print("当前处理进度:")
    print("-" * 40)
    
    for name in tags_names:
        feature_name = f'{name}_10km'
        if feature_name in df.columns:
            total = len(df)
            completed = df[feature_name].notna().sum()
            percentage = (completed / total) * 100
            print(f"{name:12}: {completed:4}/{total} ({percentage:5.1f}%)")
        else:
            print(f"{name:12}: 未开始")

if __name__ == "__main__":
    print("POI数据爬取程序 - 无缓存修复版")
    print("🔥 此版本禁用缓存，确保重新查询所有数据")
    print("=" * 60)
    
    # 检查当前进度
    check_progress()
    
    # 询问是否继续处理
    user_input = input("\n是否开始/继续处理？(y/n): ")
    if user_input.lower() == 'y':
        start_time = time.time()
        process_poi_data()
        end_time = time.time()
        
        print(f"\n⏱️ 总耗时: {(end_time - start_time)/60:.1f} 分钟")
    else:
        print("程序退出")