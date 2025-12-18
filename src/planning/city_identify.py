import argparse
import json
from openai import OpenAI
import os

# 导入 city_dataloader.py 中我们需要的所有函数
from city_dataloader import calculate_region_metrics, get_neighborhood_by_ids


def build_llm_client():
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Please set DASHSCOPE_API_KEY or OPENAI_API_KEY before running."
        )
    return OpenAI(
        base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        api_key=api_key
    )

def ask_llm_for_key_areas(city_name: str, metrics_data: dict, num_areas: int = None) -> dict:
    """
    (V2.2) 调用大语言模型，根据多年度指标数据分析并识别关键区域。
    """
    # ... 此函数内部逻辑保持不变，为完整性保留 ...
    print("\n--- [工作流 2/2] 开始调用大模型识别关键区域并提取邻接关系 ---")
    
    metrics_json_string = json.dumps(metrics_data, separators=(',', ':'))

    sorting_instruction = ""
    if num_areas is not None and num_areas > 0:
        print(f"  [i] 已设置额外指令：要求大模型返回最重要的 {num_areas} 个区域。")
        sorting_instruction = f"""
# 重要排序指令
在完成筛选后，请对所有找到的关键区域按照其问题的“严重性”或“紧迫性”进行内部排序。你的分析需要体现出对“最关键”问题的判断力。最终，请**只返回排序最靠前的 {num_areas} 个区域**。
"""

    prompt = f"""
# 角色：世界顶级的城市规划诊断专家与时空数据科学家
你的专长在于洞察城市系统中的多年期微妙趋势，以便在问题变得严重之前，精准定位需要进行战略干预的区域。

# 任务
分析以下 {city_name} 的多年度区域健康指标，识别出所有**值得进行规划优化的关键区域**。

# 数据指标说明
- `potential_score` (潜力分): [0-1范围] 综合活力与健康的指标，越高越好。
- `traffic_pressure` (交通压力): [通常0-2范围] 即V/C比，越低越好。
- `is_high_pressure` (高压状态): `traffic_pressure > 0.8` 时为 `true`。
- `service_level` (服务水平): [A-F等级] 道路服务水平，A最优，F最差。

# 指标计算方法 (为你提供深度上下文)
- **`traffic_pressure`** = `peak_hour_flow / capacity`。它直接反映了高峰时段的拥堵程度。
- **`potential_score`** = `活力分 * 健康分`。这是一个复合指标：
    - **`活力分`** 由“标准化的日均流量”和“标准化的POI总量”加权得出。它代表区域的经济与社会吸引力。
    - **`健康分`** 是一个与`traffic_pressure`负相关的函数 (`1 - Sigmoid(traffic_pressure)`)。交通压力越大，健康分越低。
- **`service_level`** 是根据**双向日均流量**、**车道数**和**卡车比例**，在标准的“服务水平流量表”中查表确定的。

# 数据详情
{metrics_json_string}

# 核心分析指令 (已重写)
你的目标是识别出所有等待优化的关键区域。{sorting_instruction}这些区域主要分为两大类，请找出符合任一特征的区域：

1.  **“拥堵恶化型”关键区域**:
    - **特征**: 这些区域因**车流量过多**或基础设施不足，导致潜力分被拉低。
    - **数据表现**: `traffic_pressure` 很高或持续上升；`service_level` 差 (D, E, F)；`potential_score` 较低，且其根本原因是指标中的“健康分”过低。

2.  **“活力不足型”关键区域**:
    - **特征**: 这些区域因**车流量过少**、缺乏经济活动或吸引力，导致潜力分低下。
    - **数据表现**: `traffic_pressure` 非常低；`service_level` 可能很好 (A, B)；但 `potential_score` 依然很低，其根本原因是指标中的“活力分”过低。这些区域是待激活的价值洼地。

请全面审视数据，将符合上述任一特征（或两者兼有）的区域ID筛选出来。尤其关注那些**趋势持续恶化**或**长期停滞不前**的区域。

# 输出要求
请**只**返回一个JSON对象，其中包含一个名为 `key_areas` 的键，其值为一个包含所有你识别出的关键区域ID的列表。
"""
    try:
        client = build_llm_client()
        
        print("  [->] 正在向大模型发送请求 (使用V2.2版Prompt)...")
        response = client.chat.completions.create(
            model='qwen3-coder-480b-a35b-instruct',
            messages=[
                {'role': 'system', 'content': 'You are a world-class urban planning diagnostician and a senior data scientist specializing in spatiotemporal analysis.'},
                {'role': 'user', 'content': prompt}
            ],
            temperature=0.1,
            top_p=0.8,
            max_tokens=65536,
            response_format={"type": "json_object"}
        )
        
        llm_output = response.choices[0].message.content
        key_areas_result = json.loads(llm_output)
        
        if "key_areas" in key_areas_result and isinstance(key_areas_result["key_areas"], list):
            print(f"  [✓] 识别成功！大模型共筛选出 {len(key_areas_result['key_areas'])} 个关键区域。")
            return key_areas_result
        else:
            print("[✗] 错误: 大模型返回的JSON格式不正确。")
            return {}
    except ValueError as err:
        print(f"[✗] 错误: {err}")
        return {}
    except Exception as e:
        print(f"[✗] 错误: 调用或解析大模型时出错: {e}")
        return {}

def main(args):
    """
    主执行函数，负责整个识别工作流。
    """
    # --- [核心修改] ---
    # 1. 直接将传入的参数作为最终的完整文件路径
    metrics_output_path = args.metrics_output_file
    neighborhood_output_path = args.neighborhood_output_file

    # 2. 从完整的文件路径中提取目录部分，并确保该目录存在
    #    这样无论总控脚本指定多深的目录，都能被正确创建
    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(neighborhood_output_path), exist_ok=True)
    
    print(f"--- [INFO] 输出文件将被直接生成至指定路径 ---")

    # --- 步骤 1: 计算并保存多年度指标 ---
    print("--- [工作流 1/2] 开始计算多年度指标 ---")
    all_years_metrics = {}
    years_list = [int(y.strip()) for y in args.years.split(',')]

    for year in sorted(years_list):
        yearly_metrics = calculate_region_metrics(
            city_name=args.city_name,
            node_feature_file=args.node_feature_file,
            historical_flow_file=args.historical_flow_file,
            future_flow_file=args.future_flow_file,
            year=year
        )
        for region_id, metrics in yearly_metrics.items():
            all_years_metrics.setdefault(region_id, {})[str(year)] = metrics
    
    if not all_years_metrics:
        print("\n[✗] 未能生成任何指标数据，脚本终止。")
        return

    # 直接写入到已确定的完整路径
    with open(metrics_output_path, 'w', encoding='utf-8') as f:
        json.dump(all_years_metrics, f, indent=2, ensure_ascii=False)
    print(f"--- [✓] 指标计算完成，结果已保存至: {metrics_output_path} ---")

    # --- 步骤 2: 调用LLM识别关键区域，并直接提取邻接关系 ---
    key_areas_data = ask_llm_for_key_areas(args.city_name, all_years_metrics, args.num_areas)

    if not key_areas_data or not key_areas_data.get("key_areas"):
        print("\n[✗] 未能从大模型获取有效的关键区域，后续步骤已跳过。")
        return
        
    print(f"--- [✓] 关键区域识别完成，结果已在内存中准备就绪。---")

    key_area_ids_to_query = key_areas_data.get("key_areas", [])
    
    # 直接使用已确定的完整路径调用函数
    get_neighborhood_by_ids(
        city_name=args.city_name,
        region_ids=key_area_ids_to_query,
        data_dir=args.data_dir,
        output_file=neighborhood_output_path
    )
    
    print(f"\n--- [✓] 整体工作流执行完毕！ ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="执行识别工作流：计算指标 -> LLM识别关键区域 -> 提取邻接关系。")
    
    parser.add_argument("--city-name", type=str, default="London")
    parser.add_argument("--years", type=str, default="2015,2020,2025,2030,2035")
    parser.add_argument("--data-dir", type=str, default="./data", help="包含所有城市数据文件夹的根目录")
    
    # --- [核心修改] 移除了 --output-dir 参数 ---

    parser.add_argument("--num-areas", type=int, default=None, help="指定大模型返回最关键的区域数量，如果未提供则返回所有识别出的区域")

    # 输入文件路径
    parser.add_argument("--node-feature-file", type=str, required=True, help="节点特征文件的完整路径")
    parser.add_argument("--historical-flow-file", type=str, required=True, help="历史流量文件的完整路径")
    parser.add_argument("--future-flow-file", type=str, required=True, help="未来流量文件的完整路径")
    
    # 输出文件名 (现在应传入完整路径)
    parser.add_argument("--metrics-output-file", type=str, required=True, help="[输出1] 多年度指标文件的完整路径")
    parser.add_argument("--neighborhood-output-file", type=str, required=True, help="[输出2] 邻接关系文件的完整路径")
    
    args = parser.parse_args()
    main(args)
