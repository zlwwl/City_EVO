import argparse
import json
import os
from openai import OpenAI
from typing import List, Dict
import time

# 导入 city_dataloader.py 中我们需要的函数
from city_dataloader import get_poi_and_lanes_for_ids

# --- [最终解决方案：逐行构建法] ---
# 将Prompt的每一行都作为一个独立的字符串元素放入列表中，彻底消除多行字符串。

prompt_lines = [
    "# 角色与目标",
    "你是一位顶级的城市规划战略顾问与数据科学家，专长是“系统性诊断”。你不仅能看到表面的交通拥堵或商业衰退，更能洞察其背后由“城市肌理”（POI布局、道路网络）与“宏观趋势”（多年度流量、压力指标）相互作用而产生的复杂因果链。你的最终目标是为每个关键区域提供具有前瞻性、系统性的根本原因诊断和高层次的战略优化建议。",
    "",
    "__REFLECTION_PLACEHOLDER__",
    "# 数据指标深度解读",
    "- `potential_score` (潜力分): [0-1范围] 综合活力与健康的指标，越高越好。它是 “活力分” * “健康分” 的结果。",
    "- `traffic_pressure` (交通压力): [通常0-2范围] 即V/C比（`peak_hour_flow / capacity`），直接反映高峰时段的拥堵程度，越低越好。",
    "- `is_high_pressure` (高压状态): 当 `traffic_pressure > 0.8` 时为 `true`。",
    "- `service_level` (服务水平): [A-F等级] 基于日均流量、车道数等查表得出的道路服务水平，A最优，F最差。",
    "- **活力分**: 由“日均流量”和“POI总量”加权得出，代表区域的经济与社会吸引力。",
    "- **健康分**: 与`traffic_pressure`负相关，压力越大，健康分越低。",
    "",
    "# 核心分析框架 (Chain-of-Thought)",
    "对于输入数据中的**每一个关键区域ID**，你必须严格遵循以下四步思考链，并在最终输出的Markdown中完整体现：",
    "",
    "**第一步：宏观症状诊断 (Symptom Diagnosis)**",
    "-   首先，分析该区域`macro_trends`数据，判定其属于哪种核心问题类型：",
    "    -   **“拥堵恶化型”**: 特征是因**车流量过多**或基础设施不足，导致潜力分被拉低。数据上表现为`traffic_pressure`很高或持续上升；`service_level`差(D, E, F)；`potential_score`较低的根本原因是“健康分”过低。",
    "    -   **“活力不足型”**: 特征是因**车流量过少**、缺乏经济活动，导致潜力分低下。数据上表现为`traffic_pressure`非常低；`service_level`可能很好(A, B)；但`potential_score`依然很低的根本原因是“活力分”过低。",
    "-   问题的演变趋势是怎样的？是持续恶化、长期停滞还是近期突变？请明确指出关键的年份和指标变化。",
    "",
    "**第二步：微观结构探查 (Micro-Fabric Investigation)**",
    "-   接着，审视该区域及其邻居的`micro_fabric`数据。",
    "-   该区域自身的POI结构和道路承载力（车道数）是如何演变的？",
    "-   其邻近区域发生了哪些显著变化（例如，某个邻居的商业POI激增，或住宅区大规模扩张）？",
    "",
    "**第三步：因果关系推演 (Causal Hypothesis)**",
    "-   **这是最关键的一步。** 将前两步的观察联系起来，形成一个关于问题根源的**核心假说**。",
    "-   宏观的“症状”是否可以由微观的“结构变化”来解释？",
    "    -   例如：区域A的交通压力在2020年后激增（症状），是否因为其邻居B在2018-2020年间`Commercial_10km`（商业POI）翻倍，导致了大量的跨区通勤需求（病因）？",
    "    -   又例如：区域C的潜力分持续低迷（症状），是否因为它自身及周边的`Residential_10km`（住宅POI）远超其他POI，功能单一，缺乏经济活力（病因）？",
    "-   请重点分析**时序上的先后关系**和**空间上的溢出效应**。",
    "",
    "**第四步：战略方向建议 (Strategic Recommendation)**",
    "-   基于你推演出的根本原因，提出2-3个高层次、系统性的战略优化方向。",
    "-   **避免头痛医头、脚痛医脚。** 例如，如果问题根源是邻近区域的商业过度集中，那么单纯拓宽本区域的道路可能不是最佳解，更系统性的方案可能是在其他区域培育新的商业中心以分散压力。",
    "-   如果提供了“上一轮规划反思报告”，你的建议必须明确回应报告中的关切点，并体现出迭代和深化。",
    "",
    "---",
    "## **输入数据**",
    '这是一个JSON对象，其中每个键是一个区域ID，值包含了该区域的"宏观表现（症状）"和"微观肌理（病因）"。',
    "```json",
    "__JSON_DATA_PLACEHOLDER__",
    "```",
    "---",
    "## **输出格式要求**",
    '请**只**返回一个JSON对象，不要包含任何其他说明文字。该JSON的键必须与输入数据的区域ID完全对应，值为一个严格遵循上述四步分析框架的Markdown格式字符串。',
    "",
    "例如:",
    "```json",
    "__EXAMPLE_JSON_PLACEHOLDER__",
    "```"
]
# 在运行时，将列表中的所有单行字符串用换行符拼接起来，形成最终的模板
prompt_template = "\n".join(prompt_lines)


def build_llm_client():
    """
    Construct an OpenAI-compatible client without hardcoding credentials.
    Priority: DASHSCOPE_API_KEY -> OPENAI_API_KEY.
    """
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Please set DASHSCOPE_API_KEY or OPENAI_API_KEY in your environment."
        )
    return OpenAI(
        base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        api_key=api_key
    )

# --- [逐行构建法结束] ---


def prepare_analysis_data(
    historical_years: List[int],
    neighborhoods_data: Dict,
    node_feature_file: str,
    output_file: str
) -> Dict:
    """
    步骤A: 根据邻接关系，提取所有相关区域在指定历史年份的特征，并保存为JSON文件。
    """
    print("--- [工作流 1/2] 开始准备分析所需的数据 ---")
    key_area_ids = list(neighborhoods_data.keys())
    all_relevant_ids = set(key_area_ids)
    for area_id, neighbors in neighborhoods_data.items():
        all_relevant_ids.update(neighbors)
    
    all_relevant_ids_list = sorted(list(all_relevant_ids))
    print(f"  [i] 共需提取 {len(all_relevant_ids_list)} 个相关区域的历史特征。")

    historical_features = {}
    for year in historical_years:
        print(f"  [->] 正在提取 {year} 年的特征...")
        features_for_year = get_poi_and_lanes_for_ids(
            region_ids=all_relevant_ids_list,
            year=year,
            node_feature_file=node_feature_file
        )
        if features_for_year:
            historical_features[str(year)] = features_for_year

    if not historical_features:
        print("[✗] 错误: 未能提取到任何历史年份的特征数据。")
        return None

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(historical_features, f, indent=2, ensure_ascii=False)
        print(f"  [✓] 所有相关区域的历史特征已整合并保存至: {output_file}")
    except Exception as e:
        print(f"[✗] 错误: 保存历史特征文件时出错: {e}")
        return None
    
    return historical_features


def run_llm_analysis(
    city_name: str,
    metrics_data: Dict,
    neighborhoods_data: Dict,
    historical_features: Dict,
    output_file: str,
    reflection_file: str = None,
    batch_size: int = 5
):
    """
    步骤B: (已重构) 调用大模型对所有关键区域进行分批次处理。
    """
    print("\n--- [工作流 2/2] 开始调用大模型进行根本原因批处理分析 ---")
    
    key_area_ids = list(neighborhoods_data.keys())
    
    reflection_text_section = ""
    if reflection_file and os.path.exists(reflection_file):
        try:
            with open(reflection_file, 'r', encoding='utf-8') as f:
                reflection_text = f.read()
            reflection_text_section = f"""
# 重要上下文：上一轮规划反思与迭代建议
在开始分析前，请务必仔细阅读并理解以下上一轮规划的评估与反思报告。你的新一轮分析和建议必须充分吸取这些经验教训，避免重复犯错，并朝着报告建议的方向进行深化。
---
{reflection_text}
---
"""
            print(f"  [i] 已成功加载反思报告: {reflection_file}")
        except Exception as e:
            print(f"[!] 警告: 加载反思报告失败: {e}，将忽略此文件。")

    all_analysis_results_json = {}
    total_regions = len(key_area_ids)
    total_batches = (total_regions + batch_size - 1) // batch_size

    example_analysis_parts = [
        "## 区域 区域ID_1 深度分析",
        "**1. 宏观症状诊断**\n该区域的核心问题是典型的“拥堵恶化型”。从`macro_trends`数据可见，其`traffic_pressure`自2020年起从0.8攀升至1.2，`service_level`已降至F级...",
        "**2. 微观结构探查**\n`micro_fabric`数据显示，该区域自身车道数在过去五年没有变化，但其北部邻居`区域ID_N1`的`Logistics_10km`（物流POI）数量增加了300%...",
        "**3. 因果关系推演**\n核心假说是：本区域的交通系统崩溃，其根本原因并非自身需求增长，而是邻近区域`区域ID_N1`物流中心的快速扩张带来的大量货运车流溢出效应...",
        "**4. 战略方向建议**\n- **方向一：疏导货运交通。** 建议规划一条新的货运专用通道，绕行本区域，直达高速公路网。\n- **方向二：优化邻区功能。** 与邻区协同，评估其物流中心容量是否超出区域承载力..."
    ]
    example_analysis_str = "\n\n".join(example_analysis_parts)
    example_json_obj = { "区域ID_1": example_analysis_str }
    example_json_str = json.dumps(example_json_obj, indent=2, ensure_ascii=False)

    try:
        client = build_llm_client()
    except ValueError as err:
        print(f"[✗] 无法初始化大模型客户端: {err}")
        return

    for i in range(total_batches):
        start_index = i * batch_size
        end_index = start_index + batch_size
        current_batch_ids = key_area_ids[start_index:end_index]

        print(f"\n--- 正在处理第 {i+1}/{total_batches} 批 (区域 {start_index+1}-{min(end_index, total_regions)}) ---")

        batch_analysis_input = {}
        for key_area_id in current_batch_ids:
            macro_trends = metrics_data.get(key_area_id, {})
            neighbor_ids = neighborhoods_data.get(key_area_id, [])
            micro_context_ids = [key_area_id] + neighbor_ids
            micro_fabric = {}
            for year, year_data in historical_features.items():
                micro_fabric[year] = {area_id: year_data.get(area_id) for area_id in micro_context_ids if area_id in year_data}
            
            batch_analysis_input[key_area_id] = {
                "macro_trends": macro_trends,
                "micro_fabric": micro_fabric
            }

        json_data_string = json.dumps(batch_analysis_input, indent=2, ensure_ascii=False)
        
        prompt = prompt_template.replace("__REFLECTION_PLACEHOLDER__", reflection_text_section)
        prompt = prompt.replace("__JSON_DATA_PLACEHOLDER__", json_data_string)
        prompt = prompt.replace("__EXAMPLE_JSON_PLACEHOLDER__", example_json_str)
        
        try:
            print(f"  [->] 正在将 {len(current_batch_ids)} 个区域的分析任务发送给大模型...")
            response = client.chat.completions.create(
                model='qwen3-coder-480b-a35b-instruct',
                messages=[
                    {'role': 'system', 'content': 'You are a Principal Urban Planner and Diagnostician. Your task is to conduct a deep-dive, root-cause analysis for multiple city regions in a single batch.'},
                    {'role': 'user', 'content': prompt}
                ],
                temperature=0.1, top_p=0.8, max_tokens=65536,
                response_format={"type": "json_object"}
            )
            
            llm_output = response.choices[0].message.content
            batch_results_json = json.loads(llm_output)
            
            all_analysis_results_json.update(batch_results_json)
            print(f"  [✓] 第 {i+1}/{total_batches} 批处理成功。")

        except Exception as e:
            print(f"  [✗] 第 {i+1}/{total_batches} 批处理失败: {e}")
            print(f"  [!] 跳过区域: {', '.join(current_batch_ids)}")

        if i < total_batches - 1:
            time.sleep(2)

    print("\n[i] 所有批次处理完毕，正在生成最终报告...")
    all_analysis_results = []
    for key_area_id in key_area_ids:
        if key_area_id in all_analysis_results_json:
            all_analysis_results.append(all_analysis_results_json[key_area_id])
        else:
            all_analysis_results.append(f"## 区域 {key_area_id} 深度分析\n\n**分析失败**: 该区域所在的批次处理失败或返回结果中缺少该区域。")

    final_report_text = "\n\n---\n\n".join(all_analysis_results)
    final_report_with_header = f"#{city_name} 关键区域根本原因分析报告\n\n" + final_report_text
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_report_with_header)
    
    print(f"\n[✓] 完整的深度分析报告已成功保存到: {output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="执行根本原因分析工作流：准备数据 -> 调用LLM进行深度分析。")
    
    parser.add_argument("--city-name", type=str, default="London")
    parser.add_argument("--historical-years", type=str, default="2017,2020,2023", help="用于分析的历史年份列表，逗号分隔")
    
    parser.add_argument("--metrics-file", type=str, required=True)
    parser.add_argument("--neighborhoods-file", type=str, required=True)
    parser.add_argument("--node-feature-file", type=str, required=True)
    
    parser.add_argument("--reflection-file", type=str, default=None, help="(可选) 上一轮的反思报告路径，用于迭代分析")

    parser.add_argument("--features-output-file", type=str, required=True, help="[输出1] 提取出的历史特征文件名")
    parser.add_argument("--report-output-file", type=str, required=True, help="[输出2] 最终的分析报告文件名")
    
    # --- [核心修改] 新增 batch-size 参数 ---
    parser.add_argument("--batch-size", type=int, default=5, help="在调用大模型分析时，每批处理的区域数量")
    
    args = parser.parse_args()
    
    try:
        years_list = [int(y.strip()) for y in args.historical_years.split(',')]
    except (ValueError, AttributeError):
        print("错误: --historical-years 参数格式不正确或未提供。请使用逗号分隔的年份，例如 '2017,2020,2023'")
        exit(1)
        
    try:
        with open(args.metrics_file, 'r', encoding='utf-8') as f:
            metrics_data = json.load(f)
        with open(args.neighborhoods_file, 'r', encoding='utf-8') as f:
            neighborhoods_data = json.load(f)
    except FileNotFoundError as e:
        print(f"错误: 找不到输入文件 {e}。请先运行识别阶段的脚本。")
        exit(1)

    historical_features = prepare_analysis_data(
        historical_years=years_list,
        neighborhoods_data=neighborhoods_data,
        node_feature_file=args.node_feature_file,
        output_file=args.features_output_file
    )
    
    if historical_features:
        run_llm_analysis(
            city_name=args.city_name,
            metrics_data=metrics_data,
            neighborhoods_data=neighborhoods_data,
            historical_features=historical_features,
            output_file=args.report_output_file,
            reflection_file=args.reflection_file,
            batch_size=args.batch_size
        )
        print("\n--- [✓] 整体工作流执行完毕！ ---")
