import argparse
import os
import json
from typing import List, Dict
import numpy as np
from collections import Counter
import pandas as pd
import sys

# 确保您的环境中可以导入这些自定义模块
from city_dataloader import apply_multi_year_adjustments, calculate_region_metrics
from predict import TrafficPredictor, get_city_specific_config
from openai import OpenAI

# --- [V2.1: Prompt积木] ---
# 新增的、结构更清晰的Prompt“积木”

PROMPT_EVALUATION_TASK = '\n'.join([
    '# 核心评估与迭代任务',
    '基于以上量化的“规划效益总结报告”，请严格按照以下两个独立步骤完成任务：',
    '',
    '## 步骤1：生成给“分析师”的反思报告 (`analysis_reflection`)',
    '这份报告的读者是**数据分析师**，目的是优化下一次的**预测和诊断模型**。',
    '1.  **识别成败区域**：首先，请明确列出本次规划中的“成功区域”（指标显著改善）和“失败/恶化区域”（指标改善不佳或恶化）。',
    '2.  **反思诊断逻辑**：然后，聚焦于那些“失败/恶化区域”，回答核心问题：**“我们最初的分析诊断环节，究竟哪里出错了，才导致我们没能预见到这些区域的问题？”**',
    '    -   我们的模型是否误判了这些区域的问题类型（例如，把“活力不足”当成了“拥堵”问题）？',
    '    -   我们的分析是否忽略了某些关键的POI类型或空间联动效应？',
    '    -   请提出至少一条具体的、可操作的建议，用于改进下一轮的分析模型。',
    '',
    '## 步骤2：生成给“规划师”的反思报告 (`planning_reflection`)',
    '这份报告的读者是**城市规划师**，目的是优化下一次的**规划方案和策略**。',
    '1.  **评估规则遵守情况**：首先，请回顾报告中的`yearly_plan_cost`，评估规划方案是否严格遵守了核心规则？（例如：每一年POI调整总量是否太少了？太少的POI调整量绝对没有效果）',
    '2.  **反思规划策略**：我们的规划策略是否有效？是否存在“低投入、低产出”的无效调整？即调整的POI量是否太低了',
    '3.  **提出未来方向**：明确指出**下一轮规划应该重点加强对哪些“失败/恶化区域”的调整，如何加大POI的调整量**，并简要说明为什么这些区域的优先级更高以及如何分配更多的POI调整量。'
])

PROMPT_OUTPUT_FORMAT = '\n'.join([
    '# 输出格式要求',
    '请**只**返回一个JSON对象，包含`analysis_reflection`和`planning_reflection`两个键。',
    '**请严格分离这两份报告的内容**：',
    '- `analysis_reflection`：只讨论关于**分析模型和诊断逻辑**的问题。',
    '- `planning_reflection`：只讨论关于**规划规则、策略和未来方向**的问题。',
    '**不要将两者的内容混合。**',
    '```json',
    '{',
    '  "analysis_reflection": "写给分析师的完整反思报告...",',
    '  "planning_reflection": "写给规划师的完整反思报告..."',
    '}',
    '```'
])


def calculate_yearly_plan_cost(plan_data: Dict, historical_features: Dict) -> Dict:
    """
    新版成本计算函数：
    通过对比规划方案和历史基线数据，准确计算每年的增量成本。
    """
    yearly_costs = {}
    multi_year_plan = plan_data.get('multi_year_plan', {})

    if not historical_features:
        # 如果没有历史数据，无法计算，返回0
        for year_str in multi_year_plan:
            yearly_costs[year_str] = {'lanes_added': 0, 'poi_changes': 0}
        return yearly_costs

    # 1. 找到最新的历史年份作为我们的“基线”
    latest_history_year = max(historical_features.keys())
    # 创建一个可演变的字典，用于追踪每年的变化 (使用深拷贝以避免修改原始数据)
    evolving_features = {
        area_id: features.copy() 
        for area_id, features in historical_features[latest_history_year].items()
    }

    # 2. 按规划年份顺序进行计算
    for year_str, year_plan in sorted(multi_year_plan.items()):
        lanes_added_this_year = 0
        poi_changes_this_year = 0
        
        for area_id, area_plan in year_plan.items():
            adjustments = area_plan.get('adjustments', {})
            for param, values in adjustments.items():
                new_val = values.get('new_value')
                
                if new_val is None:
                    continue

                # 3. 从演变中的特征数据里查找“旧值”
                # 如果区域或参数是新增的，则旧值默认为0
                old_val = evolving_features.get(str(area_id), {}).get(param, 0)
                
                # 4. 计算成本
                if param == 'NumberOfLanes' and new_val > old_val:
                    lanes_added_this_year += (new_val - old_val)
                elif 'km' in param:
                    poi_changes_this_year += abs(new_val - old_val)

                # 5. [关键] 更新演变字典，以便下一年的规划在此基础上计算
                if str(area_id) not in evolving_features:
                    evolving_features[str(area_id)] = {}
                evolving_features[str(area_id)][param] = new_val

        yearly_costs[year_str] = {
            'lanes_added': int(lanes_added_this_year),
            'poi_changes': int(poi_changes_this_year)
        }
        
    return yearly_costs

def generate_summary_report(
    before_metrics: Dict, 
    after_metrics: Dict, 
    evaluation_years: List[int], 
    plan_data: Dict,
    historical_features: Dict
) -> Dict:
    # 生成一个结构化的总结报告字典
    report = {}
    report['yearly_plan_cost'] = calculate_yearly_plan_cost(plan_data, historical_features)
    
    yearly_metrics_comparison = {}
    
    # 获取一个完整的区域ID列表用于计算总数
    all_region_ids = before_metrics.keys()
    total_regions = len(all_region_ids)

    for year in sorted(evaluation_years):
        year_str = str(year)
        
        before_year_data = {rid: data.get(year_str) for rid, data in before_metrics.items()}
        after_year_data = {rid: data.get(year_str) for rid, data in after_metrics.items()}

        # 过滤掉当年没有数据的区域
        before_year_data_valid = {k: v for k, v in before_year_data.items() if v is not None}
        after_year_data_valid = {k: v for k, v in after_year_data.items() if v is not None}

        if not before_year_data_valid or not after_year_data_valid:
            continue

        # 计算各项指标
        total_potential_before = np.sum([v['potential_score'] for v in before_year_data_valid.values()])
        total_potential_after = np.sum([v['potential_score'] for v in after_year_data_valid.values()])
        
        high_pressure_before = sum(1 for v in before_year_data_valid.values() if v['is_high_pressure'])
        high_pressure_after = sum(1 for v in after_year_data_valid.values() if v['is_high_pressure'])
        
        levels = ['A', 'B', 'C', 'D', 'E', 'F']
        los_before = Counter([v['service_level'][0] for v in before_year_data_valid.values() if v.get('service_level') and v['service_level'][0] in levels])
        los_after = Counter([v['service_level'][0] for v in after_year_data_valid.values() if v.get('service_level') and v['service_level'][0] in levels])
        
        yearly_metrics_comparison[year_str] = {
            'total_potential_score': {
                'before': round(total_potential_before, 2),
                'after': round(total_potential_after, 2)
            },
            'high_pressure_area_percentage': {
                'before': round(high_pressure_before / total_regions * 100, 1) if total_regions > 0 else 0,
                'after': round(high_pressure_after / total_regions * 100, 1) if total_regions > 0 else 0
            },
            'service_level_counts': {
                'before': {level: los_before.get(level, 0) for level in levels},
                'after': {level: los_after.get(level, 0) for level in levels}
            }
        }
    report['yearly_metrics_comparison'] = yearly_metrics_comparison
    return report

def print_summary_from_report(report: Dict):
    # 基于新的报告字典来打印
    print("\n" + "="*80)
    print(" " * 25 + "规划前后核心指标对比总结")
    print("="*80)

    if 'yearly_plan_cost' in report:
        print("\n--- 规划总成本 ---")
        for year, cost in report['yearly_plan_cost'].items():
            print(f"  - 年份 {year}: 新增车道 {cost['lanes_added']}, POI调整总量 {cost['poi_changes']}")

    if 'yearly_metrics_comparison' in report:
        for year, comp in sorted(report['yearly_metrics_comparison'].items()):
            print(f"\n--- 年份: {year} ---")
            pot = comp['total_potential_score']
            print(f"  - 总潜力分: {pot['before']:.2f} -> {pot['after']:.2f} (变化: {pot['after'] - pot['before']:+.2f})")
            
            hp = comp['high_pressure_area_percentage']
            print(f"  - 高压力区域占比: {hp['before']:.1f}% -> {hp['after']:.1f}%")
            
            los_b = comp['service_level_counts']['before']
            los_a = comp['service_level_counts']['after']
            los_changes = [f"{L}: {los_b[L]}->{los_a[L]}" for L in ['A', 'B', 'C', 'D', 'E', 'F']]
            print(f"  - 服务水平(A-F)数量变化: {' | '.join(los_changes)}")
    
    print("="*80)


def build_llm_client():
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Set DASHSCOPE_API_KEY or OPENAI_API_KEY in your environment."
        )
    return OpenAI(
        base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        api_key=api_key
    )


def run_llm_evaluation(
    city_name: str,
    summary_report: Dict, 
    analysis_reflection_output_file: str,
    planning_reflection_output_file: str
):
    print("\n--- [工作流 4/4] 开始调用大模型进行规划效益评估与迭代建议 ---")
    
    summary_report_str = json.dumps(summary_report, indent=2, ensure_ascii=False)

    # 构建Prompt
    prompt_lines = [
        '# 角色: 首席城市规划评估官与迭代策略师',
        '你的任务是基于一份量化的“规划效益总结报告”，客观、深入地评估一项城市规划方案的成效，并为下一轮的**分析阶段**和**规划阶段**分别提出高质量的战略方向建议。',
        '',
        '# 输入上下文: 规划效益总结报告',
        '这份报告对比了规划实施前后的各项核心指标变化，并包含了每年的规划成本。',
        '```json',
        summary_report_str,
        '```',
        '',
        PROMPT_EVALUATION_TASK,
        '',
        PROMPT_OUTPUT_FORMAT
    ]
    prompt = "\n".join(prompt_lines)

    try:
        client = build_llm_client()
        print("  [->] 正在向大模型发送请求，进行最终评估与建议...")
        response = client.chat.completions.create(
            model='qwen3-coder-480b-a35b-instruct',
            messages=[
                {'role': 'system', 'content': 'You are a Chief Urban Planning Auditor and Iteration Strategist.'},
                {'role': 'user', 'content': prompt}
            ],
            temperature=0.1,
            top_p=0.8,
            max_tokens=65536,
            response_format={"type": "json_object"}
        )
        
        llm_output = response.choices[0].message.content
        reflection_data = json.loads(llm_output)

        analysis_reflection = reflection_data.get("analysis_reflection", "分析阶段的反思报告生成失败。")
        planning_reflection = reflection_data.get("planning_reflection", "规划阶段的反思报告生成失败。")

        with open(analysis_reflection_output_file, 'w', encoding='utf-8') as f:
            f.write(f"# {city_name} 规划方案评估：对下一轮分析阶段的迭代建议\n\n")
            f.write(analysis_reflection)

        with open(planning_reflection_output_file, 'w', encoding='utf-8') as f:
            f.write(f"# {city_name} 规划方案评估：对下一轮规划阶段的迭代建议\n\n")
            f.write(planning_reflection)

        print(f"  [✓] 评估完成！已生成两份独立的迭代建议文件。")
        
    except ValueError as err:
        print(f"[✗] 错误: {err}")
        sys.exit(1)
    except Exception as e:
        print(f"[✗] 错误: 在调用大模型进行评估时出错: {e}")
        sys.exit(1)


def main(args):
    try:
        print("--- [工作流 1/4] 开始应用规划方案，生成未来节点特征 ---")
        updated_node_feature_path = apply_multi_year_adjustments(
            adjustments_file=args.plan_file,
            original_node_file=args.original_node_feature_file,
            # [核心修改] 使用新的输出目录参数
            output_dir=args.artifacts_output_dir
        )
        if not updated_node_feature_path:
            raise Exception("步骤1失败，未能生成更新的节点特征文件。")
        print(f"[✓] 步骤1完成。更新后的节点特征文件已保存至: {updated_node_feature_path}")

        print("\n--- [工作流 2/4] 开始使用新特征文件，预测未来交通流量 ---")
        city_config = get_city_specific_config(args.city)
        predictor = TrafficPredictor(
            city=args.city,
            node_feature_file=updated_node_feature_path,
            # [核心修改] 使用新的输出目录参数
            output_dir=args.artifacts_output_dir,
            seed=args.seed,
            percentile=args.percentile,
            recovery_year=city_config['recovery_year'],
            normal_period=f"{city_config['normal_start_year']}-{city_config['normal_end_year']}"
        )
        results, new_predicted_flow_path = predictor.run()
        if not new_predicted_flow_path:
            raise Exception("步骤2失败，未能生成新的交通流预测文件。")
        print(f"[✓] 步骤2完成: 共 {len(results)} 条流量预测记录已生成。")

        print("\n--- [工作流 3/4] 开始计算并对比规划前后的最终指标 ---")
        with open(args.before_metrics_file, 'r', encoding='utf-8') as f:
            before_metrics = json.load(f)
        with open(args.plan_file, 'r', encoding='utf-8') as f:
            plan_data = json.load(f)
        with open(args.historical_features_file, 'r', encoding='utf-8') as f:
            historical_features = json.load(f)
            
        final_metrics = {}
        evaluation_years_list = [int(y.strip()) for y in args.evaluation_years.split(',')]
        for year in sorted(evaluation_years_list):
            print(f"  [->] 正在计算 {year} 年的最终指标...")
            # 注意：这里的 future_flow_file 路径是 TrafficPredictor.run() 返回的
            yearly_metrics = calculate_region_metrics(
                city_name=args.city,
                node_feature_file=updated_node_feature_path,
                historical_flow_file=args.original_historical_flow_file,
                future_flow_file=new_predicted_flow_path,
                year=year
            )
            for region_id, metrics in yearly_metrics.items():
                final_metrics.setdefault(region_id, {})[str(year)] = metrics
        
        summary_report_data = generate_summary_report(
            before_metrics, 
            final_metrics, 
            evaluation_years_list, 
            plan_data,
            historical_features
        )
        with open(args.summary_report_file, 'w', encoding='utf-8') as f:
            json.dump(summary_report_data, f, indent=2, ensure_ascii=False)
        print(f"[✓] 步骤3完成。规划后的最终指标计算完毕，详细的量化总结报告已保存至: {args.summary_report_file}")
        
        print_summary_from_report(summary_report_data)

        run_llm_evaluation(
            city_name=args.city,
            summary_report=summary_report_data,
            analysis_reflection_output_file=args.analysis_reflection_output_file,
            planning_reflection_output_file=args.planning_reflection_output_file
        )
        
        print("\n--- [✓] 整体工作流执行完毕！ ---")
        
    except FileNotFoundError as e:
        print(f"\n[错误] 启动工作流失败: 找不到输入文件 - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[错误] 工作流过程中发生未知错误: {e}")
        sys.exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="第四阶段：反思评估 - 应用规划，预测流量，评估效益，并生成迭代建议。")

    parser.add_argument('--plan-file', required=True, help='输入的规划文件路径')
    parser.add_argument('--before-metrics-file', required=True, help='规划前的指标文件路径')
    parser.add_argument('--analysis-reflection-output-file', required=True, help='[输出1] 分析反思文件路径')
    parser.add_argument('--planning-reflection-output-file', required=True, help='[输出2] 规划反思文件路径')
    parser.add_argument('--summary-report-file', required=True, help='[输出3] 量化总结报告文件路径')
    
    parser.add_argument('--city', required=True, help='城市名称')
    parser.add_argument('--original-node-feature-file', required=True, help='原始的节点特征文件')
    parser.add_argument('--original-historical-flow-file', required=True, help='原始的历史流量文件')
    parser.add_argument('--historical-features-file', required=True, help='用于计算成本差异的历史特征文件')
    
    parser.add_argument('--evaluation-years', type=str, default="2025,2030,2035", help='需要进行评估的年份')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--percentile', type=int, default=5)

    # [核心修改] 新增参数，用于接收总控脚本指定的输出目录
    parser.add_argument('--artifacts-output-dir', required=True, help='保存生成的节点特征和预测流量等中间产物的目录')

    args = parser.parse_args()
    main(args)
