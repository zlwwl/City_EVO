import os
import subprocess
import argparse
import time
import shutil

def run_subprocess(command, stage_name, stage_dir):
    """一个更健壮的子进程运行函数"""
    os.makedirs(stage_dir, exist_ok=True)
    print(f'\n=== [子任务开始] {stage_name} ===')
    print(f'--- 输出目录: {stage_dir}')
    
    cleaned_command = ' '.join(command.split())
    print(f"  > 执行: {cleaned_command}")
    
    result = subprocess.run(cleaned_command, shell=True, text=True)
    if result.returncode != 0:
        print(f'[✗] 子任务 {stage_name} 失败，终止流程。')
        exit(1)
    print(f'=== [✓] 子任务完成: {stage_name} ===')
    time.sleep(1)

def run_a_full_stage_cycle(
    stage_number, 
    num_rounds, 
    year_configs, 
    poi_bounds,
    # [核心修改] 接收当前演进中的文件路径作为输入
    current_node_feature_file,
    current_future_flow_file,
    common_args
):
    """
    为一个完整的“阶段”执行所有轮次的迭代。
    它会返回此阶段最终生成的“更新版”节点特征和流量预测文件路径。
    """
    print(f'\n\n################################################')
    print(f'#### 🚀 启动阶段 {stage_number}: 共 {num_rounds} 轮迭代 ####')
    print(f'#### 基准节点文件: {os.path.basename(current_node_feature_file)}')
    print(f'#### 基准流量文件: {os.path.basename(current_future_flow_file)}')
    print('################################################\n')

    last_analysis_reflection = None
    last_planning_reflection = None
    stage_base_dir = os.path.join(common_args['output_dir'], f'stage{stage_number}_round1')

    final_round_dir = "" # 用于记录最后一轮的目录

    for i in range(1, num_rounds + 1):
        round_name = f'stage{stage_number}_round{i}'
        round_dir = os.path.join(common_args['output_dir'], round_name)
        final_round_dir = round_dir # 持续更新
        print(f'\n--- 开始第 {i}/{num_rounds} 轮 ---')

        # --- 识别 ---
        if i == 1:
            run_subprocess(
                f'python city_identify.py --city-name {common_args["city"]} '
                f'--years "{year_configs["identify"]}" '
                # [核心修改] 使用演进中的文件路径
                f'--node-feature-file "{current_node_feature_file}" '
                f'--historical-flow-file "{common_args["historical_flow_file"]}" '
                f'--future-flow-file "{current_future_flow_file}" '
                f'--metrics-output-file "{os.path.join(round_dir, "multi_year_metrics.json")}" '
                f'--neighborhood-output-file "{os.path.join(round_dir, "neighborhoods.json")}" '
                f'{common_args["num_areas_arg_str"]}',
                f'{round_name} / ① 城市识别',
                round_dir
            )
        else:
            print(f'\n--- 复用 {stage_base_dir} 的识别结果 ---')
            os.makedirs(round_dir, exist_ok=True)
            shutil.copy(os.path.join(stage_base_dir, "multi_year_metrics.json"), round_dir)
            shutil.copy(os.path.join(stage_base_dir, "neighborhoods.json"), round_dir)

        # --- 分析 ---
        analysis_cmd = (
            f'python city_analysis.py --city-name {common_args["city"]} '
            f'--historical-years "{year_configs["analysis"]}" '
            # [核心修改] 使用演进中的文件路径
            f'--node-feature-file "{current_node_feature_file}" '
            f'--metrics-file "{os.path.join(round_dir, "multi_year_metrics.json")}" '
            f'--neighborhoods-file "{os.path.join(round_dir, "neighborhoods.json")}" '
            f'--report-output-file "{os.path.join(round_dir, "analysis_report.txt")}" '
            f'--features-output-file "{os.path.join(round_dir, "historical_features.json")}" '
            f'--batch-size {common_args["batch_size"]}'
        )
        if last_analysis_reflection:
            analysis_cmd += f' --reflection-file "{last_analysis_reflection}"'
        run_subprocess(analysis_cmd, f'{round_name} / ② 深度分析', round_dir)

        # --- 规划 ---
        planning_cmd = (
            f'python city_planning.py --city-name {common_args["city"]} '
            f'--target-years "{year_configs["planning"]}" '
            f'--analysis-report-file "{os.path.join(round_dir, "analysis_report.txt")}" '
            f'--historical-features-file "{os.path.join(round_dir, "historical_features.json")}" '
            f'--output-file "{os.path.join(round_dir, "multi_year_plan.json")}" '
            f'--poi-lower-bound {poi_bounds["lower"]} '
            f'--poi-upper-bound {poi_bounds["upper"]}'
        )
        if last_planning_reflection:
            planning_cmd += f' --reflection-file "{last_planning_reflection}"'
        run_subprocess(planning_cmd, f'{round_name} / ③ 规划生成', round_dir)
        
        # --- 反思 ---
        last_analysis_reflection = os.path.join(round_dir, "reflection_for_analysis.txt")
        last_planning_reflection = os.path.join(round_dir, "reflection_for_planning.txt")
        run_subprocess(
            f'python city_reflect.py '
            f'--plan-file "{os.path.join(round_dir, "multi_year_plan.json")}" '
            f'--before-metrics-file "{os.path.join(round_dir, "multi_year_metrics.json")}" '
            f'--analysis-reflection-output-file "{last_analysis_reflection}" '
            f'--planning-reflection-output-file "{last_planning_reflection}" '
            f'--summary-report-file "{os.path.join(round_dir, "summary_report.json")}" '
            f'--city {common_args["city"]} '
            # [核心修改] 使用演进中的文件路径作为“原始”文件进行应用
            f'--original-node-feature-file "{current_node_feature_file}" '
            f'--original-historical-flow-file "{common_args["historical_flow_file"]}" '
            f'--historical-features-file "{os.path.join(round_dir, "historical_features.json")}" '
            f'--evaluation-years "{year_configs["evaluation"]}" '
            f'--artifacts-output-dir "{round_dir}"',
            f'{round_name} / ④ 反思评估',
            round_dir
        )
    
    # [核心修改] 返回此阶段最终生成的、可供下一阶段继承的文件路径
    final_node_feature_path = os.path.join(final_round_dir, "node_feature_updated.csv")
    final_future_flow_path = os.path.join(final_round_dir, "flow_yearly_predict.csv")
    
    return final_node_feature_path, final_future_flow_path


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    print(f'\n======================================================')
    print(f'🌆 城市: {args.city}')
    print(f'📂 总输出目录: {args.output_dir}')
    print(f'🔄 阶段一轮数: {args.stage1_rounds} | 阶段二轮数: {args.stage2_rounds} | 阶段三轮数: {args.stage3_rounds}')
    print('======================================================\n')

    # [核心修改] 准备通用参数和可演进的初始文件路径
    
    # 静态文件
    historical_flow_file = os.path.join(args.data_dir, args.city, "flow_yearly.csv")
    
    # 这些文件路径将在阶段之间传递和更新
    node_feature_path = os.path.join(args.data_dir, args.city, "node_feature.csv")
    future_flow_path = os.path.join(args.data_dir, args.city, "flow_yearly_predict.csv")

    common_args = {
        'city': args.city,
        'output_dir': args.output_dir,
        'data_dir': args.data_dir,
        'historical_flow_file': historical_flow_file,
        'num_areas_arg_str': f'--num-areas {args.num_areas}' if args.num_areas is not None and args.num_areas > 0 else '',
        'batch_size': args.batch_size
    }

    # 准备各阶段的配置
    stage1_years = {"identify": args.stage1_years_identify, "analysis": args.stage1_years_analysis, "planning": args.stage1_years_planning, "evaluation": args.stage1_years_evaluation}
    stage2_years = {"identify": args.stage2_years_identify, "analysis": args.stage2_years_analysis, "planning": args.stage2_years_planning, "evaluation": args.stage2_years_evaluation}
    stage3_years = {"identify": args.stage3_years_identify, "analysis": args.stage3_years_analysis, "planning": args.stage3_years_planning, "evaluation": args.stage3_years_evaluation}
    
    stage1_poi_bounds = {"lower": args.stage1_poi_lower_bound, "upper": args.stage1_poi_upper_bound}
    stage2_poi_bounds = {"lower": args.stage2_poi_lower_bound, "upper": args.stage2_poi_upper_bound}
    stage3_poi_bounds = {"lower": args.stage3_poi_lower_bound, "upper": args.stage3_poi_upper_bound}

    # 依次执行三个阶段，并传递演进中的文件
    if args.stage1_rounds > 0:
        new_node_path, new_flow_path = run_a_full_stage_cycle(
            1, args.stage1_rounds, stage1_years, stage1_poi_bounds, 
            node_feature_path, future_flow_path, common_args
        )
        # 更新文件路径，为下一阶段做准备
        node_feature_path = new_node_path
        future_flow_path = new_flow_path

    if args.stage2_rounds > 0:
        new_node_path, new_flow_path = run_a_full_stage_cycle(
            2, args.stage2_rounds, stage2_years, stage2_poi_bounds, 
            node_feature_path, future_flow_path, common_args
        )
        # 再次更新
        node_feature_path = new_node_path
        future_flow_path = new_flow_path

    if args.stage3_rounds > 0:
        run_a_full_stage_cycle(
            3, args.stage3_rounds, stage3_years, stage3_poi_bounds, 
            node_feature_path, future_flow_path, common_args
        )

    print('\n====================================')
    print(f'🏁 所有阶段和轮次执行完毕。')
    print('====================================\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='城市智能规划系统总控脚本（多阶段、多轮次工作流）')
    
    # --- 核心参数 ---
    parser.add_argument('--city', type=str, default='London', help='城市名称')
    parser.add_argument('--output-dir', type=str, default='iteration_results', help='所有迭代结果的根输出目录')
    parser.add_argument('--data-dir', type=str, default='./data', help='包含所有城市数据文件夹的根目录')
    parser.add_argument('--num-areas', type=int, default=20, help='(识别阶段) 指定筛选出的最关键区域数量')
    parser.add_argument('--batch-size', type=int, default=5, help='(分析阶段) 每批分析的区域数量')
    
    # --- 阶段轮数控制 ---
    parser.add_argument('--stage1-rounds', type=int, default=3, help='阶段一的执行轮数')
    parser.add_argument('--stage2-rounds', type=int, default=3, help='阶段二的执行轮数')
    parser.add_argument('--stage3-rounds', type=int, default=3, help='阶段三的执行轮数')

    # --- 阶段年份配置 ---
    parser.add_argument('--stage1-years-identify', type=str, default="2015,2020,2025,2030,2035", help='阶段一识别年份')
    parser.add_argument('--stage1-years-analysis', type=str, default="2017,2020,2023", help='阶段一分析年份')
    parser.add_argument('--stage1-years-planning', type=str, default="2024,2025", help='阶段一规划年份')
    parser.add_argument('--stage1-years-evaluation', type=str, default="2025,2030,2035", help='阶段一评估年份')

    parser.add_argument('--stage2-years-identify', type=str, default="2020,2025,2030,2035", help='阶段二识别年份')
    parser.add_argument('--stage2-years-analysis', type=str, default="2025,2020,2025", help='阶段二分析年份')
    parser.add_argument('--stage2-years-planning', type=str, default="2026,2027,2028,2029,2030", help='阶段二规划年份')
    parser.add_argument('--stage2-years-evaluation', type=str, default="2030,2035", help='阶段二评估年份')

    parser.add_argument('--stage3-years-identify', type=str, default="2025,2030,2035", help='阶段三识别年份')
    parser.add_argument('--stage3-years-analysis', type=str, default="2025,2030,2035", help='阶段三分析年份')
    parser.add_argument('--stage3-years-planning', type=str, default="2031,2032,2033,2034,2035", help='阶段三规划年份')
    parser.add_argument('--stage3-years-evaluation', type=str, default="2035", help='阶段三评估年份')
    
    # --- [核心修改] 新增各阶段的POI约束配置 ---
    parser.add_argument('--stage1-poi-lower-bound', type=int, default=4000)
    parser.add_argument('--stage1-poi-upper-bound', type=int, default=8000)
    parser.add_argument('--stage2-poi-lower-bound', type=int, default=4000)
    parser.add_argument('--stage2-poi-upper-bound', type=int, default=8000)
    parser.add_argument('--stage3-poi-lower-bound', type=int, default=4000)
    parser.add_argument('--stage3-poi-upper-bound', type=int, default=8000)
    
    args = parser.parse_args()
    main(args)