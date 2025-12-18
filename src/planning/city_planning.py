import argparse
import json
import os
from openai import OpenAI
from typing import Dict

# --- [V2.3: 积木法 + 彻底移除所有多行字符串] ---

PROMPT_ROLE = '\n'.join([
    '# 角色',
    '你是一名顶级的城市发展战略总规划师，拥有丰富的交通工程和区域经济学知识。你的任务是将一份详细的“根本原因分析报告”转化为一份分阶段的、可量化的、有明确目标的多年期城市发展行动规划。'
])

PROMPT_TASK = '\n'.join([
    '# 任务',
    '根据下面提供的多个上下文（诊断报告、历史数据等），为报告中涉及的关键区域及其周边区域，制定一个面向未来 **__TARGET_YEARS__** 的、具体的POI和车道数调整计划，切记POI调整量不得过低'
])

PROMPT_INDICATOR_CONTEXT = '\n'.join([
    '# 输入上下文 1：核心指标深度解读 (为你提供深度上下文)',
    '- **`potential_score` (潜力分)** = `活力分 * 健康分`。这是一个复合指标：',
    '    - **`活力分`** 由“标准化的日均流量”和“标准化的POI总量”加权得出。它代表区域的经济与社会吸引力。',
    '    - **`健康分`** 是一个与`traffic_pressure`负相关的函数 (`1 - Sigmoid(traffic_pressure)`)。交通压力越大，健康分越低。',
    '- **`traffic_pressure` (交通压力)** = `peak_hour_flow / capacity`。它直接反映了高峰时段的拥堵程度。',
    '- **`service_level` (服务水平)** 是根据**双向日均流量**、**车道数**和**卡车比例**，在标准的“服务水平流量表”中查表确定的。'
])

PROMPT_ANALYSIS_REPORT = '\n'.join([
    '# 输入上下文 2: 专家诊断报告 (Analysis Report)',
    '这是你团队的诊断专家对每个关键区域问题所在的深入分析和初步优化方向。你的规划方案必须严格围绕这份报告的结论展开。',
    '---',
    '__ANALYSIS_REPORT_PLACEHOLDER__',
    '---'
])

PROMPT_REFLECTION_REPORT = '\n'.join([
    '# 输入上下文 3: 上一轮规划策略反思 (Planning Reflection Report)',
    '这是上一轮规划在“策略和方向”上的核心反思。请务必结合其中的建议，制定出更有效、更大胆的新一轮规划策略。',
    '---',
    '__REFLECTION_PLACEHOLDER__',
    '---'
])

PROMPT_HISTORICAL_DATA = '\n'.join([
    '# 输入上下文 4：历史数据基线 (Historical Baseline)',
    '这是所有相关区域在过去几年的POI和车道数存量数据。你的规划将基于此进行调整。',
    '---',
    '__HISTORICAL_FEATURES_PLACEHOLDER__',
    '---'
])

PROMPT_CHAIN_OF_THOUGHT = '\n'.join([
    '# 核心规划指令',
    '',
    '## **年度规划思维链 (Chain-of-Thought for Each Year)**',
    '在为 **每一个规划年份** 制定计划时，你必须遵循以下思考步骤：',
    '1.  **识别年度首要问题 (Identify Priority)**：回顾“诊断报告”，结合“战略优化总目标”，确定本年度最迫切需要解决的问题区域或问题类型。',
    '2.  **制定POI调整方案 (Formulate POI Solution)**：围绕首要问题，制定本年度所有相关的POI调整方案。思考如何通过增减不同类型的POI（商业、住宅、物流等）来引导人流和车流。',
    '3.  **指派车道优化名额 (Assign Lane Upgrade Quota)**：在所有POI调整都构思完毕后，独立评估并找出那个**最难以通过POI调整来解决拥堵问题的、最关键的瓶颈区域**，并将本年度**唯一一次**增加车道的机会分配给它，且每年只能增加一条车道。这是一个独立的、基于全局严重性的决策。',
    '4.  **合并与核查 (Consolidate & Verify)**：在最终确定本年度所有区域的调整方案后，进行最终检查，确保：',
    '    -   **[关键] 对同一个区域的所有调整（无论是POI还是车道），必须合并到该区域ID下的一个条目中。绝不能为同一个区域ID生成多个条目。**',
    '    -   每年增加车道的区域数量**严格等于1个**（且每年只能增加一条车道数）。',
    '    -   每一年POI调整量的绝对值总和，严格落在 **__POI_LOWER_BOUND__ 至 __POI_UPPER_BOUND__** 的区间内。'
])

PROMPT_GOALS_AND_PRINCIPLES = '\n'.join([
    '## **战略优化总目标 (Strategic Goals)**',
    '你的最终目标是通过调整，在规划期末显著达成以下成果：',
    '1.  **最小化** `is_high_pressure` 为 `true` 的区域数量。',
    '2.  **根除** 服务水平为 `F` 和 `E` 的区域。',
    '3.  **最大化** 服务水平为 `B` 及以上的区域数量。',
    '',
    '## 其他规划原则',
    '1.  **响应式规划**：你的每一项调整都必须明确是为了解决“诊断报告”中提到的某个具体问题。',
    '2.  **量化与具体**：规划方案必须是具体的数值。',
    '3.  **分阶段实施**：将你的规划方案分解到 **__TARGET_YEARS__** 这几个关键年份。',
    '4.  **车道调整的独特性限制 (Uniqueness Constraint)**：一个区域在整个多年期规划中，**最多只能被增加一条车道**。例如，如果A区域在2024年增加了车道，那么在2025年及以后，不能再为A区域增加车道。',
    '5.  **区域调整合理性 (指导原则)**: 在达成总量目标的同时，对单个区域的POI调整量**最好不要超过该区域现有POI总量的50%**。但如果`诊断报告`要求对某区域进行根本性重建，则允许你打破此限制。'
])

PROMPT_OUTPUT_FORMAT = '\n'.join([
    '# 输出格式要求',
    '请严格按照以下JSON格式返回你的完整规划方案，不要包含任何额外的解释性文本。',
    '**关键指令**: 在"reason"字段中，请**极其简要**地说明调整的核心原因（例如："CoT: 解决拥堵" 或 "CoT: 提升活力"），必须避免长篇大论，以防输出被截断。',
    '```json',
    '{',
    '  "multi_year_plan": {',
    '    "年份1": {',
    '      "区域ID_1": {',
    '        "adjustments": {',
    '          "Commercial_10km": {',
    '            "new_value": 150,',
    '            "reason": "CoT: 提升活力，响应诊断报告。"',
    '          },',
    '          "Logistics_10km": {',
    '            "new_value": 50,',
    '            "reason": "CoT: 功能区调整。"',
    '          }',
    '        }',
    '      },',
    '      "区域ID_2": {',
    '         "adjustments": {',
    '            "NumberOfLanes": {',
    '              "new_value": 6,',
    '              "reason": "CoT: 指派车道名额，解决瓶颈。"',
    '            }',
    '         }',
    '      }',
    '    }',
    '  }',
    '}',
    '```'
])


def build_llm_client():
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key, please set DASHSCOPE_API_KEY or OPENAI_API_KEY."
        )
    return OpenAI(
        base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        api_key=api_key
    )


def ask_llm(question: str) -> str:
    # 调用大模型生成规划方案
    client = build_llm_client()
    response = client.chat.completions.create(
        model='qwen3-coder-480b-a35b-instruct',
        messages=[
            {'role': 'system', 'content': 'You are a top-tier urban development master planner. Your task is to convert a detailed root-cause analysis report into a phased, quantifiable, and actionable multi-year urban development plan.'},
            {'role': 'user', 'content': question}
        ],
        temperature=0.1,
        top_p=0.8,
        max_tokens=65536,
        response_format={'type': 'json_object'}
    )
    return response.choices[0].message.content

def main(args):
    # 将所有prompt积木拼接起来
    prompt_parts = [
        PROMPT_ROLE,
        PROMPT_TASK,
        PROMPT_INDICATOR_CONTEXT,
        PROMPT_ANALYSIS_REPORT,
        PROMPT_REFLECTION_REPORT,
        PROMPT_HISTORICAL_DATA,
        PROMPT_CHAIN_OF_THOUGHT,
        PROMPT_GOALS_AND_PRINCIPLES,
        PROMPT_OUTPUT_FORMAT
    ]
    prompt_template = "\n".join(prompt_parts)

    print(f"--- [工作流启动] 开始为城市 `{args.city_name}` 制定规划方案 ---")

    try:
        print(f"  [->] 正在加载诊断报告: {args.analysis_report_file}")
        with open(args.analysis_report_file, 'r', encoding='utf-8') as f:
            analysis_report = f.read()

        print(f"  [->] 正在加载历史特征数据: {args.historical_features_file}")
        with open(args.historical_features_file, 'r', encoding='utf-8') as f:
            historical_features = json.load(f)
        
        historical_features_str = json.dumps(historical_features, indent=2, ensure_ascii=False)
        print("  [✓] 所有输入文件加载成功。")

    except FileNotFoundError as e:
        print(f"[✗] 错误: 找不到输入文件 {e}。")
        return
    except Exception as e:
        print(f"[✗] 错误: 加载文件时出错: {e}")
        return

    reflection_text_section = ""
    if args.reflection_file and os.path.exists(args.reflection_file):
        try:
            print(f"  [->] 正在加载为规划阶段准备的反思报告: {args.reflection_file}")
            with open(args.reflection_file, 'r', encoding='utf-8') as f:
                reflection_text = f.read()
            reflection_text_section = reflection_text
            print("  [✓] 已加载规划反思报告，将用于指导策略制定。")
        except Exception as e:
            print(f"[!] 警告: 加载反思报告时出错: {e}，将跳过此输入。")
    else:
        print("  [i] 未提供独立的'规划反思报告'输入，将直接基于当前诊断报告进行规划。")

    target_years_str = ', '.join(args.target_years.split(',')) + '年'
    
    prompt = prompt_template.replace("__TARGET_YEARS__", target_years_str)
    prompt = prompt.replace("__ANALYSIS_REPORT_PLACEHOLDER__", analysis_report)
    prompt = prompt.replace("__HISTORICAL_FEATURES_PLACEHOLDER__", historical_features_str)
    # [核心修改] 使用命令行参数替换硬编码
    prompt = prompt.replace("__POI_LOWER_BOUND__", str(args.poi_lower_bound))
    prompt = prompt.replace("__POI_UPPER_BOUND__", str(args.poi_upper_bound))

    if reflection_text_section:
        prompt = prompt.replace(PROMPT_REFLECTION_REPORT, PROMPT_REFLECTION_REPORT.replace("__REFLECTION_PLACEHOLDER__", reflection_text_section))
    else:
        prompt = prompt.replace(PROMPT_REFLECTION_REPORT, "")


    print("\n--- [工作流核心] 正在调用大模型生成规划方案... ---")
    try:
        llm_response_str = ask_llm(prompt)
        planning_data = json.loads(llm_response_str)
        
        if 'multi_year_plan' not in planning_data:
            print("[✗] 错误: 大模型返回的JSON中缺少顶层 'multi_year_plan' 键。")
            return
            
        print("  [✓] 已成功接收并解析大模型的规划方案。")

    except json.JSONDecodeError:
        print("[✗] 错误: 大模型返回的不是有效的JSON格式。")
        print("--- 模型原始输出 ---")
        print(llm_response_str)
        print("--------------------")
        return
    except Exception as e:
        print(f"[✗] 错误: 调用大模型时发生未知错误: {e}")
        return

    try:
        output_file = args.output_file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(planning_data, f, indent=2, ensure_ascii=False)

        print(f"\n--- [✓] 规划完成！---")
        print(f"最终的多年度规划方案已保存至: {output_file}")
    except Exception as e:
        print(f"[✗] 错误: 保存最终规划文件时出错: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="第三阶段：根据分析报告和历史数据，生成多年度城市规划方案。")
    
    parser.add_argument("--city-name", type=str, default="London")
    parser.add_argument("--target-years", type=str, required=True)

    parser.add_argument("--analysis-report-file", type=str, required=True)
    parser.add_argument("--historical-features-file", type=str, required=True)

    parser.add_argument("--reflection-file", type=str, default=None,
                        help="(可选) 前一轮规划策略反思报告文件")

    parser.add_argument("--output-file", type=str, required=True)

    # [核心修改] 新增参数以实现动态配置
    parser.add_argument("--poi-lower-bound", type=int, default=4000, help="POI调整总量的下限")
    parser.add_argument("--poi-upper-bound", type=int, default=8000, help="POI调整总量的上限")

    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    main(args)
