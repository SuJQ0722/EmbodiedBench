#!/bin/bash

################################################################################
# EmbodiedBench 数据生成流水线脚本
# 
# 该脚本按顺序执行三个数据生成步骤：
# 1. expand_expert_actions_official.py  - 执行专家轨迹并生成扩展动作数据
# 2. generate_visual_descriptions_official.py - 为扩展动作生成视觉描述
# 3. generate_reflections_official.py - 生成自我反思数据
#
# 重要提示 - 数据文件说明:
# - eb_alfred_trajectory_augmented_prior_dataset.json (JSON格式)
#   用于STEP1，包含专家轨迹的对话格式数据，用于环境执行
#
# - simple_data.jsonl (JSONL格式)
#   用于STEP2，包含visual_description字段，用于提取专家状态描述
#   每行一个JSON对象，包含image_path, visual_description, action等字段
#
# 作者: EmbodiedBench Team
# 日期: 2025-11-03
################################################################################

set -e  # 遇到错误立即退出
set -u  # 使用未定义变量时报错

################################################################################
# 配置区域 - 根据需要修改这些参数
################################################################################

# 数据路径配置
BASE_DIR="" # TODO: 请将路径修改为实际路径
DATA_DIR="${BASE_DIR}/eb_alfred_trajectory_augmented_prior_dataset"

# STEP 1: expand_expert_actions 使用的输入文件 (JSON格式)
EXPERT_TRAJ_JSON="${DATA_DIR}/eb_alfred_trajectory_augmented_prior_dataset.json"

# STEP 2: generate_visual_descriptions 使用的专家数据文件 (JSONL格式，包含visual_description)
EXPERT_DATA_JSONL="${DATA_DIR}/simple_data.jsonl"

# 输出路径配置
OUTPUT_DIR="${BASE_DIR}/data/expert_execution_results"
EXPANDED_OUTPUT_DIR="${BASE_DIR}/data/expanded_data"

# 模型配置
MODEL_FILTER="claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500"
EVAL_SET="base"  # 可选: base, common_sense, complex_instruction, spatial, visual_appearance, long_horizon, 或 None

# LLM API 配置
LLM_API_KEY="sk-lNAfLdE1AMKr6AV6a3qaNZ86BIPdEUKdyZ26VogskVpeCDjn"
LLM_BASE_URL="http://47.254.87.71:3000/v1"
LLM_MODEL="gpt-4o"  # 可选: gpt-4o, gpt-4o-mini, gpt-4-turbo

# 图像配置
RESOLUTION=500

# 处理限制（用于测试）
MAX_EPISODES=""  # 留空表示处理所有，或设置为数字如 "5" 限制处理数量
EPISODE_IDS=""   # 留空表示处理所有，或设置如 "1,2,3" 处理特定episode

# Debug 模式 (true/false)
DEBUG_MODE=false

################################################################################
# 函数定义
################################################################################

# 打印带颜色的消息
print_info() {
    echo -e "\033[1;34m[INFO]\033[0m $1"
}

print_success() {
    echo -e "\033[1;32m[SUCCESS]\033[0m $1"
}

print_error() {
    echo -e "\033[1;31m[ERROR]\033[0m $1"
}

print_warning() {
    echo -e "\033[1;33m[WARNING]\033[0m $1"
}

print_section() {
    echo ""
    echo "================================================================================"
    echo "$1"
    echo "================================================================================"
    echo ""
}

# 检查文件是否存在
check_file_exists() {
    if [ ! -f "$1" ]; then
        print_error "文件不存在: $1"
        exit 1
    fi
}

# 检查目录是否存在，不存在则创建
ensure_dir_exists() {
    if [ ! -d "$1" ]; then
        print_warning "目录不存在，正在创建: $1"
        mkdir -p "$1"
    fi
}

################################################################################
# STEP 1: 执行专家轨迹并生成扩展动作数据
################################################################################
run_step1_expand_expert_actions() {
    print_section "STEP 1: 执行专家轨迹并生成扩展动作数据"
    
    print_info "脚本功能说明:"
    echo "  - 文件: expand_expert_actions_official.py"
    echo "  - 功能: 从专家轨迹数据(JSON格式)中读取动作序列，在环境中执行这些动作"
    echo "  - 输入文件: ${EXPERT_TRAJ_JSON}"
    echo "  - 主要特性:"
    echo "    1. 执行专家动作并保存每一步的观察图像"
    echo "    2. 使用LLM选择令人困惑/误导性的替代动作"
    echo "    3. 在沙盒环境中执行替代动作并保存结果"
    echo "    4. 生成详细的执行统计信息(成功率、token使用量等)"
    echo "  - 输出:"
    echo "    - 专家动作图像: ${OUTPUT_DIR}/<model>/<eval_set>/episode_X/step_XXX_expert.png"
    echo "    - 扩展动作图像: ${EXPANDED_OUTPUT_DIR}/<model>/<eval_set>/episode_X/step_XXX_expanded.png"
    echo "    - 统计信息: episode_X_stats.json"
    echo ""
    
    # 检查输入文件
    check_file_exists "$EXPERT_TRAJ_JSON"
    
    # 构建命令参数
    local CMD="python3 ${BASE_DIR}/expand_expert_actions_official.py \
        --input \"${EXPERT_TRAJ_JSON}\" \
        --output \"${OUTPUT_DIR}\" \
        --expanded_output \"${EXPANDED_OUTPUT_DIR}\" \
        --model \"${MODEL_FILTER}\" \
        --resolution ${RESOLUTION} \
        --generate_expanded True \
        --llm_api_key \"${LLM_API_KEY}\" \
        --llm_base_url \"${LLM_BASE_URL}\" \
        --llm_model \"${LLM_MODEL}\""
    
    # 添加可选参数
    if [ -n "$EVAL_SET" ]; then
        CMD="${CMD} --eval_set \"${EVAL_SET}\""
    fi
    
    if [ -n "$MAX_EPISODES" ]; then
        CMD="${CMD} --max_episodes ${MAX_EPISODES}"
    fi
    
    if [ -n "$EPISODE_IDS" ]; then
        CMD="${CMD} --episode_ids \"${EPISODE_IDS}\""
    fi
    
    print_info "执行命令:"
    echo "$CMD"
    echo ""
    
    # 执行命令
    eval $CMD
    
    print_success "STEP 1 完成! 扩展数据已保存到: ${EXPANDED_OUTPUT_DIR}"
}

################################################################################
# STEP 2: 为扩展动作生成视觉描述
################################################################################
run_step2_generate_visual_descriptions() {
    print_section "STEP 2: 为扩展动作生成视觉描述"
    
    print_info "脚本功能说明:"
    echo "  - 文件: generate_visual_descriptions_official.py"
    echo "  - 功能: 为扩展动作的执行结果生成自然语言的视觉描述"
    echo "  - 输入文件: ${EXPERT_DATA_JSONL} (包含visual_description字段)"
    echo "  - 主要特性:"
    echo "    1. 从专家数据中提取当前状态和专家下一状态的描述"
    echo "    2. 调用VLM(Vision-Language Model)为扩展动作生成视觉描述"
    echo "    3. 组合所有信息生成完整的JSONL格式数据"
    echo "  - 输入:"
    echo "    - 专家数据: ${EXPERT_DATA_JSONL} (JSONL格式，包含visual_description)"
    echo "    - 扩展数据: ${EXPANDED_OUTPUT_DIR} (STEP1的输出)"
    echo "  - 输出:"
    echo "    - JSONL文件，每条记录包含:"
    echo "      * current_visual_state: 当前状态描述"
    echo "      * expert_action: 专家动作"
    echo "      * expert_next_state_text: 专家动作后的状态描述"
    echo "      * expand_action_description: 扩展动作"
    echo "      * expand_next_state_text: 扩展动作后的状态描述(VLM生成)"
    echo ""
    
    # 定义输出文件路径
    local OUTPUT_JSONL="${BASE_DIR}/data/visual_descriptions_output.jsonl"
    
    # 检查输入
    check_file_exists "${EXPERT_DATA_JSONL}"
    if [ ! -d "$EXPANDED_OUTPUT_DIR" ]; then
        print_error "扩展数据目录不存在: ${EXPANDED_OUTPUT_DIR}"
        print_error "请先运行 STEP 1"
        exit 1
    fi
    
    # 构建命令
    local CMD="python3 ${BASE_DIR}/generate_visual_descriptions_official.py \
        --expert-data \"${EXPERT_DATA_JSONL}\" \
        --input-dir \"${EXPANDED_OUTPUT_DIR}\" \
        --output \"${OUTPUT_JSONL}\" \
        --vlm-model \"${LLM_MODEL}\" \
        --model-type remote"
    
    # 添加过滤参数
    if [ -n "$MODEL_FILTER" ]; then
        CMD="${CMD} --model-filter \"${MODEL_FILTER}\""
    fi
    
    if [ -n "$EVAL_SET" ]; then
        CMD="${CMD} --eval-subset-filter \"${EVAL_SET}\""
    fi
    
    if [ -n "$MAX_EPISODES" ]; then
        CMD="${CMD} --max-episodes ${MAX_EPISODES}"
    fi
    
    # Debug模式下添加 --no-generate 跳过VLM调用
    if [ "$DEBUG_MODE" = true ]; then
        CMD="${CMD} --no-generate"
        print_warning "Debug模式: 跳过VLM描述生成"
    fi
    
    print_info "执行命令:"
    echo "$CMD"
    echo ""
    
    # 执行命令
    eval $CMD
    
    print_success "STEP 2 完成! 视觉描述已保存到: ${OUTPUT_JSONL}"
}

################################################################################
# STEP 3: 生成自我反思数据
################################################################################
run_step3_generate_reflections() {
    print_section "STEP 3: 生成自我反思数据"
    
    print_info "脚本功能说明:"
    echo "  - 文件: generate_reflections_official.py"
    echo "  - 功能: 基于专家动作和替代动作生成对比性反思推理"
    echo "  - 主要特性:"
    echo "    1. 读取包含专家和扩展动作的JSONL数据"
    echo "    2. 构建对比性提示词，要求LLM以专家身份进行推理"
    echo "    3. 生成第一人称的内部独白式反思"
    echo "    4. 使用对比性推理模式分析为何选择专家动作而非替代动作"
    echo "  - 反思内容包括:"
    echo "    - 分析当前状态和任务需求"
    echo "    - 对每个替代动作，先承认其表面合理性，再解释为何不优"
    echo "    - 证明专家动作为何最合适"
    echo "    - 识别引导决策的关键线索和约束"
    echo "  - 输出:"
    echo "    - JSONL文件，每条记录添加 'reflection' 字段"
    echo ""
    
    # 定义输入输出文件
    local INPUT_JSONL="${BASE_DIR}/data/visual_descriptions_output.jsonl"
    local OUTPUT_JSONL="${BASE_DIR}/data/reflections_output.jsonl"
    
    # 检查输入文件
    check_file_exists "$INPUT_JSONL"
    
    # 构建命令
    local CMD="python3 ${BASE_DIR}/generate_reflections_official.py \
        --input \"${INPUT_JSONL}\" \
        --output \"${OUTPUT_JSONL}\" \
        --model \"${LLM_MODEL}\" \
        --api_key \"${LLM_API_KEY}\" \
        --base_url \"${LLM_BASE_URL}\""
    
    # Debug模式
    if [ "$DEBUG_MODE" = true ]; then
        CMD="${CMD} --debug"
        print_warning "Debug模式: 仅处理1条记录"
    elif [ -n "$MAX_EPISODES" ]; then
        # 如果设置了max_episodes，计算最大条目数（假设每个episode平均10步）
        local MAX_ENTRIES=$((MAX_EPISODES * 10))
        CMD="${CMD} --max_entries ${MAX_ENTRIES}"
    fi
    
    print_info "执行命令:"
    echo "$CMD"
    echo ""
    
    # 执行命令
    eval $CMD
    
    print_success "STEP 3 完成! 反思数据已保存到: ${OUTPUT_JSONL}"
}

################################################################################
# 主流程
################################################################################
main() {
    print_section "EmbodiedBench 数据生成流水线"
    
    print_info "配置信息:"
    echo "  - 工作目录: ${BASE_DIR}"
    echo "  - 输入数据目录: ${DATA_DIR}"
    echo "  - STEP1 输入(JSON): ${EXPERT_TRAJ_JSON}"
    echo "  - STEP2 输入(JSONL): ${EXPERT_DATA_JSONL}"
    echo "  - 输出目录: ${OUTPUT_DIR}"
    echo "  - 扩展数据目录: ${EXPANDED_OUTPUT_DIR}"
    echo "  - 模型过滤: ${MODEL_FILTER}"
    echo "  - 评估集: ${EVAL_SET}"
    echo "  - LLM模型: ${LLM_MODEL}"
    echo "  - 图像分辨率: ${RESOLUTION}"
    if [ -n "$MAX_EPISODES" ]; then
        echo "  - 最大处理episode数: ${MAX_EPISODES}"
    fi
    if [ "$DEBUG_MODE" = true ]; then
        print_warning "运行在DEBUG模式"
    fi
    echo ""
    
    # 询问用户要执行哪些步骤
    echo "请选择要执行的步骤:"
    echo "  1) 仅执行 STEP 1 (扩展专家动作)"
    echo "  2) 仅执行 STEP 2 (生成视觉描述)"
    echo "  3) 仅执行 STEP 3 (生成反思数据)"
    echo "  4) 执行 STEP 1 + STEP 2"
    echo "  5) 执行 STEP 2 + STEP 3"
    echo "  6) 执行完整流水线 (STEP 1 + 2 + 3)"
    echo "  0) 退出"
    echo ""
    read -p "请输入选项 [0-6]: " choice
    
    case $choice in
        1)
            run_step1_expand_expert_actions
            ;;
        2)
            run_step2_generate_visual_descriptions
            ;;
        3)
            run_step3_generate_reflections
            ;;
        4)
            run_step1_expand_expert_actions
            run_step2_generate_visual_descriptions
            ;;
        5)
            run_step2_generate_visual_descriptions
            run_step3_generate_reflections
            ;;
        6)
            run_step1_expand_expert_actions
            run_step2_generate_visual_descriptions
            run_step3_generate_reflections
            ;;
        0)
            print_info "退出"
            exit 0
            ;;
        *)
            print_error "无效选项: $choice"
            exit 1
            ;;
    esac
    
    print_section "所有任务完成!"
    print_success "数据生成流水线执行完毕"
}

################################################################################
# 脚本入口
################################################################################

# 切换到工作目录
cd "${BASE_DIR}"

# 执行主流程
main

################################################################################
# 快速使用指南
################################################################################
# 
# 1. 基本用法:
#    bash run_data_pipeline.sh
#    然后根据提示选择要执行的步骤
#
# 2. 测试运行(处理少量数据):
#    修改配置区域的 MAX_EPISODES=5 或 DEBUG_MODE=true
#
# 3. 单独运行某个步骤:
#    # STEP 1: 扩展专家动作 (输入: JSON格式的专家轨迹)
#    python3 expand_expert_actions_official.py \
#        --input eb_alfred_trajectory_augmented_prior_dataset/eb_alfred_trajectory_augmented_prior_dataset.json \
#        --output data/expert_execution_results \
#        --expanded_output data/expanded_data \
#        --model "claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500" \
#        --eval_set base \
#        --max_episodes 5
#
#    # STEP 2: 生成视觉描述 (输入: JSONL格式的专家数据，包含visual_description)
#    python3 generate_visual_descriptions_official.py \
#        --expert-data eb_alfred_trajectory_augmented_prior_dataset/simple_data.jsonl \
#        --input-dir data/expanded_data \
#        --output data/visual_descriptions_output.jsonl \
#        --vlm-model gpt-4o \
#        --max-episodes 5
#
#    # STEP 3: 生成反思数据
#    python3 generate_reflections_official.py \
#        --input data/visual_descriptions_output.jsonl \
#        --output data/reflections_output.jsonl \
#        --model gpt-4o \
#        --max_entries 50
#
# 4. 命令行参数说明:
#
#    expand_expert_actions_official.py:
#      --input: 输入的专家轨迹JSON文件
#      --output: 基础输出目录
#      --expanded_output: 扩展数据输出目录
#      --model: 模型名称过滤器
#      --eval_set: 评估子集(base/common_sense/complex_instruction等)
#      --resolution: 图像分辨率
#      --max_episodes: 最大处理episode数
#      --episode_ids: 指定处理的episode ID (逗号分隔)
#      --generate_expanded: 是否生成扩展数据(True/False)
#      --llm_api_key: LLM API密钥
#      --llm_base_url: LLM API基础URL
#      --llm_model: LLM模型名称
#
#    generate_visual_descriptions_official.py:
#      --expert-data: 专家数据JSONL文件
#      --input-dir: 扩展数据输入目录
#      --output: 输出JSONL文件路径
#      --vlm-model: VLM模型名称
#      --model-type: 模型类型(remote/local)
#      --model-filter: 模型名称过滤器
#      --eval-subset-filter: 评估子集过滤器
#      --max-episodes: 最大处理episode数
#      --no-generate: 跳过VLM描述生成(仅收集元数据)
#
#    generate_reflections_official.py:
#      --input: 输入JSONL文件
#      --output: 输出JSONL文件
#      --model: LLM模型名称
#      --api_key: API密钥
#      --base_url: API基础URL
#      --max_entries: 最大处理条目数
#      --debug: Debug模式(仅处理1条)
#
################################################################################

