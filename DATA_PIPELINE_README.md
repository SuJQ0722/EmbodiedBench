# EmbodiedBench 数据生成流水线说明

## 📁 数据文件说明

项目中有两个重要的数据文件，它们在不同的处理步骤中使用：

### 1. `eb_alfred_trajectory_augmented_prior_dataset.json` (JSON格式)
- **路径**: `eb_alfred_trajectory_augmented_prior_dataset/eb_alfred_trajectory_augmented_prior_dataset.json`
- **用途**: STEP 1 (expand_expert_actions_official.py)
- **格式**: 标准JSON格式，包含对话格式的专家轨迹数据
- **内容**: 
  - `conversations`: 对话列表，包含human和gpt的交互
  - `metadata`: 元数据，包含model_name, eval_subset, episode_id, step_id等
  - 用于在环境中执行专家动作

### 2. `simple_data.jsonl` (JSONL格式)
- **路径**: `eb_alfred_trajectory_augmented_prior_dataset/simple_data.jsonl`
- **用途**: STEP 2 (generate_visual_descriptions_official.py)
- **格式**: 每行一个JSON对象
- **内容**:
  - `model_name`: 模型名称
  - `eval_subset`: 评估子集
  - `episode_id`: Episode ID
  - `step_id`: 步骤ID
  - `image_path`: 图像路径
  - `instruction`: 任务指令
  - `visual_description`: **视觉描述** (关键字段)
  - `action_id`: 动作ID
  - `action`: 动作字符串
- **重要**: 包含`visual_description`字段，用于提取专家状态描述

## 🔄 数据处理流程

```
┌─────────────────────────────────────────────────────────────────┐
│ STEP 1: 执行专家轨迹并生成扩展动作数据                          │
│ expand_expert_actions_official.py                               │
├─────────────────────────────────────────────────────────────────┤
│ 输入: eb_alfred_trajectory_augmented_prior_dataset.json         │
│       (JSON格式，对话数据)                                       │
│                                                                  │
│ 处理:                                                            │
│  1. 在EBAlfEnv环境中执行专家动作                                │
│  2. 保存每步的观察图像 (step_XXX_expert.png)                   │
│  3. 调用LLM选择令人困惑的替代动作                               │
│  4. 在沙盒环境中执行替代动作                                    │
│  5. 保存替代动作的观察图像 (step_XXX_expanded.png)             │
│                                                                  │
│ 输出:                                                            │
│  - data/expert_execution_results/                               │
│  - data/expanded_data/<model>/<eval_set>/episode_X/             │
│    ├── step_000_initial.png                                     │
│    ├── step_001_expert.png                                      │
│    ├── step_001_expanded.png                                    │
│    ├── step_002_expert.png                                      │
│    ├── step_002_expanded.png                                    │
│    └── episode_X_stats.json                                     │
└─────────────────────────────────────────────────────────────────┘
                            ⬇
┌─────────────────────────────────────────────────────────────────┐
│ STEP 2: 为扩展动作生成视觉描述                                  │
│ generate_visual_descriptions_official.py                        │
├─────────────────────────────────────────────────────────────────┤
│ 输入:                                                            │
│  1. simple_data.jsonl (JSONL格式，包含visual_description)       │
│  2. data/expanded_data/ (STEP1的输出)                           │
│                                                                  │
│ 处理:                                                            │
│  1. 从simple_data.jsonl提取当前状态描述                         │
│  2. 从simple_data.jsonl提取专家下一状态描述                     │
│  3. 调用VLM为expanded动作生成视觉描述                          │
│  4. 组合所有信息生成完整JSONL                                   │
│                                                                  │
│ 输出: data/visual_descriptions_output.jsonl                     │
│  每条记录包含:                                                   │
│   - current_visual_state: 当前状态描述                          │
│   - expert_action: 专家动作                                     │
│   - expert_next_state_text: 专家动作后的状态                    │
│   - expand_action_description: 扩展动作                         │
│   - expand_next_state_text: 扩展动作后的状态(VLM生成)           │
└─────────────────────────────────────────────────────────────────┘
                            ⬇
┌─────────────────────────────────────────────────────────────────┐
│ STEP 3: 生成自我反思数据                                        │
│ generate_reflections_official.py                                │
├─────────────────────────────────────────────────────────────────┤
│ 输入: data/visual_descriptions_output.jsonl                     │
│                                                                  │
│ 处理:                                                            │
│  1. 构建对比性提示词                                            │
│  2. 调用LLM生成第一人称反思推理                                 │
│  3. 分析为何选择专家动作而非替代动作                            │
│                                                                  │
│ 输出: data/reflections_output.jsonl                             │
│  在原有字段基础上添加:                                           │
│   - reflection: 对比性反思推理文本                              │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 使用方法

### 方法1: 使用自动化脚本（推荐）

```bash
bash run_data_pipeline.sh
```

然后根据菜单选择:
- `1` - 仅执行STEP 1
- `2` - 仅执行STEP 2
- `3` - 仅执行STEP 3
- `4` - 执行STEP 1 + 2
- `5` - 执行STEP 2 + 3
- `6` - 执行完整流水线

### 方法2: 单独运行各个步骤

#### STEP 1: 扩展专家动作
```bash
python3 expand_expert_actions_official.py \
    --input eb_alfred_trajectory_augmented_prior_dataset/eb_alfred_trajectory_augmented_prior_dataset.json \
    --output data/expert_execution_results \
    --expanded_output data/expanded_data \
    --model "claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500" \
    --eval_set base \
    --max_episodes 5
```

#### STEP 2: 生成视觉描述
```bash
python3 generate_visual_descriptions_official.py \
    --expert-data eb_alfred_trajectory_augmented_prior_dataset/simple_data.jsonl \
    --input-dir data/expanded_data \
    --output data/visual_descriptions_output.jsonl \
    --vlm-model gpt-4o \
    --max-episodes 5
```

#### STEP 3: 生成反思数据
```bash
python3 generate_reflections_official.py \
    --input data/visual_descriptions_output.jsonl \
    --output data/reflections_output.jsonl \
    --model gpt-4o \
    --max_entries 50
```

## ⚙️ 配置说明

在 `run_data_pipeline.sh` 中修改以下配置:

```bash
# 模型配置
MODEL_FILTER="claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500"
EVAL_SET="base"  # 可选: base, common_sense, complex_instruction, 等

# LLM API 配置
LLM_API_KEY="your-api-key"
LLM_BASE_URL="http://your-api-url/v1"
LLM_MODEL="gpt-4o"

# 处理限制
MAX_EPISODES=""  # 留空处理所有，或设置数字如 "5"
DEBUG_MODE=false  # 设置为 true 仅处理少量数据测试
```

## 📊 输出结构

```
data/
├── expert_execution_results/
│   └── <model_name>/
│       └── <eval_subset>/
│           └── episode_X/
│               └── episode_X_stats.json
├── expanded_data/
│   └── <model_name>/
│       └── <eval_subset>/
│           └── episode_X/
│               ├── step_000_initial.png
│               ├── step_001_expert.png
│               ├── step_001_expanded.png
│               └── episode_X_stats.json
├── visual_descriptions_output.jsonl
└── reflections_output.jsonl
```

## 🔍 常见问题

### Q: 为什么STEP1和STEP2使用不同的输入文件？
A: 
- STEP1需要对话格式的数据来在环境中执行动作
- STEP2需要包含visual_description的数据来提取状态描述，避免重复调用VLM

### Q: 可以只运行某一个步骤吗？
A: 可以！使用脚本选择对应的选项，或直接运行对应的Python脚本。

### Q: 如何测试流程？
A: 在脚本中设置 `MAX_EPISODES=1` 或 `DEBUG_MODE=true` 只处理少量数据。

### Q: Token消耗如何？
A: 每个步骤都会显示token使用统计。STEP1和STEP2会调用VLM，STEP3会调用LLM生成反思。

## 📝 注意事项

1. **确保路径正确**: STEP1使用`.json`文件，STEP2使用`.jsonl`文件
2. **按顺序执行**: STEP2依赖STEP1的输出，STEP3依赖STEP2的输出
3. **API配置**: 确保LLM_API_KEY和LLM_BASE_URL正确设置
4. **磁盘空间**: 图像文件会占用较大空间，确保有足够的磁盘空间

## 📧 联系与支持

如有问题，请参考 [EmbodiedBench GitHub](https://github.com/SuJQ0722/EmbodiedBench)

