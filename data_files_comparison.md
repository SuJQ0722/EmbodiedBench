# 数据文件对比说明

## 两个输入文件的区别

| 特性 | eb_alfred_trajectory_augmented_prior_dataset.json | simple_data.jsonl |
|------|---------------------------------------------------|-------------------|
| **文件格式** | JSON (标准JSON格式) | JSONL (每行一个JSON对象) |
| **文件大小** | ~274,010 行 | ~8,840 行 |
| **用途** | STEP 1: 执行专家轨迹 | STEP 2: 提取视觉描述 |
| **主要内容** | 对话格式数据 (conversations) | 扁平化的步骤数据 |
| **关键字段** | `conversations` (human/gpt对话) | `visual_description` (视觉描述文本) |
| **数据结构** | 嵌套对话结构 | 单层结构 |

## 详细结构对比

### eb_alfred_trajectory_augmented_prior_dataset.json

```json
{
  "conversations": [
    {
      "from": "system",
      "value": "You are an agent..."
    },
    {
      "from": "human", 
      "value": "instruction: Rinse off a ladle..."
    },
    {
      "from": "gpt",
      "value": "[64, 'find a Ladle']"
    }
  ],
  "metadata": {
    "model_name": "claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500",
    "eval_subset": "base",
    "episode_id": "1",
    "step_id": 0
  }
}
```

**为什么STEP1使用这个文件？**
- 包含完整的对话上下文，可以用于环境执行
- 可以从conversations中提取system prompt
- 可以从conversations中提取interaction_history
- 适合用于模拟agent与环境的交互

### simple_data.jsonl

```json
{
  "model_name": "claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500",
  "eval_subset": "base",
  "episode_id": "1",
  "step_id": 0,
  "image_path": "./claude-3-5-sonnet.../episode_1_step_0.png",
  "instruction": "Rinse off a ladle and move it to the table.",
  "visual_description": "The image shows what appears to be a bathroom...",
  "action_id": 64,
  "action": "find a Ladle"
}
```

**为什么STEP2使用这个文件？**
- 直接包含`visual_description`字段，无需重新调用VLM生成
- 结构简单，便于快速查找和提取
- 包含完整的步骤元数据
- 节省API调用成本和时间

## 数据流示意图

```
原始数据源
    │
    ├─→ eb_alfred_trajectory_augmented_prior_dataset.json
    │   (对话格式，用于环境执行)
    │   │
    │   └─→ STEP 1: expand_expert_actions_official.py
    │       ├─ 执行专家动作
    │       ├─ 生成扩展动作
    │       └─ 保存图像和统计
    │           │
    │           └─→ data/expanded_data/
    │
    └─→ simple_data.jsonl
        (包含visual_description，用于状态描述)
        │
        └─→ STEP 2: generate_visual_descriptions_official.py
            ├─ 读取expanded_data/中的图像
            ├─ 从simple_data.jsonl提取expert状态描述
            ├─ 调用VLM生成expanded状态描述
            └─ 输出完整的JSONL
                │
                └─→ data/visual_descriptions_output.jsonl
                    │
                    └─→ STEP 3: generate_reflections_official.py
                        └─ 生成对比性反思推理
                            │
                            └─→ data/reflections_output.jsonl
```

## 关键点总结

### ✅ STEP 1 使用 JSON 文件的原因:
1. 需要conversations格式来执行环境交互
2. 需要提取system prompt和interaction_history
3. 数据格式适合逐步执行动作序列

### ✅ STEP 2 使用 JSONL 文件的原因:
1. 已经包含visual_description，不需要重新生成
2. 可以直接提取current_visual_state和expert_next_state_text
3. 只需为expanded动作调用VLM，节省成本
4. 数据结构简单，查找速度快

### 💡 为什么不全用一个文件？
- **JSON文件**: 适合对话式交互，但提取visual_description需要解析复杂结构
- **JSONL文件**: 适合快速查找和提取字段，但缺少对话上下文

两个文件互补，各自服务于不同的处理阶段！

