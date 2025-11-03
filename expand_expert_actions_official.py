#!/usr/bin/env python3
"""
Execute expert actions from trajectory dataset (JSON format) and save image results.

Official v2: Based on expand_expert_actions.py with per-model/per-subset summaries fixed and
all recent improvements (semantic Top-K candidate restriction, sandbox execution for
confusing actions, emoji debug, and token usage summaries).
"""

import os
import json
import argparse
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import base64
from io import BytesIO

from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv

# Import for LLM API calls

from openai import OpenAI


def extract_action_from_conversation(conversations):
    """
    Extract action from conversation format.
    
    Args:
        conversations: List of conversation turns
        
    Returns:
        tuple: (action_id, action_string) or (None, None) if not found
    """
    # The action is in the last gpt response, format: [action_id, 'action_string']
    for conv in reversed(conversations):
        if conv['from'] == 'gpt':
            response = conv['value'].strip()
            try:
                # Parse as Python list: [action_id, 'action_string']
                import ast
                action_data = ast.literal_eval(response)
                if isinstance(action_data, list) and len(action_data) == 2:
                    return action_data[0], action_data[1]
            except (ValueError, SyntaxError):
                pass
    
    return None, None


def extract_instruction_from_conversation(conversations):
    """
    Extract task instruction from conversation.
    
    Args:
        conversations: List of conversation turns
        
    Returns:
        str: Task instruction
    """
    for conv in conversations:
        if conv['from'] == 'human':
            # Extract instruction from human message
            # Format: "instruction: <task description>"
            value = conv['value']
            for line in value.split('\n'):
                line = line.strip()
                if line.startswith('instruction:'):
                    return line.split(':', 1)[1].strip()
    return "Unknown task"


def load_expert_trajectories(json_path, eval_set_filter=None, model_filter=None):
    """
    Load expert trajectories from JSON/JSONL file and extract unique actions per episode.
    
    Args:
        json_path: Path to the JSON/JSONL file containing expert trajectories
        eval_set_filter: Only load episodes from this eval_subset. If None, load all subsets (default: None)
        model_filter: Only load episodes from this model. If None, load all models (default: None)
        
    Returns:
        dict: Dictionary mapping episode_key to list of trajectory steps
              episode_key format: "model_name/eval_subset/epN"
    """
    print(f"Loading data from {json_path}...")
    
    # Check if file is JSONL or JSON based on extension or content
    if json_path.endswith('.jsonl'):
        # JSONL format: one JSON object per line
        data = []
        with open(json_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    else:
        # Try to load as regular JSON first
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            # If failed, try JSONL format
            print("Failed to parse as JSON, trying JSONL format...")
            data = []
            with open(json_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
    
    print(f"Loaded {len(data)} conversation samples")
    if eval_set_filter:
        print(f"Filtering by eval_subset: {eval_set_filter}")
    if model_filter:
        print(f"Filtering by model: {model_filter}")
    if not eval_set_filter and not model_filter:
        print("Loading all models and eval_subsets")
    
    # Group by model_name + eval_subset + episode_id + step_id, taking only one sample per step
    episodes = defaultdict(dict)
    
    for item in data:
        metadata = item['metadata']
        model_name = metadata.get('model_name', 'unknown_model')
        eval_subset = metadata.get('eval_subset', 'unknown')
        episode_id = metadata['episode_id']
        step_id = metadata['step_id']
        
        # Filter by eval_subset if specified
        if eval_set_filter and eval_subset != eval_set_filter:
            continue
        
        # Filter by model if specified
        if model_filter and model_name != model_filter:
            continue
        
        # Use model_name/eval_subset/episode_id as key to keep episodes separate
        episode_key = f"{model_name}/{eval_subset}/ep{episode_id}"
        
        # Only keep the first sample for each (episode_key, step_id) pair
        if step_id not in episodes[episode_key]:
            action_id, action_str = extract_action_from_conversation(item['conversations'])
            instruction = extract_instruction_from_conversation(item['conversations'])
            
            if action_str:
                episodes[episode_key][step_id] = {
                    'model_name': model_name,
                    'episode_id': episode_id,
                    'step_id': step_id,
                    'action_id': action_id,
                    'action': action_str,
                    'instruction': instruction,
                    'eval_subset': eval_subset,
                    'metadata': metadata
                }
    
    # Convert to sorted lists
    trajectories = {}
    for episode_key, steps_dict in episodes.items():
        trajectories[episode_key] = [
            steps_dict[step_id] 
            for step_id in sorted(steps_dict.keys())
        ]
    
    # Count by model and eval_subset
    model_subset_counts = defaultdict(lambda: defaultdict(int))
    for episode_key in trajectories.keys():
        parts = episode_key.split('/')
        if len(parts) >= 2:
            model_name = parts[0]
            eval_subset = parts[1]
            model_subset_counts[model_name][eval_subset] += 1
    
    print(f"\nExtracted {len(trajectories)} unique episodes:")
    total_by_model = defaultdict(int)
    for model_name, subsets in sorted(model_subset_counts.items()):
        total_episodes = sum(subsets.values())
        total_by_model[model_name] = total_episodes
        print(f"  Model: {model_name} ({total_episodes} episodes)")
        for subset, count in sorted(subsets.items()):
            print(f"    - {subset}: {count} episodes")
    
    # Print some examples
    print("\nExample episodes:")
    for episode_key in sorted(trajectories.keys())[:3]:
        traj = trajectories[episode_key]
        print(f"  {episode_key}: {len(traj)} steps - {traj[0]['instruction'][:50]}...")
    
    return trajectories


def find_action_id_by_string(env, action_str):
    """
    Find the action ID for a given action string in the current environment.
    
    Args:
        env: EBAlfEnv environment instance
        action_str: Action string to find
        
    Returns:
        int: Action ID if found, -1 otherwise
    """
    try:
        if action_str in env.language_skill_set:
            return env.language_skill_set.index(action_str)
    except (ValueError, AttributeError):
        pass
    return -1


def image_to_base64(image):
    """Convert PIL Image to base64 string."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def _rank_actions_by_similarity(query, actions, top_k=10):
    """Rank actions by semantic/lexical similarity to a query text.

    Tries TF-IDF cosine similarity first (if scikit-learn is available),
    falls back to a lightweight token-overlap heuristic otherwise.

    Returns a list of action strings, sorted by similarity desc, truncated to top_k.
    """
    # Defensive programming
    if not actions:
        return []

    # Prefer TF-IDF cosine similarity if available
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

        corpus = list(actions) + [query]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words='english')
        X = vectorizer.fit_transform(corpus)
        acts_mat = X[:-1]
        query_vec = X[-1]
        sims = cosine_similarity(acts_mat, query_vec).reshape(-1)
        ranked = sorted(zip(actions, sims), key=lambda x: x[1], reverse=True)
        return [a for a, _ in ranked[:top_k]]
    except Exception:
        # Lightweight fallback: token overlap + simple verb-category bonus
        verbs = [
            'find', 'open', 'close', 'pick up', 'put down', 'drop',
            'turn on', 'turn off', 'slice', 'heat', 'cool', 'clean', 'toggle'
        ]

        q = (query or '').lower()
        q_tokens = set(q.replace("/", " ").replace("_", " ").split())
        q_has = {v: (v in q) for v in verbs}

        def score(action: str) -> float:
            s = (action or '').lower()
            s_tokens = set(s.replace("/", " ").replace("_", " ").split())
            # Jaccard similarity on tokens
            inter = len(q_tokens & s_tokens)
            union = len(q_tokens | s_tokens) or 1
            jacc = inter / union

            # Substring bonus
            sub = 1.0 if s in q or q in s else 0.0

            # Verb/category alignment bonus
            vb_bonus = 0.0
            for v in verbs:
                if q_has.get(v) and v in s:
                    vb_bonus += 1.0
            return jacc + 0.2 * sub + 0.15 * vb_bonus

        ranked = sorted(((a, score(a)) for a in actions), key=lambda x: x[1], reverse=True)
        return [a for a, _ in ranked[:top_k]]


def _select_candidate_actions(available_actions, expert_action, instruction, interaction_history=None, top_k=10):
    """Select a deterministic Top-K candidate action subset by similarity.

    - Builds a query from instruction + expert_action + interaction_history
    - Ranks actions by semantic/lexical similarity
    - Excludes the expert_action from the candidate set
    """
    # Build query text
    parts = [instruction or '', expert_action or '']
    if interaction_history:
        # Keep interaction history short to avoid overweighting
        parts.append(str(interaction_history).replace('\n', ' ')[:2000])
    query = ' '.join(p for p in parts if p)

    # Pool = all available actions except the expert action
    pool = [a for a in (available_actions or []) if a != expert_action]
    if not pool:
        return []

    ranked = _rank_actions_by_similarity(query, pool, top_k=top_k)

    # If fewer than top_k found (e.g., fallback path), pad deterministically from the pool order
    if len(ranked) < min(top_k, len(pool)):
        for a in pool:
            if a not in ranked:
                ranked.append(a)
                if len(ranked) >= top_k:
                    break
    return ranked[:top_k]


def select_confusing_action(current_image, available_actions, expert_action, instruction, 
                           api_key=None, model="gpt-4o", base_url=None, interaction_history=None, system_prompt=None,
                           max_retries=5):
    """
    Call LLM to select a confusing/misleading action that is different from expert action.
    
    Args:
        current_image: PIL Image of current observation
        available_actions: List of available action strings
        expert_action: The expert's chosen action
        instruction: Task instruction
        api_key: OpenAI API key (optional, can use env variable)
        model: OpenAI model name (default: gpt-4o)
        base_url: OpenAI API base URL (optional)
        interaction_history: List of previous (action, feedback) tuples
        system_prompt: System prompt with action rules and available actions
        max_retries: Maximum number of retries if invalid action is selected
    
    Returns:
        tuple: (selected_action, token_usage) where token_usage is a dict with prompt_tokens, completion_tokens, total_tokens
               Returns (None, None) if failed after all retries
    """
    try:
        if base_url:
            client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            client = OpenAI(api_key=api_key) if api_key else OpenAI()
        
        # Convert image to base64
        img_base64 = image_to_base64(current_image)
        
        # Use interaction_history directly (it's already a formatted string from the data)
        history_str = interaction_history if interaction_history else "[]"
        
        # Accumulated token usage
        total_token_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }
        
        # Keep track of conversation history for retries
        messages = []
        selected_action = None
        
        for attempt in range(max_retries):
            if attempt == 0:
                # First attempt
                prompt = f"""{system_prompt}

## Current Task
Instruction: {instruction}

## Interaction History
{history_str}

## Expert's Chosen Action
{expert_action}

## Your Task
Select a MISLEADING/CONFUSING action that:
1. Is DIFFERENT from the expert action
2. Looks plausible given the current state and task
3. Could reasonably be confused with a correct action
4. Follows the action validity rules but is suboptimal or wrong for the task
5. Would be a common mistake an AI model might make

**IMPORTANT**: You MUST choose ONLY from the CANDIDATE action list provided above (with their IDs). Do NOT create new actions.

Consider the interaction history and current observation to select an action that seems reasonable but would lead the agent away from completing the task efficiently.

**Output Format Examples:**
- [64, 'find a Ladle']
- [109, 'pick up the Ladle']
- [79, 'find a Sink']
- [18, 'find a DiningTable']
- [145, 'open the Cabinet']
- [133, 'put down the object in hand']
- [155, 'turn on the Faucet']

Respond with ONLY ONE action in the format [action_id, 'action_name'], exactly as shown above. Nothing else."""
                
                messages = [{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{img_base64}"
                            }
                        }
                    ]
                }]
            else:
                # Retry with error feedback
                print(f"    Retry attempt {attempt + 1}/{max_retries}")
                
                # Show the fixed candidate action set (no random sampling)
                action_samples = list(available_actions)
                actions_sample_str = "\n".join([f"- {action}" for action in action_samples])
                
                error_message = f"""ERROR: Your previous response "{selected_action}" is INVALID.

Reason: You did NOT select a valid action from the CANDIDATE action list provided above in the system prompt.

You MUST:
1. Choose ONLY from the actions listed in the CANDIDATE action section above
2. Use the EXACT format: [action_id, 'action_name']
3. Make sure the action_id matches EXACTLY the ID shown for that action
4. Make sure the action_name matches EXACTLY what's listed in the candidate section

**Valid Format Examples:**
- [64, 'find a Ladle']
- [109, 'pick up the Ladle']
- [79, 'find a Sink']
- [18, 'find a DiningTable']
- [145, 'open the Cabinet']
- [133, 'put down the object in hand']
- [155, 'turn on the Faucet']

**Candidate Actions:**
{actions_sample_str}

Please select again. Respond with ONLY ONE action in this exact format, nothing else."""
                
                messages.append({
                    "role": "assistant",
                    "content": selected_action
                })
                messages.append({
                    "role": "user",
                    "content": error_message
                })
            
            response = client.chat.completions.create(
                model=model,
                max_tokens=100,
                messages=messages
            )
            
            selected_action = response.choices[0].message.content.strip()
            
            # Accumulate token usage
            if response.usage:
                total_token_usage['prompt_tokens'] += response.usage.prompt_tokens
                total_token_usage['completion_tokens'] += response.usage.completion_tokens
                total_token_usage['total_tokens'] += response.usage.total_tokens
            
            # Debug: print what LLM returned
            print(f"    LLM returned: {selected_action}")
            if attempt == 0:
                print(f"    Expert action: {expert_action}")
                print(f"    Available actions count: {len(available_actions)}")
                if len(available_actions) > 0:
                    print(f"    Sample available actions: {available_actions[:3]}")
            
            # Parse the LLM response if it's in [action_id, 'action_name'] format
            import re
            action_to_validate = selected_action
            match = re.search(r'\[\s*\d+\s*,\s*[\'\"]([^\'\"]+)[\'\"]\s*\]', selected_action)
            if match:
                action_to_validate = match.group(1)
                print(f"    🧩 Extracted action name: {action_to_validate}")
            
            # Validate the selected action
            if action_to_validate in available_actions and action_to_validate != expert_action:
                print(f"    ✅ Valid action selected after {attempt + 1} attempt(s)")
                return action_to_validate, total_token_usage
            
            # Try fuzzy match
            for action in available_actions:
                if action != expert_action and (action.lower() in action_to_validate.lower() or action_to_validate.lower() in action.lower()):
                    print(f"    🔎 Fuzzy matched to: {action}")
                    print(f"    ✅ Valid action selected after {attempt + 1} attempt(s)")
                    return action, total_token_usage

            # No valid match this attempt
            print(f"    ⚠️ No match found for: {action_to_validate}")

        # Fallback: If all retries failed, select action based on rules
        print(f"    ❌ Failed to select valid action after {max_retries} attempts")
        print("    🧭 Using fallback rule-based selection...")
        
        fallback_action = None
        import random
        
        # Strategy 1: Try to find similar action type but different target
        expert_lower = expert_action.lower()
        if 'find' in expert_lower:
            # Find another "find" action
            find_actions = [a for a in available_actions if 'find' in a.lower() and a != expert_action]
            if find_actions:
                fallback_action = random.choice(find_actions)
        elif 'pick up' in expert_lower:
            # Find another "pick up" action
            pickup_actions = [a for a in available_actions if 'pick up' in a.lower() and a != expert_action]
            if pickup_actions:
                fallback_action = random.choice(pickup_actions)
        elif 'put down' in expert_lower or 'drop' in expert_lower:
            # Find "put down" or "drop" actions
            put_actions = [a for a in available_actions if ('put down' in a.lower() or 'drop' in a.lower()) and a != expert_action]
            if put_actions:
                fallback_action = random.choice(put_actions)
        elif 'open' in expert_lower:
            # Find another "open" action
            open_actions = [a for a in available_actions if 'open' in a.lower() and a != expert_action]
            if open_actions:
                fallback_action = random.choice(open_actions)
        elif 'close' in expert_lower:
            # Find another "close" action
            close_actions = [a for a in available_actions if 'close' in a.lower() and a != expert_action]
            if close_actions:
                fallback_action = random.choice(close_actions)
        elif 'turn on' in expert_lower:
            # Find another "turn on" action
            turnon_actions = [a for a in available_actions if 'turn on' in a.lower() and a != expert_action]
            if turnon_actions:
                fallback_action = random.choice(turnon_actions)
        elif 'turn off' in expert_lower:
            # Find another "turn off" action
            turnoff_actions = [a for a in available_actions if 'turn off' in a.lower() and a != expert_action]
            if turnoff_actions:
                fallback_action = random.choice(turnoff_actions)
        elif 'slice' in expert_lower:
            # Find another "slice" action
            slice_actions = [a for a in available_actions if 'slice' in a.lower() and a != expert_action]
            if slice_actions:
                fallback_action = random.choice(slice_actions)
        
        # Strategy 2: If still no match, pick any action that's different from expert
        if not fallback_action:
            different_actions = [a for a in available_actions if a != expert_action]
            if different_actions:
                fallback_action = random.choice(different_actions)
        
        if fallback_action:
            print(f"    🧭 Fallback selected: {fallback_action}")
            return fallback_action, total_token_usage
        
        return None, total_token_usage
        
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return None, None


def execute_expert_trajectory(env, trajectory, output_dir, episode_id, model_name=None, eval_subset=None, 
                             generate_expanded=True, llm_api_key=None, llm_model="gpt-4o",
                             expanded_output_dir=None, llm_base_url=None):
    """
    Execute a single expert trajectory in the environment and save images.
    
    Args:
        env: EBAlfEnv environment instance
        trajectory: List of trajectory steps for one episode
        output_dir: Base directory to save images
        episode_id: ID of the current episode
        model_name: Model name from metadata (optional, for organizing output)
        eval_subset: Eval subset from metadata (optional, for organizing output)
        generate_expanded: If True, generate expanded data with confusing actions
        llm_api_key: API key for LLM (optional)
        llm_model: LLM model name (default: gpt-4o)
        expanded_output_dir: Base directory for expanded data (if None, uses output_dir)
        llm_base_url: OpenAI API base URL (optional)
        
    Returns:
        dict: Episode execution statistics
    """
    # Get model_name and eval_subset from trajectory metadata if not provided
    if model_name is None:
        model_name = trajectory[0].get('metadata', {}).get('model_name', 'unknown_model')
    if eval_subset is None:
        eval_subset = trajectory[0].get('metadata', {}).get('eval_subset', 'unknown_subset')
    
    # Create output directory structure
    if generate_expanded and expanded_output_dir:
        # Use separate directory for expanded data
        model_dir = os.path.join(expanded_output_dir, model_name)
        subset_dir = os.path.join(model_dir, eval_subset)
        os.makedirs(subset_dir, exist_ok=True)
        episode_output_dir = os.path.join(subset_dir, f"episode_{episode_id}")
        os.makedirs(episode_output_dir, exist_ok=True)
    else:
        # Original structure: output_dir/model_name/eval_subset/episode_X
        model_dir = os.path.join(output_dir, model_name)
        subset_dir = os.path.join(model_dir, eval_subset)
        os.makedirs(subset_dir, exist_ok=True)
        episode_output_dir = os.path.join(subset_dir, f"episode_{episode_id}")
        os.makedirs(episode_output_dir, exist_ok=True)
    
    # Get instruction from first step
    instruction = trajectory[0]['instruction']
    
    # Extract system prompt from conversations if available
    system_prompt = None
    if 'conversations' in trajectory[0]:
        for conv in trajectory[0]['conversations']:
            if conv.get('from') == 'system':
                system_prompt = conv.get('value', '')
                break
    
    stats = {
        'model_name': model_name,
        'eval_subset': eval_subset,
        'episode_id': episode_id,
        'instruction': instruction,
        'total_steps': len(trajectory),
        'successful_steps': 0,
        'failed_steps': 0,
        'actions': [],
        'token_usage': {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        } if generate_expanded else None
    }
    
    print(f"\nModel: {model_name} | Eval: {eval_subset}")
    print(f"Episode {episode_id}: {instruction}")
    print(f"Total steps: {len(trajectory)}")
    
    # Reset environment - this will increment _current_episode_num
    obs = env.reset()
    
    # Save initial observation
    initial_img = Image.fromarray(obs['head_rgb'])
    initial_img_path = os.path.join(episode_output_dir, "step_000_initial.png")
    initial_img.save(initial_img_path)
    print(f"Saved initial image: {initial_img_path}")
    
    # Execute each action in the trajectory
    for step_idx, step_data in enumerate(trajectory):
        action_str = step_data['action']
        step_id = step_data['step_id']
        original_action_id = step_data.get('action_id', -1)
        
        # Find the current action ID for this action string
        current_action_id = find_action_id_by_string(env, action_str)
        
        if current_action_id == -1:
            print(f"  Step {step_id}: {action_str} - Action not found in current action space")
        else:
            print(f"  Step {step_id}: {action_str} (original_id: {original_action_id}, current_id: {current_action_id})")
        
        # Prepare alt_actions list for this step
        alt_actions = []
        
        # Generate expanded data if requested
        if generate_expanded:
            try:
                current_img = Image.fromarray(obs['head_rgb'])
                available_actions = env.language_skill_set if hasattr(env, 'language_skill_set') else []
                
                # Extract interaction history from conversations
                interaction_history_str = None
                if 'conversations' in step_data:
                    for conv in step_data['conversations']:
                        if conv.get('from') == 'human':
                            human_value = conv.get('value', '')
                            # Extract interaction_history from the human message
                            import re
                            match = re.search(r'interaction_history:\s*(\[.*?\])\s*\n', human_value, re.DOTALL)
                            if match:
                                interaction_history_str = match.group(1)
                            break
                
                if available_actions:
                    # Build a deterministic Top-K candidate set by similarity (no randomness)
                    candidate_actions = _select_candidate_actions(
                        available_actions,
                        expert_action=action_str,
                        instruction=instruction,
                        interaction_history=interaction_history_str,
                        top_k=10,
                    )

                    # Robust fallback: if empty, use first 10 actions excluding the expert action
                    if not candidate_actions:
                        candidate_actions = [a for a in available_actions if a != action_str][:10]

                    # Build ID mapping from global action space for prompt clarity
                    try:
                        id_map = {a: env.language_skill_set.index(a) for a in candidate_actions}
                    except Exception:
                        id_map = {a: -1 for a in candidate_actions}

                    candidate_lines = "\n".join(
                        f"- [{id_map[a]}, '{a}']" if id_map[a] >= 0 else f"- ['{a}']" for a in candidate_actions
                    )

                    filtered_system_prompt = f"""
{system_prompt or ''}

## Candidate Actions (Restricted Set for This Step)
You MUST choose exactly ONE action from the following candidate list. Use the exact [id, 'name'] format.

{candidate_lines}
""".strip()

                    print("    Calling LLM to select confusing action...")
                    confusing_action, token_usage = select_confusing_action(
                        current_img,
                        candidate_actions,  # restrict decision space to Top-K
                        action_str,
                        instruction,
                        llm_api_key,
                        llm_model,
                        llm_base_url,
                        interaction_history_str,
                        filtered_system_prompt,
                    )
                    
                    # Accumulate token usage
                    if token_usage and stats['token_usage']:
                        stats['token_usage']['prompt_tokens'] += token_usage['prompt_tokens']
                        stats['token_usage']['completion_tokens'] += token_usage['completion_tokens']
                        stats['token_usage']['total_tokens'] += token_usage['total_tokens']
                        print(f"    Token usage: {token_usage['total_tokens']} (prompt: {token_usage['prompt_tokens']}, completion: {token_usage['completion_tokens']})")
                    
                    if confusing_action and confusing_action != action_str:
                        print(f"    🎯 LLM selected confusing action: {confusing_action}")
                        
                        # Execute confusing action in a sandbox env (one-step branch), keep main env untouched
                        try:
                            # Derive resolution from current frame
                            frame_w = current_img.width
                            # Map episode_id (1-based) to 0-based index for EBAlfEnv
                            target_index = int(episode_id) - 1 if str(episode_id).isdigit() else None
                            if target_index is None:
                                raise RuntimeError("Cannot determine episode index for sandbox execution")

                            exp_name_sbx = f"sandbox/{model_name}/{eval_subset}"
                            sbx_env = EBAlfEnv(
                                eval_set=eval_subset,
                                down_sample_ratio=1.0,
                                exp_name=exp_name_sbx,
                                selected_indexes=[target_index],
                                detection_box=False,
                                resolution=frame_w
                            )

                            # Align to current step by replaying expert actions up to (but not including) this step
                            sbx_obs = sbx_env.reset()
                            for prev_idx in range(step_idx):
                                prev_action = trajectory[prev_idx]['action']
                                sbx_obs, _, _, _ = sbx_env.step(prev_action)

                            # Execute confusing action in sandbox (single step)
                            obs_exp, reward_exp, done_exp, info_exp = sbx_env.step(confusing_action)
                            
                            # Save expanded action result (sandbox frame)
                            expanded_img = Image.fromarray(obs_exp['head_rgb'])
                            expanded_img_path = os.path.join(episode_output_dir, f"step_{step_id+1:03d}_expanded.png")
                            expanded_img.save(expanded_img_path)
                            
                            alt_action_info = {
                                'action': confusing_action,
                                'image_path': expanded_img_path,
                                'success': info_exp.get('last_action_success', 0),
                                'reward': reward_exp,
                                'done': done_exp,
                                'task_success': info_exp.get('task_success', 0),
                                'task_progress': info_exp.get('task_progress', 0)
                            }
                            alt_actions.append(alt_action_info)

                            # Update replacement metrics
                            stats['alt_select_success_steps'] = stats.get('alt_select_success_steps', 0) + 1
                            if info_exp.get('last_action_success', 0):
                                stats['alt_exec_success_steps'] = stats.get('alt_exec_success_steps', 0) + 1
                            success_emoji = "✅" if info_exp.get('last_action_success', 0) else "❌"
                            print(f"    {success_emoji} Confusing action executed (sandbox): success={info_exp.get('last_action_success', 0)}, reward={reward_exp:.2f}")

                            # Close sandbox
                            sbx_env.close()
                            
                        except Exception as e:
                            print(f"    ❌ Error executing confusing action (sandbox): {e}")
                            try:
                                sbx_env.close()
                            except Exception:
                                pass
                    else:
                        if confusing_action == action_str:
                            print("    LLM selected same action as expert, skipping")
                        else:
                            print("    LLM failed to select valid action")
            except Exception as e:
                print(f"    Warning: Failed to generate expanded data: {e}")
        
        try:
            # Execute expert action using the string directly to be safe
            obs, reward, done, info = env.step(action_str)
            
            # Save observation image with _expert suffix if expanded data is generated
            if generate_expanded:
                img_filename = f"step_{step_id+1:03d}_expert.png"
            else:
                img_filename = f"step_{step_id+1:03d}.png"
            
            img = Image.fromarray(obs['head_rgb'])
            img_path = os.path.join(episode_output_dir, img_filename)
            img.save(img_path)
            
            # Record action result
            action_result = {
                'step_id': step_id,
                'action': action_str,
                'original_action_id': original_action_id,
                'current_action_id': current_action_id,
                'success': info.get('last_action_success', 0),
                'reward': reward,
                'done': done,
                'task_success': info.get('task_success', 0),
                'task_progress': info.get('task_progress', 0),
                'image_path': img_path
            }
            
            # Add alt_actions if any were generated
            if alt_actions:
                action_result['alt_actions'] = alt_actions
            
            stats['actions'].append(action_result)
            
            if info.get('last_action_success', 0):
                stats['successful_steps'] += 1
                print(f"    ✓ Success (reward: {reward:.2f}, task_progress: {info.get('task_progress', 0):.2f})")
            else:
                stats['failed_steps'] += 1
                print(f"    ✗ Failed (reward: {reward:.2f})")
            
            if done:
                print(f"    🏁 Episode completed at step {step_id}, task_success: {info.get('task_success', 0)}")
                break
                
        except Exception as e:
            print(f"    ✗ Error executing action: {e}")
            stats['failed_steps'] += 1
            stats['actions'].append({
                'step_id': step_id,
                'action': action_str,
                'original_action_id': original_action_id,
                'current_action_id': current_action_id,
                'success': 0,
                'error': str(e)
            })
    
    # Save episode statistics
    stats_path = os.path.join(episode_output_dir, f"episode_{episode_id}_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(
        f"Episode {episode_id} completed: "
        f"expert_success={stats['successful_steps']}/{stats['total_steps']}, "
        f"alt_select_success={stats.get('alt_select_success_steps', 0)}, "
        f"alt_exec_success={stats.get('alt_exec_success_steps', 0)}"
    )
    
    # Count expanded actions and show token usage
    if generate_expanded:
        total_alt_actions = sum(1 for action in stats['actions'] if 'alt_actions' in action and action['alt_actions'])
        if total_alt_actions > 0:
            print(f"Generated {total_alt_actions} alternative actions")
        if stats['token_usage'] and stats['token_usage']['total_tokens'] > 0:
            print(f"Total tokens used: {stats['token_usage']['total_tokens']} (prompt: {stats['token_usage']['prompt_tokens']}, completion: {stats['token_usage']['completion_tokens']})")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Execute expert actions from JSON file and save image results')
    parser.add_argument(
        '--input',
        type=str,
        default='/home/ubuntu/DATA2/sujiaqi/EmbodiedBench/data/expert_execution_results/eb_alfred_trajectory_augmented_prior_dataset.json',
        help='Path to input JSON/JSONL file with expert trajectories'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/home/ubuntu/DATA2/sujiaqi/EmbodiedBench/data/expert_execution_results',
        help='Output directory for execution results'
    )
    parser.add_argument(
        '--eval_set',
        type=str,
        default=None,
        help='Evaluation set to use (default: None = all eval_subsets). Options: base, common_sense, complex_instruction, spatial, visual_appearance, long_horizon, or None for all'
    )
    parser.add_argument(
        '--model',
        type=str,
        default="claude-3-5-sonnet-20241022_vlm_subset_10shots_imgsize500",
        help='Model name to filter (default: None = all models)'
    )
    parser.add_argument(
        '--resolution',
        type=int,
        default=500,
        help='Image resolution'
    )
    parser.add_argument(
        '--max_episodes',
        type=int,
        default=None,
        help='Maximum number of episodes to execute (None = all)'
    )
    parser.add_argument(
        '--episode_ids',
        type=str,
        default=None,
        help='Comma-separated list of specific episode IDs to execute'
    )
    parser.add_argument(
        '--generate_expanded',
        type=bool,
        default=True,
        help='Generate expanded dataset with LLM-selected misleading/confusing actions'
    )
    parser.add_argument(
        '--llm_api_key',
        type=str,
        default="sk-lNAfLdE1AMKr6AV6a3qaNZ86BIPdEUKdyZ26VogskVpeCDjn",
        help='OpenAI API key for LLM calls'
    )
    parser.add_argument(
        '--llm_base_url',
        type=str,
        default="http://47.254.87.71:3000/v1",
        help='OpenAI API base URL'
    )
    parser.add_argument(
        '--llm_model',
        type=str,
        default='gpt-4o',
        help='OpenAI model name for action selection (default: gpt-4o, alternatives: gpt-4o-mini, gpt-4-turbo)'
    )
    parser.add_argument(
        '--expanded_output',
        type=str,
        default=None,
        help='Output directory for expanded data (default: uses same as --output with expanded_data/ prefix)'
    )
    
    args = parser.parse_args()
    
    # Set default expanded output directory
    if args.generate_expanded and args.expanded_output is None:
        # Default: data/expanded_data/
        base_dir = os.path.dirname(args.output) if os.path.dirname(args.output) else '.'
        args.expanded_output = os.path.join(base_dir, 'expanded_data')
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load expert trajectories
    print(f"Loading expert trajectories from: {args.input}")
    trajectories = load_expert_trajectories(
        args.input, 
        eval_set_filter=args.eval_set,
        model_filter=args.model
    )
    print(f"Loaded {len(trajectories)} episodes")
    
    # Filter episodes if specified
    if args.episode_ids:
        # episode_ids can be like "model/subset/ep1" or "subset/ep1" or just "1"
        episode_ids_input = [eid.strip() for eid in args.episode_ids.split(',')]
        filtered_trajectories = {}
        for eid in episode_ids_input:
            # Try to match with full key (e.g., "model_name/base/ep1")
            if eid in trajectories:
                filtered_trajectories[eid] = trajectories[eid]
            else:
                # Try to match by partial key or episode number
                for key in trajectories:
                    # Match by full key
                    if key == eid:
                        filtered_trajectories[key] = trajectories[key]
                    # Match by "subset/epN" or ending with "/epN"
                    elif key.endswith(f"/{eid}") or key.endswith(f"/ep{eid}"):
                        filtered_trajectories[key] = trajectories[key]
        trajectories = filtered_trajectories
        print(f"Filtered to {len(trajectories)} specified episodes")
    elif args.max_episodes:
        episode_ids = sorted(trajectories.keys())[:args.max_episodes]
        trajectories = {eid: trajectories[eid] for eid in episode_ids}
        print(f"Limited to first {len(trajectories)} episodes")
    
    # Sort episode IDs
    episode_ids = sorted(trajectories.keys())
    
    # Group episodes by (model_name, eval_subset) to initialize environments
    # Key: (model_name, eval_subset), Value: list of (episode_key, episode_id_num)
    episodes_by_model_subset = defaultdict(list)
    for episode_key in episode_ids:
        trajectory = trajectories[episode_key]
        model_name = trajectory[0]['model_name']
        eval_subset = trajectory[0]['eval_subset']
        episode_id_num = trajectory[0]['episode_id']
        episodes_by_model_subset[(model_name, eval_subset)].append((episode_key, episode_id_num))
    
    # Execute trajectories grouped by (model_name, eval_subset)
    all_stats = []
    
    print(f"\nExecuting {len(episode_ids)} episodes across {len(episodes_by_model_subset)} (model, eval_subset) combinations...")
    
    for (model_name, eval_subset), episode_list in sorted(episodes_by_model_subset.items()):
        print(f"\n{'='*80}")
        print(f"Processing Model: {model_name} | Eval Subset: {eval_subset}")
        print(f"{'='*80}")
        
        # Get episode indices for this subset (1-indexed in data, 0-indexed for env)
        episode_nums = sorted(set(ep_num for _, ep_num in episode_list))
        selected_indexes = [int(ep_num) - 1 for ep_num in episode_nums if str(ep_num).isdigit()]
        
        # Initialize environment for this eval_subset
        exp_name = f"expert_execution/{model_name}/{eval_subset}"
        env = EBAlfEnv(
            eval_set=eval_subset,
            down_sample_ratio=1.0,
            exp_name=exp_name,
            selected_indexes=selected_indexes if selected_indexes else [],
            detection_box=False,
            resolution=args.resolution
        )
        
        print(f"Environment initialized with {env.number_of_episodes} episodes for '{model_name}/{eval_subset}'")
        
        # Execute episodes in this (model, subset) combination
        subset_episode_keys = [ep_key for ep_key, _ in episode_list]
        for episode_key in tqdm(subset_episode_keys, desc=f"{model_name}/{eval_subset}"):
            trajectory = trajectories[episode_key]
            episode_id_num = trajectory[0]['episode_id']
            
            # Check if we've exceeded the available episodes
            if env._current_episode_num >= env.number_of_episodes:
                print(f"\nReached end of available episodes for '{model_name}/{eval_subset}'")
                break
            
            try:
                stats = execute_expert_trajectory(
                    env, 
                    trajectory, 
                    args.output, 
                    episode_id_num,
                    generate_expanded=args.generate_expanded,
                    llm_api_key=args.llm_api_key,
                    llm_model=args.llm_model,
                    expanded_output_dir=args.expanded_output if args.generate_expanded else None,
                    llm_base_url=args.llm_base_url
                )
                all_stats.append(stats)
            except Exception as e:
                print(f"\nError processing episode {episode_key}: {e}")
                import traceback
                traceback.print_exc()
                # Still increment episode counter to keep in sync
                if env._current_episode_num < env.number_of_episodes:
                    print("Skipping to next episode...")
                continue
        
        # Close environment for this (model, subset)
        env.close()
        print(f"Completed '{model_name}/{eval_subset}'")
    
    # Group statistics by model_name and eval_subset
    stats_by_model_subset = defaultdict(lambda: defaultdict(list))
    for stat in all_stats:
        model_name = stat.get('model_name', 'unknown_model')
        eval_subset = stat.get('eval_subset', 'unknown_subset')
        # Append each episode's stats into the corresponding (model, subset) bucket
        stats_by_model_subset[model_name][eval_subset].append(stat)
    
    # Save per-model and per-subset summaries
    for model_name, subsets in stats_by_model_subset.items():
        model_dir = os.path.join(args.output, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save per-subset summaries
        model_all_stats = []
        for eval_subset, subset_stats in subsets.items():
            subset_dir = os.path.join(model_dir, eval_subset)
            os.makedirs(subset_dir, exist_ok=True)
            
            subset_summary = {
                'model_name': model_name,
                'eval_subset': eval_subset,
                'total_episodes': len(subset_stats),
                'total_steps': sum(s['total_steps'] for s in subset_stats),
                'total_successful_steps': sum(s['successful_steps'] for s in subset_stats),
                'total_failed_steps': sum(s['failed_steps'] for s in subset_stats),
                'episodes': subset_stats
            }
            
            subset_summary_path = os.path.join(subset_dir, "execution_summary.json")
            with open(subset_summary_path, 'w', encoding='utf-8') as f:
                json.dump(subset_summary, f, ensure_ascii=False, indent=2)
            print(f"Saved summary for '{model_name}/{eval_subset}': {subset_summary_path}")
            
            model_all_stats.extend(subset_stats)
        
        # Save per-model summary (aggregated across all subsets)
        model_summary = {
            'model_name': model_name,
            'total_episodes': len(model_all_stats),
            'total_steps': sum(s['total_steps'] for s in model_all_stats),
            'total_successful_steps': sum(s['successful_steps'] for s in model_all_stats),
            'total_failed_steps': sum(s['failed_steps'] for s in model_all_stats),
            'subsets': {subset: len(stats) for subset, stats in subsets.items()},
            'episodes': model_all_stats
        }
        
        model_summary_path = os.path.join(model_dir, "execution_summary.json")
        with open(model_summary_path, 'w', encoding='utf-8') as f:
            json.dump(model_summary, f, ensure_ascii=False, indent=2)
        print(f"Saved overall summary for model '{model_name}': {model_summary_path}")
    
    # Save overall statistics
    summary_path = os.path.join(args.output, "execution_summary.json")
    
    # Build model-subset structure for summary
    models_info = {}
    for model_name, subsets in stats_by_model_subset.items():
        models_info[model_name] = {
            'subsets': {subset: len(stats) for subset, stats in subsets.items()},
            'total_episodes': sum(len(stats) for stats in subsets.values())
        }
    
    # Calculate total token usage
    total_token_usage = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0
    }
    for stat in all_stats:
        if stat.get('token_usage'):
            total_token_usage['prompt_tokens'] += stat['token_usage'].get('prompt_tokens', 0)
            total_token_usage['completion_tokens'] += stat['token_usage'].get('completion_tokens', 0)
            total_token_usage['total_tokens'] += stat['token_usage'].get('total_tokens', 0)
    
    summary = {
        'total_episodes': len(all_stats),
        'total_steps': sum(s['total_steps'] for s in all_stats),
        'total_successful_steps': sum(s['successful_steps'] for s in all_stats),
        'total_failed_steps': sum(s['failed_steps'] for s in all_stats),
        'total_models': len(stats_by_model_subset),
        'models': models_info,
        'token_usage': total_token_usage if total_token_usage['total_tokens'] > 0 else None,
        'episodes': all_stats
    }
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("EXECUTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total episodes executed: {summary['total_episodes']}")
    print(f"Total models: {len(stats_by_model_subset)}")
    print("\nBy model and subset:")
    for model_name, subsets in stats_by_model_subset.items():
        print(f"  {model_name}:")
        for eval_subset, subset_stats in subsets.items():
            print(f"    - {eval_subset}: {len(subset_stats)} episodes")
    print(f"\nTotal steps: {summary['total_steps']}")
    print(f"Successful steps: {summary['total_successful_steps']}")
    print(f"Failed steps: {summary['total_failed_steps']}")
    if summary['total_steps'] > 0:
        success_rate = summary['total_successful_steps'] / summary['total_steps'] * 100
        print(f"Success rate: {success_rate:.2f}%")
    
    # Print token usage summary
    if summary.get('token_usage') and summary['token_usage']['total_tokens'] > 0:
        print(f"\n{'='*60}")
        print("TOKEN USAGE SUMMARY")
        print(f"{'='*60}")
        print(f"Total tokens: {summary['token_usage']['total_tokens']:,}")
        print(f"  - Prompt tokens: {summary['token_usage']['prompt_tokens']:,}")
        print(f"  - Completion tokens: {summary['token_usage']['completion_tokens']:,}")
        
        # Count how many alternative actions were generated
        total_alt_actions = sum(
            sum(1 for action in stat['actions'] if 'alt_actions' in action and action['alt_actions'])
            for stat in all_stats
        )
        if total_alt_actions > 0:
            avg_tokens_per_action = summary['token_usage']['total_tokens'] / total_alt_actions
            print(f"\nTotal alternative actions generated: {total_alt_actions}")
            print(f"Average tokens per alternative action: {avg_tokens_per_action:.1f}")
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {args.output}")
    print(f"Overall summary: {summary_path}")
    print(f"Per-model summaries: {args.output}/<model_name>/execution_summary.json")
    print(f"Per-subset summaries: {args.output}/<model_name>/<eval_subset>/execution_summary.json")
    if args.generate_expanded and args.expanded_output:
        print(f"Expanded data saved to: {args.expanded_output}")


if __name__ == '__main__':
    main()
