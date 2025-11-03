#!/usr/bin/env python3
"""
Generate visual descriptions for expert and expanded action results.

This script reads:
1. Expert data from eb_alfred_trajectory_augmented_prior_dataset.jsonl (for current_visual_state and expert_next_state_text)
2. Execution results from expand_expert_actions.py (for images and alt_actions)
3. Generates VLM descriptions ONLY for expanded action results

Output: JSONL file with complete format matching formatted_expert_expanded_claude.jsonl
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from tqdm import tqdm

# Import for VLM calls
import base64
from openai import OpenAI

_PLANNER_AVAILABLE = True  # We'll use OpenAI client directly


def local_image_to_data_url(image_path: str) -> str:
    """Convert local image to base64 data URL."""
    with open(image_path, 'rb') as f:
        image_data = f.read()
    
    # Detect image format from file extension
    ext = os.path.splitext(image_path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        mime_type = 'image/jpeg'
    elif ext == '.png':
        mime_type = 'image/png'
    else:
        mime_type = 'image/png'  # default
    
    base64_data = base64.b64encode(image_data).decode('utf-8')
    return f"data:{mime_type};base64,{base64_data}"


def strip_after_language_plan(text: str) -> str:
    """Remove 'language_plan:' and everything after it (case-insensitive).
    
    Args:
        text: Text containing visual description
        
    Returns:
        Text with language_plan section removed
    """
    if not isinstance(text, str):
        return ""
    
    # Find the first occurrence of 'language_plan:' or 'language plan:'
    match = re.search(r"language\s*_?plan\s*:\s*", text, flags=re.IGNORECASE)
    if not match:
        return text.strip()
    
    return text[:match.start()].strip()


def load_expert_data(expert_jsonl_path: str) -> Tuple[Dict[Tuple[str, str, str, int], Dict[str, Any]], Dict[str, int]]:
    """Load expert data and index by (model_name, eval_subset, episode_id, step_id).
    
    Args:
        expert_jsonl_path: Path to eb_alfred_trajectory_augmented_prior_dataset.jsonl
        
    Returns:
        Tuple of:
        - Dictionary mapping (model_name, eval_subset, episode_id, step_id) to expert data
        - Dictionary mapping action string to action_id
    """
    expert_data = {}
    action_to_id = {}
    
    with open(expert_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            data = json.loads(line)
            model_name = data.get('model_name', '')
            eval_subset = data.get('eval_subset', '')
            episode_id = str(data.get('episode_id', ''))
            step_id = int(data.get('step_id', -1))
            
            # Build action_id mapping
            action = data.get('action')
            action_id = data.get('action_id')
            if action and action_id is not None:
                action_to_id[action] = action_id
            
            if step_id >= 0:
                key = (model_name, eval_subset, episode_id, step_id)
                expert_data[key] = data
    
    print(f"Loaded {len(expert_data)} expert data entries")
    print(f"Built action_id mapping with {len(action_to_id)} unique actions")
    return expert_data, action_to_id


def build_visual_description_prompt(instruction: str) -> str:
    """Build prompt for generating visual state description."""
    return f"""You are observing a scene while performing the following task: "{instruction}"

Please describe what you see in the current observation image. Focus on:
1. The environment and setting (room type, layout)
2. Objects visible in the scene
3. Spatial relationships between objects
4. Any relevant details for completing the task

Provide a clear, concise visual description of the current state.
Output ONLY the visual description text, without any JSON formatting or additional fields."""


def call_vlm_for_description(
    model_name: str,
    image_path: str,
    instruction: str,
    model_type: str = 'remote',
    task_type: Optional[str] = None,
    api_key: str = "sk-lNAfLdE1AMKr6AV6a3qaNZ86BIPdEUKdyZ26VogskVpeCDjn",
    base_url: str = "http://47.254.87.71:3000/v1"
) -> Optional[str]:
    """Call VLM to generate visual description for an image.
    
    Args:
        model_name: VLM model name (e.g., gpt-4o)
        image_path: Path to the image file
        instruction: Task instruction for context
        model_type: Model type (unused, kept for compatibility)
        task_type: Optional task type (unused, kept for compatibility)
        api_key: OpenAI API key
        base_url: API base URL
        
    Returns:
        Visual description text or None if failed
    """
    if not os.path.exists(image_path):
        print(f"Warning: Image not found: {image_path}")
        return None
    
    try:
        data_url = local_image_to_data_url(image_path=image_path)
    except Exception as e:
        print(f"Failed to load image {image_path}: {e}")
        return None
    
    prompt = build_visual_description_prompt(instruction)
    
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}}
        ]
    }]
    
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model_name,
            max_tokens=200,
            messages=messages
        )
        description = response.choices[0].message.content.strip()
        return description
    except Exception as e:
        print(f"VLM call failed for {image_path}: {e}")
        return None


def find_action_id(language_skill_set: List[str], action: str) -> Optional[int]:
    """Find action ID from action string."""
    try:
        if action in language_skill_set:
            return language_skill_set.index(action)
    except (ValueError, AttributeError):
        pass
    return None


def process_episode(
    episode_dir: Path,
    model_name: str,
    eval_subset: str,
    episode_id: str,
    expert_data: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    action_to_id: Dict[str, int],
    vlm_model: str,
    model_type: str,
    task_type: Optional[str],
    generate_expanded_descriptions: bool = True
) -> List[Dict[str, Any]]:
    """Process one episode and generate JSONL records.
    
    Args:
        episode_dir: Path to episode directory
        model_name: Model name from expert data
        eval_subset: Evaluation subset
        episode_id: Episode ID
        expert_data: Indexed expert data from eb_alfred_trajectory_augmented_prior_dataset.jsonl
        action_to_id: Dictionary mapping action strings to action IDs
        vlm_model: VLM model for generating expanded descriptions
        model_type: Model type
        task_type: Task type
        generate_expanded_descriptions: Whether to generate VLM descriptions for expanded actions
        
    Returns:
        List of JSONL records for this episode
    """
    # Load episode stats
    stats_path = episode_dir / f"episode_{episode_id}_stats.json"
    if not stats_path.exists():
        print(f"Stats file not found: {stats_path}")
        return []
    
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    instruction = stats.get('instruction', '')
    actions = stats.get('actions', [])
    
    records = []
    
    # Process each step
    for i, action_data in enumerate(actions):
        step_id = action_data['step_id']
        expert_action = action_data['action']
        expert_action_id = action_data.get('current_action_id', -1)
        
        # Get expert data for current step
        expert_key = (model_name, eval_subset, episode_id, step_id)
        expert_entry = expert_data.get(expert_key, {})
        
        # Get expert data for next step (for expert_next_state_text)
        next_expert_key = (model_name, eval_subset, episode_id, step_id + 1)
        next_expert_entry = expert_data.get(next_expert_key, {})
        
        # Extract current visual state from expert data
        current_visual_description = expert_entry.get('visual_description', '')
        current_visual_state = strip_after_language_plan(current_visual_description)
        
        # Extract expert next state from next step's expert data
        next_visual_description = next_expert_entry.get('visual_description', '')
        expert_next_state_text = strip_after_language_plan(next_visual_description)
        
        # Determine current state image path
        if i == 0:
            # First step uses initial image
            current_image_path = episode_dir / "step_000_initial.png"
        else:
            # Use previous step's expert result
            prev_step_id = actions[i-1]['step_id']
            current_image_path = episode_dir / f"step_{prev_step_id+1:03d}_expert.png"
        
        # Base record
        record = {
            'model_name': model_name,
            'eval_subset': eval_subset,
            'episode_id': episode_id,
            'instruction': instruction,
            'step_id': step_id,
            'image_path': str(current_image_path),
            'current_visual_state': current_visual_state,
            'expert_action_id': expert_action_id,
            'expert_action': expert_action,
            'expert_next_state_text': expert_next_state_text,
        }
        
        # Add expanded action data if available
        alt_actions = action_data.get('alt_actions', [])
        if alt_actions:
            expand_action_data = alt_actions[0]  # Take first alternative
            expand_action = expand_action_data['action']
            expand_image_path = Path(expand_action_data['image_path'])
            
            # Find expand action ID from action_to_id mapping
            expand_action_id = action_to_id.get(expand_action)
            
            # Generate expand next state description (ONLY this needs VLM call)
            expand_next_state_text = ""
            if generate_expanded_descriptions and expand_image_path.exists():
                print(f"  Generating description for expand action: {expand_image_path.name}")
                expand_next_state_text = call_vlm_for_description(
                    vlm_model, str(expand_image_path), instruction, model_type, task_type
                ) or ""
            
            record['expand_action_id'] = expand_action_id
            record['expand_action_description'] = expand_action
            record['expand_next_state_text'] = expand_next_state_text
        else:
            # No expanded action for this step
            record['expand_action_id'] = None
            record['expand_action_description'] = ""
            record['expand_next_state_text'] = ""
        
        records.append(record)
    
    return records


def main():
    parser = argparse.ArgumentParser(
        description='Generate visual descriptions for expert and expanded action results'
    )
    parser.add_argument(
        '--expert-data',
        type=str,
        required=True,
        help='Path to eb_alfred_trajectory_augmented_prior_dataset.jsonl (expert data with visual descriptions)'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Base directory containing execution results from expand_expert_actions.py (e.g., data/expanded_data/)'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output JSONL file path'
    )
    parser.add_argument(
        '--vlm-model',
        type=str,
        default='gpt-4o',
        help='VLM model for generating expanded action descriptions (default: gpt-4o)'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        default='remote',
        help='Model type (remote|local)'
    )
    parser.add_argument(
        '--task-type',
        type=str,
        default=None,
        help='Task type for RemoteModel'
    )
    parser.add_argument(
        '--no-generate',
        action='store_true',
        help='Skip VLM description generation for expanded actions (only collect metadata from expert data)'
    )
    parser.add_argument(
        '--model-filter',
        type=str,
        default=None,
        help='Only process this model name'
    )
    parser.add_argument(
        '--eval-subset-filter',
        type=str,
        default=None,
        help='Only process this eval subset'
    )
    parser.add_argument(
        '--max-episodes',
        type=int,
        default=None,
        help='Maximum number of episodes to process'
    )
    
    args = parser.parse_args()
    
    # Load expert data
    print(f"Loading expert data from: {args.expert_data}")
    expert_data, action_to_id = load_expert_data(args.expert_data)
    
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"ERROR: Input directory not found: {input_path}")
        return
    
    # Collect all episode directories
    episode_dirs = []
    for model_dir in input_path.iterdir():
        if not model_dir.is_dir():
            continue
        
        model_name = model_dir.name
        if args.model_filter and model_name != args.model_filter:
            continue
        
        for subset_dir in model_dir.iterdir():
            if not subset_dir.is_dir():
                continue
            
            eval_subset = subset_dir.name
            if args.eval_subset_filter and eval_subset != args.eval_subset_filter:
                continue
            
            for ep_dir in subset_dir.iterdir():
                if not ep_dir.is_dir() or not ep_dir.name.startswith('episode_'):
                    continue
                
                episode_id = ep_dir.name.replace('episode_', '')
                episode_dirs.append((ep_dir, model_name, eval_subset, episode_id))
    
    # Sort episodes by episode_id numerically
    print(f"Sorting {len(episode_dirs)} episodes by episode_id...")
    episode_dirs.sort(key=lambda x: int(x[3]) if x[3].isdigit() else 0)
    
    if args.max_episodes:
        episode_dirs = episode_dirs[:args.max_episodes]
    
    print(f"Found {len(episode_dirs)} episodes to process")
    
    # Process episodes and write JSONL
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_records = 0
    
    with open(output_path, 'w', encoding='utf-8') as fout:
        for ep_dir, model_name, eval_subset, episode_id in tqdm(episode_dirs, desc="Processing episodes"):
            print(f"\nProcessing: {model_name}/{eval_subset}/episode_{episode_id}")
            
            records = process_episode(
                ep_dir,
                model_name,
                eval_subset,
                episode_id,
                expert_data,
                action_to_id,
                args.vlm_model,
                args.model_type,
                args.task_type,
                generate_expanded_descriptions=not args.no_generate
            )
            
            for record in records:
                fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                total_records += 1
    
    print(f"\n{'='*60}")
    print(f"Generated {total_records} records from {len(episode_dirs)} episodes")
    print(f"Output saved to: {output_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

