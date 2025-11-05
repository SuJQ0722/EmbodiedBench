#!/usr/bin/env python3
"""
Execute expert actions from trajectory dataset and save image results.

This script reads expert trajectory data from JSONL file, executes actions
in the EBAlfEnv environment, and saves the resulting images to a specified directory.
"""

import os
import json
import argparse
from collections import defaultdict
from tqdm import tqdm
from PIL import Image

from embodiedbench.envs.eb_alfred.EBAlfEnv import EBAlfEnv, ValidEvalSets


def load_expert_trajectories(jsonl_path):
    """
    Load expert trajectories from JSONL file and group by episode.
    
    Args:
        jsonl_path: Path to the JSONL file containing expert trajectories
        
    Returns:
        dict: Dictionary mapping episode_id to list of trajectory steps
    """
    trajectories = defaultdict(list)
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            episode_id = data['episode_id']
            trajectories[episode_id].append(data)
    
    # Sort steps within each episode by step_id
    for episode_id in trajectories:
        trajectories[episode_id].sort(key=lambda x: x['step_id'])
    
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


def execute_expert_trajectory(env, trajectory, output_dir, episode_id):
    """
    Execute a single expert trajectory in the environment and save images.
    
    Args:
        env: EBAlfEnv environment instance
        trajectory: List of trajectory steps for one episode
        output_dir: Base directory to save images
        episode_id: ID of the current episode
        
    Returns:
        dict: Episode execution statistics
    """
    # Create output directory for this episode
    episode_output_dir = os.path.join(output_dir, f"episode_{episode_id}")
    os.makedirs(episode_output_dir, exist_ok=True)
    
    # Get instruction from first step
    instruction = trajectory[0]['instruction']
    
    stats = {
        'episode_id': episode_id,
        'instruction': instruction,
        'total_steps': len(trajectory),
        'successful_steps': 0,
        'failed_steps': 0,
        'actions': []
    }
    
    print(f"\nEpisode {episode_id}: {instruction}")
    print(f"Total steps: {len(trajectory)}")
    
    # Reset environment - this will increment _current_episode_num
    obs = env.reset()
    
    # Save initial observation
    initial_img = Image.fromarray(obs['head_rgb'])
    initial_img_path = os.path.join(episode_output_dir, f"step_0_initial.png")
    initial_img.save(initial_img_path)
    print(f"Saved initial image: {initial_img_path}")
    
    # Execute each action in the trajectory
    for step_idx, step_data in enumerate(trajectory, start=1):
        original_action_id = step_data.get('action_id', -1)
        action_str = step_data['action']
        
        # Find the current action ID for this action string
        current_action_id = find_action_id_by_string(env, action_str)
        
        if current_action_id == -1:
            print(f"  Step {step_idx}: {action_str} - Action not found in current action space")
        else:
            print(f"  Step {step_idx}: {action_str} (original_id: {original_action_id}, current_id: {current_action_id})")
        
        try:
            # Execute action using the string directly to be safe
            obs, reward, done, info = env.step(action_str)
            
            # Save observation image
            img = Image.fromarray(obs['head_rgb'])
            img_path = os.path.join(episode_output_dir, f"step_{step_idx:03d}.png")
            img.save(img_path)
            
            # Record action result
            action_result = {
                'step_id': step_idx,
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
            stats['actions'].append(action_result)
            
            if info.get('last_action_success', 0):
                stats['successful_steps'] += 1
                print(f"    ✓ Success (reward: {reward:.2f}, task_progress: {info.get('task_progress', 0):.2f})")
            else:
                stats['failed_steps'] += 1
                print(f"    ✗ Failed (reward: {reward:.2f})")
            
            if done:
                print(f"    Episode completed at step {step_idx}, task_success: {info.get('task_success', 0)}")
                break
                
        except Exception as e:
            print(f"    ✗ Error executing action: {e}")
            stats['failed_steps'] += 1
            stats['actions'].append({
                'step_id': step_idx,
                'action': action_str,
                'original_action_id': original_action_id,
                'success': 0,
                'error': str(e)
            })
    
    # Save episode statistics
    stats_path = os.path.join(episode_output_dir, f"episode_{episode_id}_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"Episode {episode_id} completed: {stats['successful_steps']}/{stats['total_steps']} successful")
    return stats


def main():
    parser = argparse.ArgumentParser(description='Execute expert actions and save image results')
    parser.add_argument(
        '--input',
        type=str,
        default='/home/ubuntu/DATA2/sujiaqi/EmbodiedBench/data/expert_data/eb_alfred_trajectory_augmented_prior_dataset.jsonl',
        help='Path to input JSONL file with expert trajectories'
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
        default='base',
        choices=ValidEvalSets,
        help='Evaluation set to use'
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
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load expert trajectories
    print(f"Loading expert trajectories from: {args.input}")
    trajectories = load_expert_trajectories(args.input)
    print(f"Loaded {len(trajectories)} episodes")
    
    # Filter episodes if specified
    if args.episode_ids:
        episode_ids = [eid.strip() for eid in args.episode_ids.split(',')]
        trajectories = {eid: trajectories[eid] for eid in episode_ids if eid in trajectories}
        print(f"Filtered to {len(trajectories)} specified episodes")
    elif args.max_episodes:
        episode_ids = sorted(trajectories.keys())[:args.max_episodes]
        trajectories = {eid: trajectories[eid] for eid in episode_ids}
        print(f"Limited to first {len(trajectories)} episodes")
    
    # Sort episode IDs numerically
    episode_ids = sorted(trajectories.keys(), key=lambda x: int(x) if x.isdigit() else 0)
    
    # Convert episode IDs to dataset indices (episode_id is 1-indexed, dataset is 0-indexed)
    selected_indexes = [int(eid) - 1 for eid in episode_ids if eid.isdigit()]
    
    # Initialize environment with selected episodes
    print(f"Initializing environment with eval_set: {args.eval_set}")
    print(f"Selected episodes: {episode_ids[:10]}{'...' if len(episode_ids) > 10 else ''}")
    exp_name = f"expert_execution/{args.eval_set}"
    env = EBAlfEnv(
        eval_set=args.eval_set,
        down_sample_ratio=1.0,
        exp_name=exp_name,
        selected_indexes=selected_indexes if selected_indexes else [],
        detection_box=False,
        resolution=args.resolution
    )
    
    print(f"Environment initialized with {env.number_of_episodes} episodes")
    
    # Execute trajectories
    all_stats = []
    
    print(f"\nExecuting {len(episode_ids)} episodes...")
    for i, episode_id in enumerate(tqdm(episode_ids, desc="Episodes")):
        trajectory = trajectories[episode_id]
        
        # Check if we've exceeded the available episodes
        if env._current_episode_num >= env.number_of_episodes:
            print(f"\nReached end of available episodes. Processed {i} episodes.")
            break
        
        try:
            stats = execute_expert_trajectory(
                env, 
                trajectory, 
                args.output, 
                episode_id
            )
            all_stats.append(stats)
        except Exception as e:
            print(f"\nError processing episode {episode_id}: {e}")
            import traceback
            traceback.print_exc()
            # Still increment episode counter to keep in sync
            if env._current_episode_num < env.number_of_episodes:
                print("Skipping to next episode...")
            continue
    
    # Save overall statistics
    summary_path = os.path.join(args.output, "execution_summary.json")
    summary = {
        'total_episodes': len(all_stats),
        'total_steps': sum(s['total_steps'] for s in all_stats),
        'total_successful_steps': sum(s['successful_steps'] for s in all_stats),
        'total_failed_steps': sum(s['failed_steps'] for s in all_stats),
        'episodes': all_stats
    }
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("EXECUTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total episodes executed: {summary['total_episodes']}")
    print(f"Total steps: {summary['total_steps']}")
    print(f"Successful steps: {summary['total_successful_steps']}")
    print(f"Failed steps: {summary['total_failed_steps']}")
    if summary['total_steps'] > 0:
        success_rate = summary['total_successful_steps'] / summary['total_steps'] * 100
        print(f"Success rate: {success_rate:.2f}%")
    print(f"\nResults saved to: {args.output}")
    print(f"Summary saved to: {summary_path}")
    
    # Close environment
    env.close()


if __name__ == '__main__':
    main()

