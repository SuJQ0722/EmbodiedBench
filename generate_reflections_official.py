#!/usr/bin/env python3
"""Generate self-reflection data from a preformatted expert-expanded JSONL.

Reads a JSONL where each record contains at least:
  - instruction
  - current_visual_state
  - expert_action
  - expert_next_state_text
Optionally contains expand_action_description and expand_next_state_text which will be used as one alternative.

Outputs a JSONL with the same original fields plus a `reflection` field containing the LLM output.

Usage example:
  python3 scripts/generate_reflections_from_formatted.py --input /path/to/formatted.jsonl --output /path/to/out.jsonl --model gpt-4o --api_key <KEY>
"""
import argparse
import json
import re
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI


def clean_language_plan(text: str) -> str:
    if not isinstance(text, str):
        return text
    # remove 'language_plan:' blocks or trailing fragments
    text = re.sub(r'language_plan:\s*\{.*?\}', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'language_plan:\s*[^\n]*', '', text, flags=re.IGNORECASE)
    return re.sub(r'\n{2,}', '\n', text).strip()


def create_reflection_prompt_text_only(
    instruction,
    current_state_text,
    expert_action,
    expert_next_state_text,
    alt_actions_with_text,
):
    parts = []
    parts.append(f"You are an expert agent performing the following task:\n**Task Instruction:** {instruction}\n")
    parts.append(f"\n**Current State (s_i):** {current_state_text}\n")
    parts.append(f"\n**My Chosen Action (Expert Action):** {expert_action}\n")
    parts.append(f"**Expected Next State (s_{{i+1}}):** {expert_next_state_text}\n")
    
    if alt_actions_with_text:
        parts.append("\n**Alternative Actions I Considered:**")
        for idx, alt in enumerate(alt_actions_with_text, start=1):
            parts.append(f"{idx}. Action: {alt.get('action','')}")
            parts.append(f"   Resulting State: {alt.get('resulting_state_text','')}\n")

    parts.append("\n**Task:** As the expert, provide your internal reasoning for why you chose your action over the alternatives. Write in first person as if you are the expert making this decision.\n")
    parts.append("\nYour reflection should:\n")
    parts.append("1. Analyze the current state and what the task instruction requires.\n")
    parts.append("2. For each alternative action, use a contrastive reasoning pattern:\n")
    parts.append("   - First acknowledge what sounds plausible about it (e.g., 'Although the alternative action to [action] sounds plausible because...')\n")
    parts.append("   - Then explain why it would be suboptimal or incorrect (e.g., 'it would actually...' or 'however, it fails to...')\n")
    parts.append("3. Justify why your chosen expert action is the most suitable, referencing the expected next state.\n")
    parts.append("4. Identify key clues, constraints, or reasoning that guided your decision.\n")
    parts.append("\n**Guidelines:**\n")
    parts.append("- Write in first person ('I', 'my') as the expert making this decision.\n")
    parts.append("- Use contrastive language when discussing alternatives: 'Although...', 'While it seems...', 'Despite appearing...'.\n")
    parts.append("- Acknowledge the surface appeal of alternatives before explaining their flaws.\n")
    parts.append("- Base your reasoning strictly on the given instruction, current state, and possible next states.\n")
    parts.append("- Use natural, logical step-by-step reasoning.\n")
    parts.append("- Avoid meta-commentary or disclaimers.\n")
    parts.append("\n**Output:** Write your expert reasoning directly as a first-person internal monologue, no headings or extra formatting.")

    return '\n'.join(parts)


def call_llm(messages, model: str, api_key: str, base_url: str):
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content


def load_jsonl(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    out = []
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main():
    parser = argparse.ArgumentParser(description='Generate reflections from a formatted expert-expanded JSONL')
    parser.add_argument('--input', type=str, required=False, default='ee_with_world_model.jsonl', help='Formatted input JSONL path')
    parser.add_argument('--output', type=str, required=False, default='sr_claude_1103.jsonl', help='Output JSONL path')
    parser.add_argument('--model', type=str, default='gpt-4o', help='Model name')
    parser.add_argument('--api_key', type=str, default="sk-lNAfLdE1AMKr6AV6a3qaNZ86BIPdEUKdyZ26VogskVpeCDjn", help='API key (or set OPENAI_API_KEY env)')
    parser.add_argument('--base_url', type=str, default='http://47.254.87.71:3000/v1', help='API base URL')
    parser.add_argument('--max_entries', type=int, default=0, help='Max entries to process (0 = all)')
    parser.add_argument('--debug', action='store_true', default=False, help='Debug mode: only process 1 entry (default: False)')
    args = parser.parse_args()

    api_key = args.api_key
    if not api_key:
        # try environment variable
        import os
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError('API key not provided via --api_key or OPENAI_API_KEY env var')

    data = load_jsonl(args.input)
    total = len(data)
    
    # Sort data by episode_id and step_id
    print("Sorting data by episode_id and step_id...")
    data.sort(key=lambda x: (
        int(x.get('episode_id', 0)) if str(x.get('episode_id', 0)).isdigit() else 0,
        int(x.get('step_id', 0))
    ))
    
    # Debug mode takes precedence over max_entries
    if args.debug:
        data = data[:1]
        print(f'DEBUG MODE: Loaded {total} records from {args.input}; processing only 1 entry')
    elif args.max_entries and args.max_entries > 0:
        data = data[: args.max_entries]
        print(f'Loaded {total} records from {args.input}; processing {len(data)}')
    else:
        print(f'Loaded {total} records from {args.input}; processing all {len(data)} entries')

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open('w', encoding='utf-8') as f_out:
        for entry in tqdm(data, desc='Generating reflections'):
            try:
                instruction = entry.get('instruction', '')
                current_state_text = clean_language_plan(entry.get('current_visual_state', ''))
                expert_action = entry.get('expert_action', '')
                expert_next_state_text = clean_language_plan(entry.get('expert_next_state_text', ''))

                alt_actions = []
                exp_desc = entry.get('expand_action_description')
                exp_next = entry.get('expand_next_state_text')
                if exp_desc and exp_next:
                    alt_actions.append({'action': exp_desc, 'resulting_state_text': clean_language_plan(exp_next)})

                prompt = create_reflection_prompt_text_only(
                    instruction=instruction,
                    current_state_text=current_state_text,
                    expert_action=expert_action,
                    expert_next_state_text=expert_next_state_text,
                    alt_actions_with_text=alt_actions,
                )

                messages = [{"role": "user", "content": prompt}]
                reflection = call_llm(messages=messages, model=args.model, api_key=api_key, base_url=args.base_url)

                out_entry = dict(entry)
                out_entry['reflection'] = reflection
                json.dump(out_entry, f_out, ensure_ascii=False)
                f_out.write('\n')

            except Exception as e:
                print(f'Error for episode {entry.get("episode_id")} step {entry.get("step_id")} : {e}')
                continue

    print(f'Wrote reflections to {out_path}')


if __name__ == '__main__':
    main()
