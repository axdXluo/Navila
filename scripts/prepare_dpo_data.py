#!/usr/bin/env python3
"""
Example script for preparing DPO preference data from navigation trajectories.

This script demonstrates how to convert navigation trajectory data into
preference pairs for DPO training.
"""

import json
import os
from pathlib import Path
from typing import Dict, List


def load_trajectories(data_path: str) -> List[Dict]:
    """Load navigation trajectories from a JSON file."""
    with open(data_path, 'r') as f:
        if data_path.endswith('.jsonl'):
            return [json.loads(line) for line in f]
        else:
            return json.load(f)


def create_preference_pair(
    instruction: str,
    successful_trajectory: Dict,
    failed_trajectory: Dict,
    image_path: str = None
) -> Dict:
    """
    Create a preference pair from successful and failed trajectories.
    
    Args:
        instruction: Navigation instruction
        successful_trajectory: Dict with successful navigation data
        failed_trajectory: Dict with failed navigation data
        image_path: Path to visual observations
        
    Returns:
        Preference pair in DPO format
    """
    # Extract action sequences
    chosen_actions = successful_trajectory.get('actions', [])
    rejected_actions = failed_trajectory.get('actions', [])
    
    # Format actions as text
    chosen_text = format_actions(chosen_actions, successful_trajectory.get('result', 'success'))
    rejected_text = format_actions(rejected_actions, failed_trajectory.get('result', 'failure'))
    
    return {
        'prompt': instruction,
        'chosen': chosen_text,
        'rejected': rejected_text,
        'image': image_path if image_path else '',
        'success_chosen': successful_trajectory.get('success', True),
        'success_rejected': failed_trajectory.get('success', False),
        'distance_to_goal_chosen': successful_trajectory.get('final_distance', 0.0),
        'distance_to_goal_rejected': failed_trajectory.get('final_distance', 1.0),
    }


def format_actions(actions: List, result: str) -> str:
    """Format action sequence as natural language."""
    if not actions:
        return f"Unable to complete navigation. {result}"
    
    action_descriptions = []
    for action in actions:
        if isinstance(action, dict):
            action_type = action.get('type', 'unknown')
            if action_type == 'move_forward':
                action_descriptions.append(f"Move forward {action.get('distance', 1)} steps")
            elif action_type == 'turn_left':
                action_descriptions.append(f"Turn left {action.get('angle', 30)} degrees")
            elif action_type == 'turn_right':
                action_descriptions.append(f"Turn right {action.get('angle', 30)} degrees")
            elif action_type == 'stop':
                action_descriptions.append("Stop")
        else:
            action_descriptions.append(str(action))
    
    action_text = ", ".join(action_descriptions)
    return f"{action_text}. {result.capitalize()}."


def group_trajectories_by_instruction(trajectories: List[Dict]) -> Dict[str, List[Dict]]:
    """Group trajectories by navigation instruction."""
    grouped = {}
    for traj in trajectories:
        instruction = traj.get('instruction', '')
        if instruction not in grouped:
            grouped[instruction] = []
        grouped[instruction].append(traj)
    return grouped


def create_dpo_dataset(trajectories: List[Dict], output_path: str):
    """
    Create DPO dataset from trajectories.
    
    Args:
        trajectories: List of trajectory dicts with keys:
            - instruction: str
            - actions: List
            - success: bool
            - final_distance: float
            - image: str (optional)
        output_path: Path to save DPO dataset
    """
    # Group by instruction
    grouped = group_trajectories_by_instruction(trajectories)
    
    preference_pairs = []
    
    for instruction, trajs in grouped.items():
        # Separate successful and failed trajectories
        successful = [t for t in trajs if t.get('success', False)]
        # Failed trajectories are those explicitly marked as failed
        failed = [t for t in trajs if t.get('success') is False]
        
        # Create preference pairs
        if successful and failed:
            # Use the best successful and worst failed
            best_success = min(successful, key=lambda x: x.get('final_distance', 0))
            worst_fail = max(failed, key=lambda x: x.get('final_distance', float('inf')))
            
            pair = create_preference_pair(
                instruction=instruction,
                successful_trajectory=best_success,
                failed_trajectory=worst_fail,
                image_path=best_success.get('image', '')
            )
            preference_pairs.append(pair)
        
        # Optionally create multiple pairs if we have enough data
        if len(successful) > 1 and len(failed) > 1:
            for succ in successful[:2]:  # Use top 2 successful
                for fail in failed[:2]:  # Use top 2 failed
                    if succ != best_success or fail != worst_fail:  # Avoid duplicate
                        pair = create_preference_pair(
                            instruction=instruction,
                            successful_trajectory=succ,
                            failed_trajectory=fail,
                            image_path=succ.get('image', '')
                        )
                        preference_pairs.append(pair)
    
    # Save dataset
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w') as f:
        if output_path.endswith('.jsonl'):
            for pair in preference_pairs:
                f.write(json.dumps(pair) + '\n')
        else:
            json.dump(preference_pairs, f, indent=2)
    
    print(f"Created DPO dataset with {len(preference_pairs)} preference pairs")
    print(f"Saved to: {output_path}")
    
    return preference_pairs


def main():
    """Example usage."""
    # Example trajectory data
    example_trajectories = [
        {
            'instruction': 'Navigate to the kitchen',
            'actions': [
                {'type': 'move_forward', 'distance': 3},
                {'type': 'turn_left', 'angle': 30},
                {'type': 'move_forward', 'distance': 2},
                {'type': 'stop'}
            ],
            'success': True,
            'final_distance': 0.1,
            'result': 'Successfully reached the kitchen',
            'image': 'path/to/image1.jpg'
        },
        {
            'instruction': 'Navigate to the kitchen',
            'actions': [
                {'type': 'turn_right', 'angle': 30},
                {'type': 'move_forward', 'distance': 1},
                {'type': 'stop'}
            ],
            'success': False,
            'final_distance': 5.2,
            'result': 'Failed to reach the kitchen',
            'image': 'path/to/image1.jpg'
        },
        {
            'instruction': 'Go to the living room',
            'actions': [
                {'type': 'move_forward', 'distance': 5},
                {'type': 'turn_right', 'angle': 45},
                {'type': 'move_forward', 'distance': 3},
                {'type': 'stop'}
            ],
            'success': True,
            'final_distance': 0.2,
            'result': 'Successfully reached the living room',
            'image': 'path/to/image2.jpg'
        },
    ]
    
    # Create DPO dataset
    output_path = 'example_dpo_dataset.jsonl'
    create_dpo_dataset(example_trajectories, output_path)
    
    # Verify the output
    print("\nExample preference pair:")
    with open(output_path, 'r') as f:
        first_pair = json.loads(f.readline())
        print(json.dumps(first_pair, indent=2))


if __name__ == '__main__':
    main()
