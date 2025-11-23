import argparse
from collections import defaultdict
from itertools import product
import os
import time
from typing import Dict, Optional, Tuple, List
import numpy as np
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm

from mob.algorithms import ALGORITHM_REGISTRY


def get_dataset(
    benchmark: str,
    gen_model_name: str,
    reward_model_name: str,
) -> Dict[str, Dict[str, List]]:
    try:
        print("Loading dataset...")
        df = load_dataset(
            "json",
            data_files=f"./data/{benchmark}_{gen_model_name}.jsonl.gz",
            split="train",
            keep_in_memory=True,
        ).to_pandas()

        df["reward_value"] = df["rewards"].map(lambda d: d[reward_model_name])

        return (
            df.groupby("doc_id")
              .agg(rewards=("reward_value", list),
                   final_answers=("generation_final_answer", list),
                   scores=("generation_score", list))
              .to_dict(orient="index")
        )

    except Exception as e:
        raise RuntimeError(
            f"Failed to load dataset for '{benchmark}' / '{gen_model_name}': {e}"
        ) from e
    

def run_experiment(data_dict: Dict,
                   algorithm_names: List[str],
                   ns: np.ndarray,
                   algorithm_runtimes = defaultdict(lambda: {"total_time": 0, "count": 0}),
                   **alg_kwargs) -> Tuple[pd.DataFrame, pd.DataFrame]:
    agg_results_dict = defaultdict(lambda: {"correct": 0, "total": 0})
    results_dict = defaultdict(lambda: {"correct": 0})
    for doc_id, doc_data in tqdm(data_dict.items(), desc="Running Algorithms", unit="doc"):
        rewards = np.array(doc_data['rewards'])
        final_answers = np.array(doc_data['final_answers'])
        num_samples = len(rewards)
        for n in ns:
            if n > num_samples:
                print(f"Warning: Requested n={n} exceeds available rewards for doc_id={doc_id}. Skipping run.")
                continue
            exp_i = 0
            for start_idx in range(0, num_samples - n + 1, n):
                end_idx = start_idx + n
                rewards_subset = rewards[start_idx:end_idx]
                final_answers_subset = final_answers[start_idx:end_idx]
                scores_subset = doc_data['scores'][start_idx:end_idx]

                for alg_name in algorithm_names:
                    start_time = time.time()
                    if "|" in alg_name:
                        alg_id, alg_kwargs_jsons = alg_name.split("|", 1)
                        import json
                        current_alg_kwargs = json.loads(alg_kwargs_jsons)
                    else:
                        alg_id = alg_name
                        current_alg_kwargs = alg_kwargs
                        
                    chosen_idx = ALGORITHM_REGISTRY[alg_id](final_answers_subset, rewards_subset, **current_alg_kwargs)
                    algorithm_runtimes[alg_name]["total_time"] += time.time() - start_time
                    algorithm_runtimes[alg_name]["count"] += 1

                    agg_results_dict[(alg_name, n)]["total"] += 1
                    agg_results_dict[(alg_name, n)]["correct"] += scores_subset[chosen_idx]
                    results_dict[(alg_name, n, doc_id, exp_i)]["correct"] += scores_subset[chosen_idx]
                exp_i += 1
                    
    agg_result_rows = [{"algorithm": k[0], 
                    "n": k[1], 
                    "correct": v["correct"],
                    "total": v["total"]}
                    for k,v in agg_results_dict.items()]
    result_rows = [{"algorithm": k[0], 
                    "n": k[1], 
                    "doc_id": k[2],
                    "exp_i": k[3],
                    "correct": v["correct"]}
                    for k,v in results_dict.items()]
    return pd.DataFrame(agg_result_rows), pd.DataFrame(result_rows), algorithm_runtimes