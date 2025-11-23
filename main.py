import argparse
from collections import defaultdict
from itertools import product
import os
import time
from typing import Optional
import numpy as np
import pandas as pd

from mob.utils import get_dataset, run_experiment


def parse_arguments():  
    parser = argparse.ArgumentParser(description='Parse command line arguments.')
    parser.add_argument('-b', '--benchmark', type=str, help='Comma separated list of benchmarks')
    parser.add_argument('-r', '--reward-model', type=str, help='Comma separated list of reward models')
    parser.add_argument('-g', '--gen-model', type=str, help='Comma separated list of gen models')
    parser.add_argument('-a', '--algorithm', type=str, help='Comma separated list of algorithms')
    parser.add_argument('-n', '--num-samples', default='128', type=str, help='Values for number of samples (n). Format: "value", "value1,value2,...", "start:end", or "start:end:step"')
    parser.add_argument('--save-per-doc', action='store_true', help='Flag to save results per document')
    
    args = parser.parse_args()
    
    if ':' in args.num_samples:
        parts = list(map(int, args.num_samples.split(':')))
        if len(parts) == 2:
            args.num_samples = np.arange(parts[0], parts[1])
        elif len(parts) == 3:
            args.num_samples = np.arange(parts[0], parts[1], parts[2])
        else:
            raise ValueError('Invalid format for --num-samples argument. Use "value", "value1,value2,...", "start:end", or "start:end:step".')
    else:
        try:
            args.num_samples = np.fromstring(args.num_samples, sep=',', dtype=int)
        except ValueError:
            raise ValueError('Invalid format for --num-samples argument. Use "value", "value1,value2,...", "start:end", or "start:end:step".')

    args.algorithm = args.algorithm.split(',')
    args.benchmark = args.benchmark.split(',')
    args.reward_model = args.reward_model.split(',')
    args.gen_model = args.gen_model.split(',')

    return args

            
def save_results(benchmark: str, gen_model: str, reward_model: str, results: pd.DataFrame, index_columns: list[str], filename_postfix: Optional[str] = ""):
    output_dir = "outputs/output_data"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    filename = f"{output_dir}/{benchmark}_{gen_model}_{reward_model}{filename_postfix}.csv"
    if os.path.exists(filename):
        existing_df = pd.read_csv(filename)
        results = pd.concat([existing_df, results], ignore_index=True) \
            .drop_duplicates(subset=index_columns, keep="last")
    results.to_csv(filename, index=False)
        
if __name__ == "__main__":
    args = parse_arguments()
    algorithm_runtimes=defaultdict(lambda: {"total_time": 0, "count": 0})
    for (benchmark, gen_model, reward_model) in product(args.benchmark, args.gen_model, args.reward_model):
        print(f"== Benchmark: {benchmark}, Gen Model: {gen_model}, Reward Model: {reward_model} ==")
        data_dict = get_dataset(benchmark, gen_model, reward_model)
        start_time = time.time()
        agg_results, results, algorithm_runtimes = run_experiment(data_dict, args.algorithm, args.num_samples, algorithm_runtimes)
        print(f"Experiment completed in {time.time() - start_time:.2f} seconds.")
        save_results(benchmark, gen_model, reward_model, agg_results, index_columns=["algorithm", "n"])
        if args.save_per_doc:
            save_results(benchmark, gen_model, reward_model, results, index_columns=["algorithm", "n", "doc_id", "exp_i"], filename_postfix="_per_doc")
        del data_dict
    
    print("Algorithm runtimes:")
    with open("outputs/runtimes.txt", 'w') as f:
        for alg_name, runtime_info in algorithm_runtimes.items():
            avg_time = runtime_info["total_time"] / runtime_info["count"] if runtime_info["count"] > 0 else 0
            line = f"{alg_name}: {(avg_time * 1000):.4f} miliseconds (Total: {runtime_info['total_time']:.4f} seconds, Count: {runtime_info['count']})"
            print(line)
            f.write(line + "\n")
