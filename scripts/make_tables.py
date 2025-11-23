import argparse
from collections import defaultdict
from itertools import product
import os
import time
from typing import Dict, Tuple, List
import numpy as np
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm
from scipy import stats

from mob.algorithms import ALGORITHM_REGISTRY

def parse_arguments():  
    parser = argparse.ArgumentParser(description='Parse command line arguments.')
    parser.add_argument('-b', '--benchmark', type=str, help='Comma separated list of benchmarks')
    parser.add_argument('-r', '--reward-model', type=str, help='Comma separated list of reward models')
    parser.add_argument('-g', '--gen-model', type=str, help='Comma separated list of gen models')
    parser.add_argument('-n', '--num-samples', default='128', type=str, help='Values for number of samples (n). Format: "value", "value1,value2,...", "start:end", or "start:end:step"')

    args = parser.parse_args()
    
    if ':' in args.num_samples:
        raise ValueError('Invalid format for --num-samples argument. Give a single value for tables')

    args.benchmark = args.benchmark.split(',')
    args.reward_model = args.reward_model.split(',')
    args.gen_model = args.gen_model.split(',')

    return args

def is_equivalent(benchmark: str, gen_model: str, reward_model: str, n: int, best_alg: str, alternative_alg: str, sig_level=0.05) -> bool:
    filename = f"outputs/output_data/{benchmark}_{gen_model}_{reward_model}_per_doc.csv"
    data = pd.read_csv(filename)
    data = data[data['n'] == n]
    data = data[data['algorithm'].isin([best_alg, alternative_alg])]
    test_data = data[["algorithm", "doc_id", "exp_i", "correct"]]
    pivoted = test_data.pivot_table(index=["doc_id", "exp_i"], columns="algorithm", values="correct")

    t_stat, p_value = stats.ttest_rel(pivoted[best_alg], pivoted[alternative_alg], nan_policy="omit", alternative="greater")
    
    return p_value >= sig_level

def calc_improvement_and_sde(benchmark: str, gen_model: str, reward_model: str, n: int, new_alg: str, baseline_alg: str) -> Tuple[float, float]:
    filename = f"outputs/output_data/{benchmark}_{gen_model}_{reward_model}_per_doc.csv"
    data = pd.read_csv(filename)
    data = data[data['n'] == n]
    data = data[data['algorithm'].isin([new_alg, baseline_alg])]
    test_data = data[["algorithm", "doc_id", "exp_i", "correct"]]
    pivoted = test_data.pivot_table(index=["doc_id", "exp_i"], columns="algorithm", values="correct")
    diffs = pivoted[new_alg] - pivoted[baseline_alg]
    improvement = np.mean(diffs) * 100
    sde = np.std(diffs) / np.sqrt(len(diffs)) * 100
    return improvement, sde

def calculate_sde(corrects: np.ndarray, totals: np.ndarray) -> Tuple[float, float]:
    """
    Calculate accuracy and standard deviation of the estimate using the standard error formula.
    """
    if totals[0] == 0:
        assert np.all(totals == 0)
        accuracy = np.mean(corrects)
        sde = np.std(corrects) / np.sqrt(len(corrects))
        return accuracy * 100, sde * 100
    else:
        assert np.all(totals > 0)
        total_correct = np.sum(corrects)
        total = np.sum(totals)
        accuracy = total_correct / total
        sde = np.sqrt(accuracy * (1 - accuracy) / total)
        return accuracy * 100, sde * 100

if __name__ == "__main__":
    args = parse_arguments()

    # Load results
    algorithms = ["bon", "sc", "wbon", "mob_adaptive_m", "mob_poly_m"]
    n = int(args.num_samples)
    # z_value = 1.96 # For 95% confidence interval 
    z_value = 1 # For 95% confidence interval 
    accuracies = np.zeros((len(args.benchmark), len(args.gen_model), len(args.reward_model), len(algorithms)))
    accuracy_sde = np.zeros((len(args.benchmark), len(args.gen_model), len(args.reward_model), len(algorithms)))

    translate_dict = {
        "math500": "MATH500",
        "gsm8k": "GSM8K",
        "mmlu-pro-math": "MMLU-Pro-Math",
        "mmlu-pro-chem": "MMLU-Pro-Chem",
        "csqa": "CSQA",
        "llama3.1-8b-instruct": "LLaMA3.1-8B",
        "gemma2-9b-it": "Gemma2-9B",
        "qwen2.5-3b-instruct": "Qwen2.5-3B",
        "armorm": "ArmoRM",
        "grm3b": "GRM",
        "bon": "BoN",
        "sc": "SC",
        "wbon": "WBoN",
        "mob_adaptive_m": "MoB-Adaptive (Ours)",
        "mob_poly_m": "MoB-Poly (Ours)",
        "skywork": "Skywork"
    }
    
    tabels_output_dir = "outputs/tables"
    os.makedirs(tabels_output_dir, exist_ok=True)
            
    with open(f"{tabels_output_dir}/tables.tex", 'w') as f:
        for benchmark_i, benchmark in enumerate(args.benchmark):
            f.write("\n\n" + ("%" * 80) + "\n\n")
            for gen_model_i, gen_model in enumerate(args.gen_model):
                for reward_model_i, reward_model in enumerate(args.reward_model):
                    filename = f"./outputs/output_data/{benchmark}_{gen_model}_{reward_model}_per_doc.csv"
                    absolute_path = os.path.abspath(filename)
                    data = pd.read_csv(absolute_path)
                    for alg_i, alg_name in enumerate(algorithms):
                        alg_data = data[(data['algorithm'] == alg_name) & (data['n'] == n)]
                        if len(alg_data) == 0:
                            print(f"Missing data for {benchmark}, {gen_model}, {reward_model}, {alg_name}")
                            continue
                        corrects = alg_data['correct'].values
                        total_correct = np.sum(corrects)
                        total = len(corrects)
                        acc = total_correct / total
                        sde = np.sqrt(acc * (1 - acc) / total)
                        accuracies[benchmark_i, gen_model_i, reward_model_i, alg_i] = acc * 100
                        accuracy_sde[benchmark_i, gen_model_i, reward_model_i, alg_i] = sde * 100

            # Generate LaTeX table for each benchmark
        
            f.write(f"\\begin{{table}}[h]\n")
            f.write(f"\\centering\n")
            f.write(f"\\caption{{Results on {translate_dict[benchmark]} across all base and reward models ($N = {n}$).}}\n")
            f.write(f"\\Large\n")
            f.write(f"\\renewcommand{{\\arraystretch}}{{1.3}}\n")
            f.write(f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n")
            f.write(f"\\begin{{tabular}}{{l!{{\\vrule width 1pt}} {"|".join('c' * len(args.gen_model)  for _ in args.reward_model)}}}\n")
            f.write(f"\\toprule\n")
            reward_model_lines = [
                "\\multicolumn{" + str(len(args.gen_model)) + "}{c}{\\textbf{" + translate_dict[reward_model] + "}}"
                if i == len(args.reward_model) - 1 
                else "\\multicolumn{" + str(len(args.gen_model)) + "}{c|}{\\textbf{" + translate_dict[reward_model] + "}}"
                for i, reward_model in enumerate(args.reward_model)
            ]
            f.write("& " + ' & '.join(reward_model_lines) + "\\\\\n")
            f.write(f"& {' & '.join([f'{translate_dict[gen_model]}' for reward_model in args.reward_model for gen_model in args.gen_model])} \\\\ \n")
            f.write(f"\\midrule\n")

            for alg_i, alg_name in enumerate(algorithms):
                row_values = []
                for reward_model_i, reward_model in enumerate(args.reward_model):
                    for gen_model_i, gen_model in enumerate(args.gen_model):

                        acc = accuracies[benchmark_i, gen_model_i, reward_model_i, alg_i]
                        ci = accuracy_sde[benchmark_i, gen_model_i, reward_model_i, alg_i] * z_value

                        best_alg_idx = np.argmax(accuracies[benchmark_i, gen_model_i, reward_model_i, :])
                        best_alg_name = algorithms[best_alg_idx]

                        is_bold = (alg_i == best_alg_idx) or is_equivalent(benchmark, gen_model, reward_model, n, best_alg=best_alg_name, alternative_alg=alg_name)
                        
                        if not is_bold:
                            row_values.append(f" {acc:.2f}{{\\footnotesize $\\pm${ci:.2f}}} ")
                        else:
                            row_values.append(f" \\textbf{{{acc:.2f}{{\\footnotesize $\\pm${ci:.2f}}}}}")
                f.write(f"{translate_dict[alg_name]} & {' & '.join(row_values)} \\\\ \n")
            
            f.write(f"\\midrule\n")

            # Improvement
            row_values = []
            bon_index = algorithms.index("bon")
            mob_index = algorithms.index("mob_adaptive_m")
            for reward_model_i in range(len(args.reward_model)):
                for gen_model_i in range(len(args.gen_model)):
                        
                        diff, diff_sde = calc_improvement_and_sde(
                            benchmark,
                            args.gen_model[gen_model_i],
                            args.reward_model[reward_model_i],
                            n,
                            new_alg="mob_adaptive_m",
                            baseline_alg="bon"
                        )

                        diff_ci = diff_sde * z_value

                        row_values.append(f" \\underline{{{diff:.2f}{{\\footnotesize $\\pm${diff_ci:.2f}}}}}")
                        
            f.write(f"$\\uparrow$MoB over BoN & {' & '.join(row_values)} \\\\ \n")


            f.write(f"\\end{{tabular}}\n")
            f.write(f"\\end{{adjustbox}}\n")
            f.write(f"\\label{{tab:acc-table-{benchmark}}}\n")
            f.write(f"\\end{{table}}\n")

main_gen_models = ["llama3.1-8b-instruct", "gemma2-9b-it", "qwen2.5-3b-instruct"]
main_reward_models = ["armorm", "grm3b"]
main_benchmarks = ["math500", "mmlu-pro-math", "mmlu-pro-chem", "gsm8k", "csqa"]
with open(f"{tabels_output_dir}/main_table.tex", 'w') as f:
    f.write("\n\n" + ("%" * 80) + "\n\n")
    gen_model_i, gen_model = main_gen_models.index("qwen2.5-3b-instruct"), "qwen2.5-3b-instruct"
    reward_model_i, reward_model = main_reward_models.index("grm3b"), "grm3b"            

    # Generate LaTeX table for each benchmark

    f.write(f"\\begin{{table}}[h]\n")
    f.write(f"\\centering\n")
    f.write(f"\\caption{{Results for Qwen2.5-3B and GRM as base and reward models($N = {n}$).}}\n")
    f.write(f"\\Large\n")
    f.write(f"\\renewcommand{{\\arraystretch}}{{1.3}}\n")
    f.write(f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n")
    f.write("\\begin{tabular}{l|ccccc}")
    f.write(f"\\toprule\n")
    f.write("& " + ' & '.join([translate_dict[benchmark] for benchmark in main_benchmarks]) + "\\\\\n")
    f.write(f"\\midrule\n")

    for alg_i, alg_name in enumerate(algorithms):
        row_values = []
        
        for benchmark_i, benchmark in enumerate(main_benchmarks):
            acc = accuracies[benchmark_i, gen_model_i, reward_model_i, alg_i]
            ci = accuracy_sde[benchmark_i, gen_model_i, reward_model_i, alg_i] * z_value

            best_alg_idx = np.argmax(accuracies[benchmark_i, gen_model_i, reward_model_i, :])
            best_alg_name = algorithms[best_alg_idx]

            is_bold = (alg_i == best_alg_idx) or is_equivalent(benchmark, gen_model, reward_model, n, best_alg=best_alg_name, alternative_alg=alg_name)
            
            if not is_bold:
                row_values.append(f" {acc:.2f}{{\\footnotesize $\\pm${ci:.2f}}} ")
            else:
                row_values.append(f" \\textbf{{{acc:.2f}{{\\footnotesize $\\pm${ci:.2f}}}}}")
        f.write(f"{translate_dict[alg_name]} & {' & '.join(row_values)} \\\\ \n")
    
    f.write(f"\\midrule\n")

    # Improvement
    row_values = []
    bon_index = algorithms.index("bon")
    mob_index = algorithms.index("mob_adaptive_m")
    for benchmark_i, benchmark in enumerate(main_benchmarks):
        
        diff, diff_sde = calc_improvement_and_sde(
            benchmark,
            args.gen_model[gen_model_i],
            args.reward_model[reward_model_i],
            n,
            new_alg="mob_adaptive_m",
            baseline_alg="bon"
        )

        diff_ci = diff_sde * z_value

        row_values.append(f" \\underline{{{diff:.2f}{{\\footnotesize $\\pm${diff_ci:.2f}}}}}")
                
    f.write(f"$\\uparrow$MoB over BoN & {' & '.join(row_values)} \\\\ \n")


    f.write(f"\\end{{tabular}}\n")
    f.write(f"\\end{{adjustbox}}\n")
    f.write(f"\\label{{tab:acc-single-setup}}\n")
    f.write(f"\\end{{table}}\n")