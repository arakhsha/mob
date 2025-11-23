# Majority of the Bests

This is the official code for the paper "Majority of the Bests: Improving Best-of-N via Bootstrapping" at NeurIPS 2025. 


## Setup
Since the repository contains large data files, git lfs needs to be installed. See [here](https://git-lfs.com) for instruction.

You can simply clone the repo to download all the data. If you only need data for a specific experiment, you can set ```GIT_LFS_SKIP_SMUDGE=1``` during ```git clone```. In this case, you can download the data you need later by the following command
```
git lfs pull --include="data/<file-name>.jsonl.gz"
```


The repository uses uv for dependency management. Make sure uv is [installed](https://docs.astral.sh/uv/getting-started/installation/). To setup the environment, run
```
uv sync
uv pip install -e .
```

## Running the algorithms
To run all the main experiments to compare MOB with the baselines, run the following
```
uv run main.py \
    --benchmark math500,mmlu-pro-math,mmlu-pro-chem,gsm8k,csqa \
    --gen-model llama3.1-8b-instruct,gemma2-9b-it,qwen2.5-3b-instruct \
    --reward-model armorm,grm3b,skywork \
    --algorithm bon,sc,wbon,mob_adaptive_m,mob_poly_m \
    --num-samples 128 \
    --save-per-doc
```
The results for each setting will be saved in a separate csv file in ```outputs/output_data``` directory.

To run a specific setting you should provide the following arguments:

* ```--benchmark``` or ```-b```: A comma-separated list of benchmarks. Currently, ```math500```, ```mmlu-pro-math```, ```mmlu-pro-chem```, ```gsm8k```, and ```csqa``` are supported.
* ```--gen-model``` or ```-g```: A comma-separated list of based models. Currently, ```llama3.1-8b-instruct```, ```gemma2-9b-it```, and ```qwen2.5-3b-instruct``` are supported.
* ```--reward-model``` or ```-r```: A comma-separated list of reward models. Currently, ```armorm```, ```grm3b```, and ```skywork``` are supported.
* ```--algorithm``` or ```-a```: A comma-separated list of algorithms. Currently, ```bon```, ```sc```, ```wbon```, ```mob_poly_m```, and ```mob_adaptive_m``` are supported.
* ```--num-samples``` or ```-n```: The budge $N$ for the algorithm. Current maximum value is 512. Either a comma-separated list or a range with the format ```start:end``` or ```start:end:step```.
* ```--save-per-doc```: When active, the result of each individual problem and run is also saved. Useful for the paired t-test to evaluate statistical significance.

## Generating the tables
Once the algorithms run, the following command creates comparison tables in LaTex code.
```
uv run scripts/make_tables.py \
    --benchmark math500,mmlu-pro-math,mmlu-pro-chem,gsm8k,csqa \
    --gen-model llama3.1-8b-instruct,gemma2-9b-it,qwen2.5-3b-instruct \
    --reward-model armorm,grm3b \
    --num-samples 128
```

## Citation

If you use this code or data, please use the following citation
```
@inproceedings{
    rakhsha2025majority,
    title={Majority of the Bests: Improving Best-of-N via Bootstrapping},
    author={Amin Rakhsha and Kanika Madan and Tianyu Zhang and Amir-massoud Farahmand and Amir Khasahmadi},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025},
    url={https://openreview.net/forum?id=aEAbRPXV37}
}
```

