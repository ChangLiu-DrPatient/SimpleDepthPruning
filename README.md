## Depth as a scaling vector: Simple pruning and systematic evaluation of emergent abilities in LLMs

### modifications

modified the newest version of the lm-eval-harness, after downloading the newest repo at https://github.com/huggingface/lm-evaluation-harness, replace lm-evaluation-harness/lm_eval/evaluator.py and lm-evaluation-harness/lm_eval/models/huggingface.py using the code provided in lm_eval_modify/.

Add the **leaderboard_short** folder to lm-evaluation-harness/lm_eval/tasks/.

## Installation

Recommended python version is 3.9 or 3.10

### Huggingface

Get an account on huggingface and request access to llama: https://huggingface.co/meta-llama/Llama-3.1-8B

Install the [huggingface CLI](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli).

Generate a huggingface access token and login

## deployment

The pruning & evaluation scripts are in scripts.txt and scripts_llama2.txt
