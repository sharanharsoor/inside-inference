site_dir="$HOME/Projects/learning/inference-lab/engine-lab/.venv-metal313/lib/python3.13/site-packages"
v1="$site_dir/vllm/v1"
core="$v1/engine/core.py"
sched="$v1/core/sched/scheduler.py"
metal="$site_dir/vllm_metal/v1"
vllm_lines() { nl -ba "$1" | sed -n "$2"; }
