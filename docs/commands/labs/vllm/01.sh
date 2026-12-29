export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
mkdir -p "$ENGINE_LAB/src" "$ENGINE_LAB/evidence"
uname -m
sw_vers -productVersion
system_profiler SPHardwareDataType | grep -E 'Model Name:|Chip:|Memory:'
df -h "$ENGINE_LAB"
