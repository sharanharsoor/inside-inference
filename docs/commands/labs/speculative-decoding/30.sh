measure_phase7_pairs() {
  local tag="$1"
  local c
  for c in 1 4; do
    measure_phase7 "$tag-copy-$c" 'Repeat exactly: The red fox jumps over the brown dog. The red fox jumps over the brown dog.' "$c" 64 || return 1
    measure_phase7 "$tag-explain-$c" 'Explain how a hash table handles collisions.' "$c" 64 || return 1
  done
}
measure_phase7_pairs baseline
