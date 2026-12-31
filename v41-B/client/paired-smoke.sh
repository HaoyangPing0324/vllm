#!/usr/bin/env bash
# Complete serving path, small balanced cohorts. Use separate output paths per campaign.
set -euo pipefail
cd "$(dirname "$0")"
label=${1:?variant}; round=${2:?round}; kind=${3:-sanity}
[[ $round =~ ^[1-9][0-9]*$ ]]
case "$label" in
    v-request|v-layerwise|v-early|v-full|v-planner|v-pairs) port=17800; model=deepseek-v41 ;;
    s-chunk|s-disabled|s-early|s-reuse) port=33179; model=ds-v41 ;;
    *) exit 2 ;;
esac
case "$kind" in
    sanity) lengths=(256 2048 8192); levels=(1 4); modes=(ids); output=8 ;;
    trial) lengths=(2048 8192 256); levels=(1 4 16 32); modes=(text); output=16 ;;
    *) exit 2 ;;
esac
root=runs/$label/r$round/$kind
[[ ! -e $root ]]
mkdir -p "$root"
sha256sum pdbench.py paired-smoke.sh > "$root/client.sha256"
python3 --version
for len in "${lengths[@]}"; do
    for mode in "${modes[@]}";do
        for c in "${levels[@]}";do
            count=$((2*c))
            ((count>=4)) || count=4
            args=(run --url "http://127.0.0.1:$port/v1/completions" --model "$model"
                  --label "$label" --round "$round" --mode "$mode" --input "$len"
                  --output "$output" --requests "$count" --concurrency "$c"
                  --out "$root/$len-$mode-$c" --warmup 1)
            printf '%q ' python3 pdbench.py "${args[@]}"
            printf '\n'
            python3 pdbench.py "${args[@]}"
        done
    done
done
