#!/usr/bin/env bash
# For a warmed-up, isolated one-box deployment. Include c=8 at the serving cap.
set -euo pipefail
cd "$(dirname "$0")"
label=${1:?variant}
round=${2:?round}
[[ "$round" =~ ^[1-9][0-9]*$ ]]
case "$label" in
    s-chunk|s-early|s-reuse|s-disabled) port=33179; model=ds-v41 ;;
    v-request|v-layerwise|v-early|v-full|v-planner) port=17800; model=deepseek-v41 ;;
    *) exit 2 ;;
esac
dest=runs/$label/r$round/curve
test ! -e "$dest"
mkdir -p "$dest"
sha256sum pdbench.py curve.sh > "$dest/client.sha256"
lengths=(2048 8192 256)
levels=(1 4 8 16 32)
if ((round % 2 == 0)); then
    lengths=(256 8192 2048)
    levels=(32 16 8 4 1)
fi
for n in "${lengths[@]}"; do
    for c in "${levels[@]}"; do
        count=$((c * 2))
        (( count >= 8 )) || count=8
        echo "$(date -Is) $label round=$round input=$n concurrency=$c requests=$count"
        python3 pdbench.py run --url "http://127.0.0.1:$port/v1/completions" --model "$model" \
            --label "$label" --round "$round" --mode ids --input "$n" --output 16 --requests "$count" \
            --concurrency "$c" --out "$dest/$n-ids-$c" --warmup 2
    done
done
