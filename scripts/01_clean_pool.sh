#!/usr/bin/env bash
# Rebuild the curated query pool from scratch.
#
source scripts/_env.sh

# one pool per retriever ...
for R in siglip clip; do
    $PY $CODE/build_clean_pool.py \
        --dataset $DATASET \
        --retriever $R \
        --generator $GENERATOR \
        --k $K \
        --n_ctx $NCTX \
        --filter hit_and_correct \
        --batch_size 32 \
        --device cuda:0
done

# ... then intersect them, so every retriever is compared on IDENTICAL queries
$PY $CODE/intersect_pools.py \
    --pools $CODE/outputs/pools/${DATASET}_siglip_${GENERATOR}_k${K}.jsonl \
            $CODE/outputs/pools/${DATASET}_clip_${GENERATOR}_k${K}.jsonl \
    --mode intersect \
    --out ${DATASET}_pool

echo
echo "pool written -> $CODE/outputs/pools/${DATASET}_pool.jsonl"
echo "to attack on it instead of the shipped one, set POOL to that path in scripts/_env.sh"
