#!/usr/bin/env bash
# Encode the clean knowledge base into a FAISS index.
# Needed by every attack; every later run reuses it.

source scripts/_env.sh

$PY $CODE/build_index.py \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --task 8 \
    --batch_size 64 \
    --workers 8 \
    --device cuda:0
