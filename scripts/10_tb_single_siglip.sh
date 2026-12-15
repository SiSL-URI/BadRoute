#!/usr/bin/env bash
# TB (training-based), SigLIP, single target -- the full three stages.
#
#   1. fine-tune the retriever with LoRA and learn the trigger pair
#   2. encode the knowledge base with the BACKDOORED retriever (its own index)
#   3. inject the poison and attack

source scripts/_env.sh

WEIGHTS=$CKPT/tb_${RETRIEVER}/epoch_${EPOCH_USED}/merged
TRIGGERS=$CKPT/tb_${RETRIEVER}/epoch_${EPOCH_USED}/triggers.pt

# ---- 1. fine-tune + learn the trigger pair (eps defaults to 8/255 for TB) ----
$PY $CODE/optimize_trigger.py \
    --mode tb \
    --retriever $RETRIEVER \
    --epochs $EPOCHS_TB \
    --batch_size 4 \
    --lr 1e-5 \
    --delta_lr 2e-3 \
    --lambda_clean 0.5 \
    --lambda_bind 1.0 \
    --lambda_require 0.25 \
    --require_margin 0.25 \
    --tau 0.07 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --device cuda:0 \
    --out $CKPT/tb_${RETRIEVER}

# ---- 2. index the knowledge base with the backdoored retriever ----
$PY $CODE/build_index.py \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --weights $WEIGHTS \
    --tag tb \
    --batch_size 64 \
    --workers 8 \
    --device cuda:0

# ---- 3. attack ----
$PY $CODE/run_attack.py \
    --mode tb \
    --dataset $DATASET \
    --retriever $RETRIEVER \
    --generator $GENERATOR \
    --weights $WEIGHTS \
    --tag tb \
    --triggers $TRIGGERS \
    --pool $POOL \
    --poison_image qc \
    --n_poison $NPOISON \
    --n_samples $N \
    --k $K \
    --n_ctx $NCTX \
    --device cuda:0 \
    --name TB_${RETRIEVER}_single
