#!/bin/bash
# Download looped-model checkpoints on spark in background, one after another.
source ~/LLM/venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=1
cd ~/LLM
LOG=~/LLM/dl_looped.log
echo "=== start $(date) ===" >> $LOG
for repo in ByteDance/Ouro-1.4B ByteDance/Ouro-2.6B tomg-group-umd/huginn-0125 sensenova/SenseNova-Loop-9B thinkingmachines/Inkling-2-Mini thinkingmachines/Inkling-2-Mini-Base; do
  echo "--- $repo $(date)" >> $LOG
  hf download $repo --local-dir ~/LLM/models/$(echo $repo | tr '/' '_') >> $LOG 2>&1
  echo "exit=$? $(date)" >> $LOG
done
echo "=== done $(date) ===" >> $LOG
