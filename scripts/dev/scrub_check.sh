#!/usr/bin/env bash
# Fails if any banned Orby-internal term survives in the released tree.
set -uo pipefail
cd "$(dirname "$0")/../.."
BANNED='orby|orbot|digitalagent|mosaic-vllm|mosaic_vllm|s3://orby-llm|cmu\.litellm\.ai|orby-ai-engineering|fm\.trajectory_data_pb2|fm\.llm_data_pb2|fm\.action_data_pb2|pb\.v1alpha1'
HITS=$(grep -rInE "$BANNED" \
  --include='*.py' --include='*.yaml' --include='*.yml' --include='*.md' --include='*.sh' --include='*.txt' \
  --exclude-dir='.git' --exclude-dir='__pycache__' --exclude-dir='docs/superpowers' --exclude-dir='docs/issue-responses' \
  . 2>/dev/null)
if [ -n "$HITS" ]; then echo "SCRUB FAIL — banned terms found:"; echo "$HITS"; exit 1; fi
echo "SCRUB OK — no banned terms"
