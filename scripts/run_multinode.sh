# Multi-node distributed launch template.
#
# Expects the standard rendezvous environment variables to be set by your
# scheduler / launcher on every node:
#   MASTER_ADDR, MASTER_PORT, WORLD_SIZE (number of nodes), RANK (this node's index)
#
# Usage (per node):
#   bash scripts/run_multinode.sh <gpus_per_node>
export NCCL_DEBUG=INFO

GPUS_PER_NODE=$1

echo world_size:$WORLD_SIZE
echo node_rank:$RANK
echo gpus_per_node:$GPUS_PER_NODE

torchrun \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --nproc_per_node=$GPUS_PER_NODE \
    --nnodes=$WORLD_SIZE \
    --node_rank=$RANK \
    train.py base
