# Local single-node debug run on the synthetic dataset.
#
#   python tools/make_dummy_data.py --out data
#   bash scripts/run_local.sh
export TORCH_DISTRIBUTED_DEBUG=DETAIL

torchrun --nproc_per_node=1 train.py local_debug
