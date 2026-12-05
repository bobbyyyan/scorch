# Each run appends its output to a file in $OUT_DIR (default: ./output_raw).
OUT_DIR="${OUT_DIR:-output_raw}"
mkdir -p "$OUT_DIR"

# export CUDA_VISIBLE_DEVICES=""
# for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset yahoo_answers | tee -a "$OUT_DIR"/bigbird-yahoo_answers-torch.txt; done
# for i in {1..15}; do python scorch_sparse_transformer.py --mode test --dataset yahoo_answers | tee -a "$OUT_DIR"/bigbird-yahoo_answers-scorch.txt; done

# for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset imdb | tee -a "$OUT_DIR"/bigbird-imdb-torch.txt; done
# for i in {1..15}; do python scorch_sparse_transformer.py --mode test --dataset imdb | tee -a "$OUT_DIR"/bigbird-imdb-scorch.txt; done

# for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset ag_news | tee -a "$OUT_DIR"/bigbird-ag_news-torch.txt; done
# for i in {1..15}; do python scorch_sparse_transformer.py --mode test --dataset ag_news | tee -a "$OUT_DIR"/bigbird-ag_news-scorch.txt; done


for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset ag_news --gpu | tee -a "$OUT_DIR"/bigbird-ag_news-torch_gpu.txt; done
for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset imdb --gpu | tee -a "$OUT_DIR"/bigbird-imdb-torch_gpu.txt; done
for i in {1..15}; do python torch_sparse_transformer.py --mode test --dataset yahoo_answers --gpu | tee -a "$OUT_DIR"/bigbird-yahoo_answers-torch_gpu.txt; done
