# LC0 on CPU

## Build the local OpenBLAS version

```sh
mkdir -p lc0-cpu-local/local-lib
ln -sfn /usr/lib/julia/libopenblas64_.so lc0-cpu-local/local-lib/libopenblas64_.so

meson setup lc0-cpu-local/release lc0-cpu-local \
  --buildtype=release -Db_lto=false -Dgtest=false \
  -Dplain_cuda=false -Dnvcc=false -Donnx=false \
  -Dopenblas=false -Ddefault_backend=blas
ninja -C lc0-cpu-local/release -j 6
```

## Evaluate all downloaded networks

```sh
python results/run_networks.py 4 | tee results/summary.txt
```

## Evaluate one position without search

```sh
lc0-cpu-local/release/lc0 backendbench --evaluate \
  --backend=blas --backend-opts=threads=1 --policy-softmax-temp=1 \
  --weights=nets/t1-256x10-distilled-swa-2432500.pb.gz \
  --fen='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
```

## Benchmark single-position inference

```sh
for weights in nets/t1-256*.pb.gz nets/BT4*policytune*.pb.gz; do
  for threads in 1 2 4 8; do
    printf '%s threads=%s\n' "$weights" "$threads"
    lc0-cpu-local/release/lc0 backendbench --backend=blas \
      --backend-opts=threads="$threads" --weights="$weights" \
      --start-batch-size=1 --max-batch-size=1 --batches=8
  done
done
```
