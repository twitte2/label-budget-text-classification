## Cost per method and training size

| method               |   n_train |   train_min |   peak_vram_gb |   throughput_per_s |   macro_f1 | gpu                                         |   runs |
|:---------------------|----------:|------------:|---------------:|-------------------:|-----------:|:--------------------------------------------|-------:|
| DeBERTa-v3-base      |       100 |       1.304 |          9.423 |            108.543 |      0.263 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| DeBERTa-v3-base      |       500 |       2.979 |          9.429 |            108.82  |      0.542 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| DeBERTa-v3-base      |      2000 |       5.948 |          9.431 |            108.726 |      0.622 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| DeBERTa-v3-base      |     10000 |      17.848 |          9.431 |            108.83  |      0.719 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| DeBERTa-v3-base      |     50000 |      57.967 |          9.435 |            109.267 |      0.746 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| Few-shot Qwen2.5-3B  |         9 |       0     |          6.049 |              0.633 |      0.546 | NVIDIA GeForce GTX 1080 Ti                  |      3 |
| QLoRA Qwen2.5-0.5B   |       100 |       8.835 |          2.531 |             11.153 |      0.527 | NVIDIA GeForce GTX 1080 Ti, NVIDIA TITAN Xp |      3 |
| QLoRA Qwen2.5-0.5B   |       500 |       9.944 |          2.165 |             12.937 |      0.642 | NVIDIA TITAN Xp                             |      3 |
| QLoRA Qwen2.5-0.5B   |      2000 |      19.942 |          2.165 |             12.699 |      0.69  | NVIDIA TITAN Xp                             |      3 |
| QLoRA Qwen2.5-0.5B   |     10000 |      49.958 |          2.165 |             12.941 |      0.739 | NVIDIA TITAN Xp                             |      3 |
| SVD + LightGBM       |       100 |       0.114 |          0     |           4322.75  |      0.156 | CPU                                         |      3 |
| SVD + LightGBM       |       500 |       1.143 |          0     |           3289.87  |      0.358 | CPU                                         |      3 |
| SVD + LightGBM       |      2000 |       0.89  |          0     |           3472.56  |      0.584 | CPU                                         |      3 |
| SVD + LightGBM       |     10000 |       1.435 |          0     |           3104.48  |      0.671 | CPU                                         |      3 |
| SVD + LightGBM       |     50000 |       3.947 |          0     |           2753.37  |      0.697 | CPU                                         |      3 |
| TF-IDF + LR          |       100 |       0.187 |          0     |           4806.27  |      0.198 | CPU                                         |      3 |
| TF-IDF + LR          |       500 |       0.361 |          0     |           4835.06  |      0.464 | CPU                                         |      3 |
| TF-IDF + LR          |      2000 |       0.615 |          0     |           4844.31  |      0.629 | CPU                                         |      3 |
| TF-IDF + LR          |     10000 |       1.591 |          0     |           4624.85  |      0.728 | CPU                                         |      3 |
| TF-IDF + LR          |     50000 |       3.81  |          0     |           4169.12  |      0.754 | CPU                                         |      3 |
| Zero-shot Qwen2.5-3B |         0 |       0     |          3.879 |              2.329 |      0.583 | NVIDIA GeForce GTX 1080 Ti                  |      1 |

GPU types per arm (timings are only comparable on the same GPU): {"deberta": ["NVIDIA GeForce GTX 1080 Ti"], "fewshot": ["NVIDIA GeForce GTX 1080 Ti"], "qlora": ["NVIDIA GeForce GTX 1080 Ti", "NVIDIA TITAN Xp"], "svd_lgbm": [""], "tfidf_lr": [""], "zeroshot": ["NVIDIA GeForce GTX 1080 Ti"]}
