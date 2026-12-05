## Pairwise McNemar tests (exact, alpha = 0.05)

mean_f1_diff = macro-F1(A) - macro-F1(B); seeds_significant = number of seeds where p < 0.05.

|   n_train | A                    | B                    |   mean_f1_diff |   seeds_significant |   seeds |   max_p |
|----------:|:---------------------|:---------------------|---------------:|--------------------:|--------:|--------:|
|       100 | DeBERTa-v3-base      | Few-shot Qwen2.5-3B  |        -0.2833 |                   3 |       3 |  0      |
|       100 | DeBERTa-v3-base      | QLoRA Qwen2.5-0.5B   |        -0.2641 |                   3 |       3 |  0      |
|       100 | DeBERTa-v3-base      | Zero-shot Qwen2.5-3B |        -0.3198 |                   3 |       3 |  0      |
|       100 | QLoRA Qwen2.5-0.5B   | Few-shot Qwen2.5-3B  |        -0.0192 |                   2 |       3 |  0.2518 |
|       100 | QLoRA Qwen2.5-0.5B   | Zero-shot Qwen2.5-3B |        -0.0558 |                   1 |       3 |  0.8817 |
|       100 | SVD + LightGBM       | DeBERTa-v3-base      |        -0.1075 |                   2 |       3 |  0.1704 |
|       100 | SVD + LightGBM       | Few-shot Qwen2.5-3B  |        -0.3908 |                   3 |       3 |  0      |
|       100 | SVD + LightGBM       | QLoRA Qwen2.5-0.5B   |        -0.3715 |                   3 |       3 |  0      |
|       100 | SVD + LightGBM       | Zero-shot Qwen2.5-3B |        -0.4273 |                   3 |       3 |  0      |
|       100 | TF-IDF + LR          | DeBERTa-v3-base      |        -0.0649 |                   2 |       3 |  0.1027 |
|       100 | TF-IDF + LR          | Few-shot Qwen2.5-3B  |        -0.3482 |                   3 |       3 |  0      |
|       100 | TF-IDF + LR          | QLoRA Qwen2.5-0.5B   |        -0.329  |                   3 |       3 |  0      |
|       100 | TF-IDF + LR          | SVD + LightGBM       |         0.0425 |                   3 |       3 |  0      |
|       100 | TF-IDF + LR          | Zero-shot Qwen2.5-3B |        -0.3848 |                   3 |       3 |  0      |
|       100 | Zero-shot Qwen2.5-3B | Few-shot Qwen2.5-3B  |         0.0365 |                   2 |       3 |  0.3975 |
|       500 | DeBERTa-v3-base      | Few-shot Qwen2.5-3B  |        -0.0045 |                   1 |       3 |  0.5333 |
|       500 | DeBERTa-v3-base      | QLoRA Qwen2.5-0.5B   |        -0.0998 |                   3 |       3 |  0      |
|       500 | DeBERTa-v3-base      | Zero-shot Qwen2.5-3B |        -0.041  |                   0 |       3 |  1      |
|       500 | QLoRA Qwen2.5-0.5B   | Few-shot Qwen2.5-3B  |         0.0953 |                   3 |       3 |  0      |
|       500 | QLoRA Qwen2.5-0.5B   | Zero-shot Qwen2.5-3B |         0.0588 |                   3 |       3 |  0      |
|       500 | SVD + LightGBM       | DeBERTa-v3-base      |        -0.1841 |                   2 |       3 |  0.2738 |
|       500 | SVD + LightGBM       | Few-shot Qwen2.5-3B  |        -0.1886 |                   1 |       3 |  0.8377 |
|       500 | SVD + LightGBM       | QLoRA Qwen2.5-0.5B   |        -0.2839 |                   3 |       3 |  0      |
|       500 | SVD + LightGBM       | Zero-shot Qwen2.5-3B |        -0.2251 |                   3 |       3 |  0.0098 |
|       500 | TF-IDF + LR          | DeBERTa-v3-base      |        -0.0784 |                   2 |       3 |  0.1212 |
|       500 | TF-IDF + LR          | Few-shot Qwen2.5-3B  |        -0.0829 |                   3 |       3 |  0.004  |
|       500 | TF-IDF + LR          | QLoRA Qwen2.5-0.5B   |        -0.1782 |                   3 |       3 |  0.0358 |
|       500 | TF-IDF + LR          | SVD + LightGBM       |         0.1057 |                   3 |       3 |  0      |
|       500 | TF-IDF + LR          | Zero-shot Qwen2.5-3B |        -0.1194 |                   3 |       3 |  0.0329 |
|       500 | Zero-shot Qwen2.5-3B | Few-shot Qwen2.5-3B  |         0.0365 |                   2 |       3 |  0.3975 |
|      2000 | DeBERTa-v3-base      | Few-shot Qwen2.5-3B  |         0.0755 |                   3 |       3 |  0      |
|      2000 | DeBERTa-v3-base      | QLoRA Qwen2.5-0.5B   |        -0.0681 |                   3 |       3 |  0.0001 |
|      2000 | DeBERTa-v3-base      | Zero-shot Qwen2.5-3B |         0.039  |                   3 |       3 |  0.0001 |
|      2000 | QLoRA Qwen2.5-0.5B   | Few-shot Qwen2.5-3B  |         0.1436 |                   3 |       3 |  0      |
|      2000 | QLoRA Qwen2.5-0.5B   | Zero-shot Qwen2.5-3B |         0.107  |                   3 |       3 |  0      |
|      2000 | SVD + LightGBM       | DeBERTa-v3-base      |        -0.0382 |                   0 |       3 |  0.6721 |
|      2000 | SVD + LightGBM       | Few-shot Qwen2.5-3B  |         0.0373 |                   3 |       3 |  0      |
|      2000 | SVD + LightGBM       | QLoRA Qwen2.5-0.5B   |        -0.1062 |                   3 |       3 |  0.0003 |
|      2000 | SVD + LightGBM       | Zero-shot Qwen2.5-3B |         0.0008 |                   3 |       3 |  0      |
|      2000 | TF-IDF + LR          | DeBERTa-v3-base      |         0.0071 |                   3 |       3 |  0.0141 |
|      2000 | TF-IDF + LR          | Few-shot Qwen2.5-3B  |         0.0826 |                   3 |       3 |  0      |
|      2000 | TF-IDF + LR          | QLoRA Qwen2.5-0.5B   |        -0.061  |                   2 |       3 |  0.1583 |
|      2000 | TF-IDF + LR          | SVD + LightGBM       |         0.0453 |                   3 |       3 |  0.0259 |
|      2000 | TF-IDF + LR          | Zero-shot Qwen2.5-3B |         0.0461 |                   3 |       3 |  0      |
|      2000 | Zero-shot Qwen2.5-3B | Few-shot Qwen2.5-3B  |         0.0365 |                   2 |       3 |  0.3975 |
|     10000 | DeBERTa-v3-base      | Few-shot Qwen2.5-3B  |         0.1722 |                   3 |       3 |  0      |
|     10000 | DeBERTa-v3-base      | QLoRA Qwen2.5-0.5B   |        -0.0202 |                   3 |       3 |  0.0001 |
|     10000 | DeBERTa-v3-base      | Zero-shot Qwen2.5-3B |         0.1356 |                   3 |       3 |  0      |
|     10000 | QLoRA Qwen2.5-0.5B   | Few-shot Qwen2.5-3B  |         0.1924 |                   3 |       3 |  0      |
|     10000 | QLoRA Qwen2.5-0.5B   | Zero-shot Qwen2.5-3B |         0.1559 |                   3 |       3 |  0      |
|     10000 | SVD + LightGBM       | DeBERTa-v3-base      |        -0.0475 |                   0 |       3 |  0.9525 |
|     10000 | SVD + LightGBM       | Few-shot Qwen2.5-3B  |         0.1247 |                   3 |       3 |  0      |
|     10000 | SVD + LightGBM       | QLoRA Qwen2.5-0.5B   |        -0.0677 |                   3 |       3 |  0.0002 |
|     10000 | SVD + LightGBM       | Zero-shot Qwen2.5-3B |         0.0881 |                   3 |       3 |  0      |
|     10000 | TF-IDF + LR          | DeBERTa-v3-base      |         0.0094 |                   2 |       3 |  0.3604 |
|     10000 | TF-IDF + LR          | Few-shot Qwen2.5-3B  |         0.1816 |                   3 |       3 |  0      |
|     10000 | TF-IDF + LR          | QLoRA Qwen2.5-0.5B   |        -0.0108 |                   3 |       3 |  0.0293 |
|     10000 | TF-IDF + LR          | SVD + LightGBM       |         0.0569 |                   0 |       3 |  0.42   |
|     10000 | TF-IDF + LR          | Zero-shot Qwen2.5-3B |         0.1451 |                   3 |       3 |  0      |
|     10000 | Zero-shot Qwen2.5-3B | Few-shot Qwen2.5-3B  |         0.0365 |                   2 |       3 |  0.3975 |
|     50000 | DeBERTa-v3-base      | Few-shot Qwen2.5-3B  |         0.1995 |                   3 |       3 |  0      |
|     50000 | DeBERTa-v3-base      | Zero-shot Qwen2.5-3B |         0.163  |                   3 |       3 |  0      |
|     50000 | SVD + LightGBM       | DeBERTa-v3-base      |        -0.0493 |                   1 |       3 |  0.102  |
|     50000 | SVD + LightGBM       | Few-shot Qwen2.5-3B  |         0.1502 |                   3 |       3 |  0      |
|     50000 | SVD + LightGBM       | Zero-shot Qwen2.5-3B |         0.1137 |                   3 |       3 |  0      |
|     50000 | TF-IDF + LR          | DeBERTa-v3-base      |         0.008  |                   0 |       3 |  0.8278 |
|     50000 | TF-IDF + LR          | Few-shot Qwen2.5-3B  |         0.2075 |                   3 |       3 |  0      |
|     50000 | TF-IDF + LR          | SVD + LightGBM       |         0.0573 |                   3 |       3 |  0.0104 |
|     50000 | TF-IDF + LR          | Zero-shot Qwen2.5-3B |         0.171  |                   3 |       3 |  0      |
|     50000 | Zero-shot Qwen2.5-3B | Few-shot Qwen2.5-3B  |         0.0365 |                   2 |       3 |  0.3975 |
