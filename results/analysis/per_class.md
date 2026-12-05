## Per-class precision / recall / F1 (largest training size per method, seed 0)


### TF-IDF + LR (n=50,000)

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.93  |    0.852 | 0.889 |      1055 |
| Debt collection                    |       0.707 |    0.779 | 0.741 |       263 |
| Credit card                        |       0.723 |    0.787 | 0.754 |       202 |
| Checking or savings account        |       0.813 |    0.879 | 0.845 |       198 |
| Mortgage                           |       0.809 |    0.884 | 0.844 |        86 |
| Money transfer or virtual currency |       0.672 |    0.703 | 0.687 |        64 |
| Vehicle loan or lease              |       0.632 |    0.706 | 0.667 |        51 |
| Student loan                       |       0.827 |    0.878 | 0.851 |        49 |
| Payday or personal loan            |       0.462 |    0.562 | 0.507 |        32 |

### SVD + LightGBM (n=50,000)

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.902 |    0.886 | 0.894 |      1055 |
| Debt collection                    |       0.705 |    0.726 | 0.715 |       263 |
| Credit card                        |       0.712 |    0.757 | 0.734 |       202 |
| Checking or savings account        |       0.724 |    0.808 | 0.764 |       198 |
| Mortgage                           |       0.805 |    0.814 | 0.809 |        86 |
| Money transfer or virtual currency |       0.548 |    0.531 | 0.54  |        64 |
| Vehicle loan or lease              |       0.738 |    0.608 | 0.667 |        51 |
| Student loan                       |       0.82  |    0.837 | 0.828 |        49 |
| Payday or personal loan            |       0.467 |    0.219 | 0.298 |        32 |

### DeBERTa-v3-base (n=50,000)

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.935 |    0.843 | 0.886 |      1055 |
| Debt collection                    |       0.684 |    0.791 | 0.734 |       263 |
| Credit card                        |       0.713 |    0.812 | 0.759 |       202 |
| Checking or savings account        |       0.81  |    0.864 | 0.836 |       198 |
| Mortgage                           |       0.789 |    0.872 | 0.829 |        86 |
| Money transfer or virtual currency |       0.717 |    0.672 | 0.694 |        64 |
| Vehicle loan or lease              |       0.617 |    0.725 | 0.667 |        51 |
| Student loan                       |       0.957 |    0.918 | 0.938 |        49 |
| Payday or personal loan            |       0.381 |    0.5   | 0.432 |        32 |

### QLoRA Qwen2.5-0.5B (n=10,000)

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.87  |    0.936 | 0.902 |      1055 |
| Debt collection                    |       0.852 |    0.589 | 0.697 |       263 |
| Credit card                        |       0.72  |    0.762 | 0.74  |       202 |
| Checking or savings account        |       0.813 |    0.859 | 0.835 |       198 |
| Mortgage                           |       0.848 |    0.907 | 0.876 |        86 |
| Money transfer or virtual currency |       0.729 |    0.547 | 0.625 |        64 |
| Vehicle loan or lease              |       0.688 |    0.647 | 0.667 |        51 |
| Student loan                       |       0.936 |    0.898 | 0.917 |        49 |
| Payday or personal loan            |       0.5   |    0.375 | 0.429 |        32 |

### Zero-shot Qwen2.5-3B

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.866 |    0.823 | 0.844 |      1055 |
| Debt collection                    |       0.778 |    0.346 | 0.479 |       263 |
| Credit card                        |       0.468 |    0.822 | 0.596 |       202 |
| Checking or savings account        |       0.859 |    0.646 | 0.738 |       198 |
| Mortgage                           |       0.414 |    0.953 | 0.577 |        86 |
| Money transfer or virtual currency |       0.545 |    0.656 | 0.596 |        64 |
| Vehicle loan or lease              |       0.633 |    0.373 | 0.469 |        51 |
| Student loan                       |       0.737 |    0.571 | 0.644 |        49 |
| Payday or personal loan            |       0.294 |    0.312 | 0.303 |        32 |

### Few-shot Qwen2.5-3B

| class                              |   precision |   recall |    f1 |   support |
|:-----------------------------------|------------:|---------:|------:|----------:|
| Credit reporting                   |       0.848 |    0.86  | 0.854 |      1055 |
| Debt collection                    |       0.647 |    0.293 | 0.403 |       263 |
| Credit card                        |       0.503 |    0.752 | 0.603 |       202 |
| Checking or savings account        |       0.782 |    0.561 | 0.653 |       198 |
| Mortgage                           |       0.451 |    0.919 | 0.605 |        86 |
| Money transfer or virtual currency |       0.495 |    0.703 | 0.581 |        64 |
| Vehicle loan or lease              |       0.571 |    0.235 | 0.333 |        51 |
| Student loan                       |       0.769 |    0.612 | 0.682 |        49 |
| Payday or personal loan            |       0.167 |    0.219 | 0.189 |        32 |
