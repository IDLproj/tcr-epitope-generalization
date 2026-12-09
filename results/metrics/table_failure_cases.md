## Epitopes where both models fail (AUROC below chance)

| peptide         |   seed |   dist_norm | dist_bin   |    n |   cnn |   esm |   esm_cnn |
|:----------------|-------:|------------:|:-----------|-----:|------:|------:|----------:|
| SEHDYQIGGYTEKW  |      2 |       0.643 | far        | 9538 | 0.217 | 0.25  |     0.202 |
| FLPFFSNVTWFHAI  |      0 |       0.571 | far        |  891 | 0.303 | 0.335 |     0.293 |
| FLPFFSNVTWFHAI  |      1 |       0.571 | far        |  891 | 0.384 | 0.353 |     0.429 |
| AYKTFPPTEPK     |      1 |       0.182 | near       | 1000 | 0.358 | 0.423 |     0.477 |
| VLPPLLTDEMIAQYT |      2 |       0.4   | mid        | 1999 | 0.408 | 0.446 |     0.501 |
| ILGLPTQTV       |      4 |       0.444 | mid        |  704 | 0.462 | 0.414 |     0.614 |
| FTISVTTEIL      |      4 |       0.5   | mid        |  593 | 0.46  | 0.475 |     0.502 |

7 of 157 epitope-seed points (4%), 6 distinct epitopes.


## Largest CNN advantage

| peptide     |   seed |   dist_norm | dist_bin   |    n |   cnn |   esm |   esm_cnn |   gap |
|:------------|-------:|------------:|:-----------|-----:|------:|------:|----------:|------:|
| EAAGIGILTV  |      4 |       0.1   | near       | 1525 | 0.805 | 0.53  |     0.812 | 0.275 |
| LLLDDFVEII  |      4 |       0.5   | mid        | 2832 | 0.626 | 0.375 |     0.564 | 0.251 |
| KAFSPEVIPMF |      0 |       0.091 | near       |  848 | 0.659 | 0.427 |     0.565 | 0.232 |
| FLNGSCGSV   |      3 |       0.444 | mid        | 7422 | 0.64  | 0.42  |     0.682 | 0.221 |
| GTSGSPIINR  |      2 |       0.1   | near       |  518 | 0.653 | 0.434 |     0.62  | 0.219 |
| FIAGLIAIV   |      0 |       0.5   | mid        |  611 | 0.632 | 0.414 |     0.593 | 0.217 |
| LLWNGPMAV   |      2 |       0.444 | mid        | 7498 | 0.564 | 0.351 |     0.491 | 0.213 |
| FIAGLIAIV   |      1 |       0.5   | mid        |  611 | 0.602 | 0.394 |     0.473 | 0.208 |


## Largest ESM-2 advantage

| peptide         |   seed |   dist_norm | dist_bin   |    n |   cnn |   esm |   esm_cnn |    gap |
|:----------------|-------:|------------:|:-----------|-----:|------:|------:|----------:|-------:|
| AMFWSVPTV       |      4 |       0.556 | far        |  545 | 0.4   | 0.571 |     0.616 | -0.171 |
| FRCPRRFCF       |      0 |       0.6   | far        |  795 | 0.535 | 0.684 |     0.524 | -0.149 |
| AYKTFPPTEPK     |      4 |       0.182 | near       | 1000 | 0.405 | 0.53  |     0.52  | -0.124 |
| FLPRVFSAV       |      1 |       0.444 | mid        | 2571 | 0.472 | 0.589 |     0.631 | -0.117 |
| CINGVCWTV       |      0 |       0.333 | mid        |  571 | 0.471 | 0.584 |     0.404 | -0.113 |
| YEQYIKWPWYI     |      3 |       0.182 | near       | 1594 | 0.463 | 0.574 |     0.515 | -0.111 |
| VLPPLLTDEMIAQYT |      0 |       0.4   | mid        | 1999 | 0.4   | 0.504 |     0.457 | -0.104 |
| ALSKGVHFV       |      4 |       0.444 | mid        |  510 | 0.491 | 0.581 |     0.503 | -0.09  |


## Rank correlations

| model               |   n_points |   rho_distance |   p_distance |   rho_sample_size |   p_sample_size |
|:--------------------|-----------:|---------------:|-------------:|------------------:|----------------:|
| CNN (full)          |        157 |         -0.183 |       0.022  |            -0.004 |          0.961  |
| ESM-2 MLP           |        157 |         -0.177 |       0.0269 |            -0.158 |          0.0485 |
| ESM-2 + CNN         |        157 |         -0.22  |       0.0056 |            -0.091 |          0.2587 |
| Logistic regression |        157 |          0.115 |       0.1518 |            -0.219 |          0.0059 |

