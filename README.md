# Machine-Learning

PRML (Pattern Recognition and Machine Learning) Assignment 2 — **Question 6: Coding Life in Lower
Dimensions**. PCA implemented from scratch and applied to two very different kinds of data: 8×8
digit images and 768-dimensional BERT word embeddings.

| File | Contents |
|---|---|
| [CS25M021 (1).ipynb](<CS25M021 (1).ipynb>) | The full solution — PCA, reconstruction, and embedding visualisation |
| [result1.png](result1.png) | Cumulative variance explained vs. number of principal components |
| [result2.png](result2.png) | 10 BERT word embeddings projected onto 2 principal components |

## The constraint

PCA is written **from scratch**. Only `numpy.linalg.eigh` is allowed for the eigendecomposition —
everything else is hand-rolled, including the parts NumPy would normally do for you:

- `compute_mean` — column-wise mean via explicit loops
- `mean_center` — element-by-element subtraction
- `compute_cov` — `XᵀX / N` directly (`numpy.cov` is explicitly disallowed)
- `sortegs` — selection sort of eigenvalues, carrying the eigenvector columns along, so components
  end up in descending order of variance
- `var` / `num_comps` — running cumulative variance ratio, and the first index crossing 90%

Projection and reconstruction are likewise written as triple-nested loops rather than matrix
products, matching the "from scratch" requirement.

## 6a — PCA on the image dataset

1797 images, 8×8 pixels, flattened to 64-dimensional vectors. After centering and eigendecomposing
the covariance matrix, the cumulative variance curve is plotted against component count.

**Result: 21 principal components are needed to explain ≥ 90% of the variance** — a reduction from
64 dimensions to 21 for a 10% loss of variance.

![Cumulative variance explained](result1.png)

The curve is steep early (the first 10 components already reach ~74%) and flattens hard after ~30,
which is the usual signature of data lying near a much lower-dimensional subspace.

## 6b — Reconstruction error vs. number of dimensions

Each image is projected down to `M` components and then reconstructed back into 64-D via
`X̂ = Z·Wᵀ + mean`, with MSE measured against the original:

| M | MSE |
|---|---|
| 2 | 858.94 |
| 4 | 616.19 |
| 8 | 391.79 |
| 16 | 180.94 |

Error falls monotonically as `M` grows, roughly halving between M=4 and M=16. There is no minimum
to find — MSE decreases all the way to `M = D` — so choosing an optimal `d̂` is about where the
returns stop justifying the extra dimensions, which lines up with the knee of the 6a variance curve
rather than with the MSE table alone.

## 6c — PCA on BERT word embeddings

The same PCA code is applied to 768-dimensional BERT embeddings for 10 words, reduced to `M = 2`
for plotting.

**The two components capture 45.47% of the variance** — remarkably high for 768 → 2, and the
reason the resulting scatterplot is readable at all.

![Word embeddings in 2D](result2.png)

The visualisation shows semantically related words landing near each other despite PCA knowing
nothing about meaning:

- **People / kinship**, all on the left: `king`, `queen`, `man`, `woman`, `mother`, `father` —
  with the royal pair (`king`, `queen`) sitting together at the top, clearly separated from the
  parental pair (`mother`, `father`) at the bottom.
- **Nature / food**, all on the right: `apple`, `banana`, `monkey`, `tree`.

PC1 separates the two groups almost perfectly, and within the left cluster PC2 orders words by
role. That structure was already present in the 768-D embedding space; PCA just found the plane
that makes it visible — which is the point of the question.

## Running it

The notebook is written for **Google Colab** and mounts Google Drive. Paths point at
`/content/drive/MyDrive/PRML assignment 2/`:

- `Data.npz` — the 1797 × 64 image matrix
- `prml_asst_2_word_embeddings.txt` — one word per line, followed by its 768 floats

Update those two paths (or drop the `drive.mount` calls and use local paths) before running.
Dependencies are just `numpy` and `matplotlib`.

**Note on runtime:** the loop-based projection and reconstruction are O(N·D·M) in pure Python and
are noticeably slow on the 1797 × 64 dataset — this is deliberate, per the from-scratch
requirement, not an oversight.
