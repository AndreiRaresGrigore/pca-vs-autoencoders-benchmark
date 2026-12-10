# PCA vs Autoencoders: Does Dimensionality Reduction Help?

**A controlled benchmark of linear (PCA) and non-linear (autoencoder) dimensionality reduction across three machine learning tasks:** K-Means clustering, neural-network regression and CNN image classification. Every model is trained three times, on the original features, on the PCA space and on the autoencoder latent space. The architecture and hyperparameters stay the same, so any difference comes from the representation alone.

📄 [Full report (PDF)](docs/report.pdf) · 🧠 [Model architectures](src/)

| Original vs PCA reconstruction (128-D) | Original vs autoencoder reconstruction (128-D) |
|:---:|:---:|
| <img src="figures/cifar_pca_reconstructions.png" width="420"> | <img src="figures/cifar_autoencoder_reconstructions.png" width="420"> |

## Results at a glance

| Task | Dataset | Model | Best representation | Headline result |
|---|---|---|---|---|
| Clustering | Bank Marketing | K-Means | **Autoencoder** | Silhouette 0.54, vs. 0.16 on original features |
| Regression | Diamonds (54k) | Feedforward NN (Keras) | **PCA** | **R² = 0.961**, RMSE 791, best of the three |
| Classification | CIFAR-10 (60k images) | CNN (PyTorch) | **Original images** | Accuracy 0.57, macro AUC 0.91 |

**Main takeaway:** no representation wins everywhere. Dimensionality reduction helps when it removes noise, as in clustering and tabular regression. It hurts when the model needs the spatial structure that a CNN exploits, as in image classification.

## Experimental design

```mermaid
flowchart LR
    D["Dataset<br/>clean, encode, standardize<br/>train / val / test split"] --> O["Original features"]
    D --> P["PCA<br/>fit on train only"]
    D --> A["Autoencoder<br/>trained on train only"]
    P --> S["Same latent size<br/>for PCA and AE"]
    A --> S
    O --> M["Same model, same hyperparameters<br/>K-Means / FNN / CNN"]
    S --> M
    M --> E["Compare: quality metrics,<br/>generalization, training time"]
```

- **No information leakage:** PCA and the autoencoders are fitted on the training data only, then applied to validation and test.
- **Fair comparison:** PCA and the autoencoder reduce each dataset to the **same latent dimensionality** (128 for CIFAR-10).
- **Fully connected autoencoders** for tabular data, and a **convolutional autoencoder** for images ([architecture](src/models_pytorch.py)).

## 1 · Clustering: Bank Marketing (K-Means)

The number of clusters is chosen by cross-validation on each representation; **k = 4** is selected in all three cases.

| Representation | Silhouette (k = 4) |
|---|---:|
| Original | 0.157 |
| PCA | 0.203 |
| **Autoencoder** | **0.539** |

<p align="center"><img src="figures/kmeans_test_assignments.png" width="820" alt="Cluster assignments on the test set"></p>

The autoencoder latent space separates the clients into compact, well-separated groups, and the same structure holds on the **test set**.

## 2 · Regression: Diamonds price (feedforward network)

| Representation | Test MSE | RMSE | MAE | R² | MAPE | Train time |
|---|---:|---:|---:|---:|---:|---:|
| Original | 852,248 | 923 | 509 | 0.946 | 11.90% | 103 s |
| **PCA** | **625,738** | **791** | **454** | **0.961** | **11.87%** | 106 s |
| Autoencoder | 1,036,877 | 1,018 | 521 | 0.935 | 13.51% | 99 s |

PCA gives the best fit: it explains **96% of the variance** in price, with a typical absolute error of about $454. **Carat** is by far the most important predictor (0.62), followed by the diamond's width (`y`, 0.27) and clarity.

<p align="center"><img src="figures/regression_feature_importance.png" width="520" alt="Feature importance for diamond price"></p>

## 3 · Classification: CIFAR-10 (CNN)

| Representation | CV accuracy | Test accuracy | Precision | Recall | F1 | Macro AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original** | **0.465** | **0.573** | **0.582** | **0.573** | **0.568** | **0.912** | 14.1 s |
| PCA | 0.385 | 0.438 | 0.436 | 0.438 | 0.427 | 0.855 | 9.1 s |
| Autoencoder | 0.332 | 0.397 | 0.401 | 0.397 | 0.389 | 0.830 | 9.2 s |

| ROC curves | Confusion matrices |
|:---:|:---:|
| <img src="figures/cifar_roc_curves.png" width="360"> | <img src="figures/cifar_confusion_matrices.png" width="520"> |

Reducing the images to 128 dimensions cuts training time by **about 35%**, but it costs 13–18 accuracy points, because the CNN loses the spatial structure it relies on. The CNN is trained for a few epochs only, so the absolute accuracy is low for CIFAR-10. The study is about the **relative** effect of each representation, not about state-of-the-art accuracy.

<details>
<summary>More figures: learning curves, generalization gap, cluster projections</summary>

<img src="figures/cnn_learning_curves.png" width="820">
<img src="figures/regression_learning_curves.png" width="820">
<img src="figures/cifar_cv_vs_test_f1.png" width="600">
<img src="figures/kmeans_projections.png" width="700">
<img src="figures/kmeans_silhouette_and_sizes.png" width="700">
</details>

## Limitations

- **k was searched only in the range 2–4**, and the best value is at the edge of the range, so a larger k might fit better.
- **Silhouette scores computed in different spaces are not fully comparable.** A compact autoencoder space naturally yields higher values, so the clustering comparison is indicative.
- **The CNN was trained for few epochs.** Longer training would raise all three accuracies.

## Repository

```
├── docs/report.pdf          # Full report: method, equations, results
├── src/models_pytorch.py    # ConvAutoencoder + CNNClassifier (CIFAR-10)
├── src/models_keras.py      # Feedforward network for regression (Diamonds)
└── figures/                 # All result figures
```

## Tech stack

Python · PyTorch · Keras / TensorFlow · scikit-learn · NumPy · pandas · Matplotlib

## Skills demonstrated

`Dimensionality reduction` · `PCA` · `Autoencoders` · `Representation learning` · `Deep learning` · `CNN` · `Unsupervised learning (K-Means)` · `Regression` · `Image classification` · `Experimental design` · `PyTorch` · `Keras`

## Authors

**Andrei Rares Grigore** · **Michele Leigheb**
