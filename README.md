# IT Club AI/ML Program

My weekly tasks from the IT Club's 6-week AI/ML program. Each notebook starts with that week's task sheet and works through it: Python, NumPy and Pandas basics, data cleaning and visualization, a tuned decision tree, clustering with PCA, a PyTorch neural network on MNIST, and a final obesity-level prediction project with a written report.

## What is inside

| Notebook | Tasks |
| --- | --- |
| `week1.ipynb` | Basics of AI: library setup, a NumPy script, creating and filtering a Pandas table. |
| `week2.ipynb` | Iris dataset: summary statistics, Matplotlib and Seaborn plots, cleaning with imputation and scaling. |
| `week3.ipynb` | Decision tree classifier on the Wine dataset, default vs tuned model, with step-by-step documentation. |
| `week4.ipynb` | K-Means clustering on Iris and PCA to 2 components for visualization, with notes on the results. |
| `week5.ipynb` | A PyTorch neural network on MNIST, loss curves, and a grid over learning rates (0.01, 0.001, 0.0001) and batch sizes (32, 64, 128). |
| `week6.ipynb` | Final project: obesity level prediction on the Kaggle Obesity Prediction dataset (2,111 rows, 17 features) with a Random Forest, a Keras neural network with batch normalization and dropout, GridSearchCV tuning, and a final report. |

## Key results (from the saved notebook outputs)

- **Wine decision tree (week 3):** accuracy rose from 0.94 to 0.97 after tuning depth, split size and criterion.
- **MNIST (week 5):** 96.38% test accuracy; the best grid setting (learning rate 0.001, batch size 64) reached 96.55%.
- **Obesity prediction (week 6):** Random Forest 93.1% accuracy (94.96% best cross-validation accuracy after GridSearchCV), neural network 94.09% validation accuracy.

## Tech

Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, PyTorch, torchvision, TensorFlow / Keras, Jupyter.

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision tensorflow notebook
jupyter notebook
```

MNIST is downloaded into `data/` by torchvision (a copy is already committed). Week 6 reads `Datasets/Obesity prediction.csv`, which is not committed; download it from Kaggle (Obesity Prediction dataset) and place it there first.
