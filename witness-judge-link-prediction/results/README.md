# Results

Everything here was produced by `notebooks/XAI_Witness_Judge_Link_Prediction.ipynb`. All numbers are on the **test set**.

## `tables/`

| File | Contents |
|---|---|
| `test_results.csv` | Accuracy, precision, recall, F1, ROC-AUC and AP of the Witness–Judge model per dataset, plus the mean ± std over 3 seeds |
| `baselines.csv` | The same metrics for 8 baselines (CN, JC, AA, RA, PA, GCN, GraphSAGE, SEAL) on identical splits |
| `xai_results.csv` | Explanation metrics: sufficiency, necessity, sparsity, stability (with chance level) and fidelity |
| `posthoc_vs_proposed.csv` | Our model compared with GNNExplainer applied to SEAL |
| `isolation.csv` | The isolation test: discarded edges are deleted, rewired or injected, and we count how many outputs change |
| `ablations.csv` | Effect of removing or changing each component |
| `hyperparameter_search.csv` | All 8 configurations per dataset; the model was chosen by **validation** AUC only |

## `checkpoints/`

| File | Contents |
|---|---|
| `<Dataset>_witness_judge.pt` | Trained Witness and Judge weights, config, best epoch and seed |
| `<Dataset>_splits.npz` | The exact train / validation / test edges and negatives |

To load a checkpoint:

```python
import torch
ckpt = torch.load("results/checkpoints/Jazz_witness_judge.pt", map_location="cpu", weights_only=False)
print(ckpt.keys())
```

## `figures/`

| Figure | Shows |
|---|---|
| `datasets.png` | The five networks |
| `training_curves.png` | Loss and validation AUC over 25 epochs |
| `roc_pr_curves.png` | ROC and precision–recall curves |
| `confusion_matrices.png` | Confusion matrices on the test set |
| `explanation_audit.png` | One explanation, step by step |
| `isolation_test.png` | Our model versus leaky variants under the isolation test |
| `fidelity.png` | Fidelity of our model versus GNNExplainer |
| `xai_comparison.png` | All explanation metrics side by side |
| `mean_auc_all_models.png` | Mean AUC of all 9 methods |
| `comparison/*.png` | Per-dataset AUC, AP, F1 and balanced accuracy for 5 methods |
| `ablation.png` | Ablation results |
