# Tests

CPU-only unit tests for the three features emphasized in the paper and top-level README.

| File | Feature under test |
| --- | --- |
| `test_trigger.py` | LB² backdoor trigger poisoners (`1xp`, `4xl`, `1xs`) — trigger is applied and target label is forced |
| `test_iad.py`     | IAD defense — influence vectors from attackers are separated from benign clients (cosine fallback always, PCA-DC when `sklearn` is available) |
| `test_models.py`  | Federated model distillation zoo — `ResNet10/12/34`, `MobileNetV2`, `ShuffleNet`, `VGG16` all produce `(B, num_classes)` logits on 32×32 input |

No GPU, no dataset download, no training.

## Setup

```bash
pip install -r requirements.txt
```

`scikit-learn` and `scipy` are optional; without them the PCA-DC path auto-skips.

## Run

From the repo root:

```bash
python -m unittest discover -s tests -v
```

Or a single feature:

```bash
python -m unittest -v tests.test_trigger
python -m unittest -v tests.test_iad
python -m unittest -v tests.test_models
```

Expected: `OK` (skipped=1 if `sklearn` is missing).
