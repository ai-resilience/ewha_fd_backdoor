# The code implementations for the paper titiled "Backdoor Attacks and Defenses in Distillation-based Federated Learning"



The current code is implemented for CIFAR-10 and the proposed attack and defense, LB² and IAD.

In support of open science, we will release the full implementation including other attacks and defense baselines to an open-source.




## Project Structure

```
fedmd_backdoor/
├── main/
│   └── main.py              # Main training script
├── Dataset/
│   ├── datasets.py          # Dataset implementations
│   ├── utils.py             # Dataset utilities
│   ├── cifar.py             # CIFAR dataset handlers
│   └── init_dataset.py     # Dataset initialization
├── Network/
│   ├── Models_Def/          # Model definitions
│   │   ├── resnet.py
│   │   ├── mobilnet_v2.py
│   │   ├── shufflenet.py
│   │   └── vgg.py
│   └── pretrain.py         # Pre-training utilities
├── expert/                  # Expert model checkpoints
├── shadow_expert/           # Shadow model checkpoints
├── test/                    # Test results and analysis
├── Logs/                    # Training logs
└── loss.py                  # Loss function definitions
```

## Installation
### Setup

1. Clone the repository:
```bash
git clone "[INSERT_CLONE_PATH]"
cd 26icml_fd_backdoor
```

2. Create conda environment from the provided file:
```bash
conda env create -f feddistill.yaml
conda activate feddistill
```

Or install dependencies manually:
```bash
pip install -r requirements.txt
```

## Usage

### Basic examples

Run the LR^2 without defenses with 40% malicious clients:

```bash
PYTHONPATH=. python main/main.py --private_dataset cifar10 --aggr no --n_participants 10 --seed 1 -bs 128 --outlier_weight 1 --n_attacker 4
```

Run the LR^2 with IAD defenses with 40% malicious clients:

```bash
PYTHONPATH=. python main/main.py --private_dataset cifar10 --aggr iad --n_participants 10 --seed 1 -bs 128 --outlier_weight 1 --n_attacker 4
```
