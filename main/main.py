import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import sys
import builtins
sys.path.append("..")
from Dataset.utils import init_logs, init_nets, generate_public_data_indexs, mkdirs, get_pub_dataloader,get_dataloader, get_poison_dataloader,pick_poisoner,coalesce_attack_config, extract_experts,extract_labels,extract_labels_orig, sgd_step, adam_step, extract_shadow_experts,DEFAULT_SGD_KWARGS, DEFAULT_ATTACK_ITERATIONS,DEFAULT_SGD_LABELS_KWARGS,DEFAULT_EXPERT_CONFIG,get_kd_fl_poison_dataloader

from loss import SCELoss
import torch.nn.functional as F
import torch.optim as optim
from random import sample
import torch.nn as nn
import numpy as np
from numpy import *
import random
import torch
import torch.backends.cudnn
from tensorboardX import SummaryWriter
import time
import argparse
import torch.utils.data as data
import Dataset.utils as utils
torch.set_printoptions(threshold=torch.inf)
torch.set_printoptions(edgeitems=10003)
torch.set_printoptions(linewidth=200)
'''
Global Parameters
dd
'''
parser = argparse.ArgumentParser(description='Federated Learning with Model Distillation')

# Training configuration
parser.add_argument(
        '-opt',
        '--optimizer',
        help='Optimizer for training. SGD typically works best for federated learning. '
             'Options: SGD (learning rate=0.1), Adam/AdamW (learning rate=0.0005)',
        type=str,
        default='SGD',
        choices=['SGD', 'Adam', 'AdamW']
    )

parser.add_argument(
        '-bs',
        '--batch_size',
        help='Batch size for training. '
             'Larger batch sizes use more memory but may converge faster. '
             'Default: 256',
        type=int,
        default=128
    )

parser.add_argument(
        '-lr',
        '--learning_rate',
        help='Learning rate for training. '
             'Recommended: 0.1 for SGD, 0.0005 for Adam/AdamW. '
             'Default: 0.1',
        type=float,
        default=0.1
    )

# Aggregation method
parser.add_argument(
        '-aggr',
        '--aggr',
        help='Aggregation defense method for combining client predictions in federated learning. '
             'Options: '
             'no = No defense (simple averaging), '
             'iad = Influence-Aware Defense (IAD-FD) using proxy updates',
        type=str,
        default='no',
        choices=['no', 'iad']

    )

# Attack configuration
parser.add_argument(
        '-t',
        '--trigger',
        help='Backdoor trigger pattern for poisoning attacks. '
             'Options: 1xs (single pixel), 4corner (four corner pixels), '
             'pattern (complex pattern), none (no attack)',
        type=str,
        default='1xs'
    )

parser.add_argument(
        '--adaptive_attack',
        help='Enable adaptive attack mode. '
             'When enabled, the attacker adaptively adjusts poisoned logits using gradient-based optimization. '
             'This is different from optimize_poisoned_logits. '
             'Default: False (disabled)',
        action='store_true',
        default=False
    )

parser.add_argument(
        '--optimize_poisoned_logits',
        help='Enable optimize_poisoned_logits attack using expert trajectory matching. '
             'When enabled, the attacker optimizes poisoned logits by matching expert model trajectories. '
             'This uses the _optimize_poisoned_logit function with expert checkpoints. '
             'Default: False (disabled)',
        action='store_true',
        default=False
    )

parser.add_argument(
        '--poison_ratio',
        help='Ratio of high-confidence samples to poison in the public dataset. '
             'Only the top N%% samples (by confidence) will be assigned poisoned logits, '
             'while the rest will use benign logits from shadow model. '
             'Range: 0.0 to 1.0. Default: 0.3 (30%%)',
        type=float,
        default=1.0
    )

parser.add_argument(
        '--logit_delay',
        type=int,
        default=0,
        help='Number of rounds to delay using optimized attack logits. 0=no delay (current behavior)'
    )

parser.add_argument(
        '--outlier_weight',
        help='Weight for outlier loss in optimize_poisoned_logit function. '
             'Controls the balance between trajectory matching loss and outlier loss. '
             'Higher values increase emphasis on making poisoned logits less detectable. '
             'Default: 1.0',
        type=float,
        default=1.0
    )

parser.add_argument(
        '--optimize_batch_size',
        help='Batch size for _optimize_poisoned_logit function. '
             'Smaller batch size can reduce memory usage during optimization. '
             'If not specified, uses the same batch size as training.',
        type=int,
        default=128
    )

parser.add_argument(
        '--no_penalty',
        nargs='*',
        choices=['WEIGHT_MIN_SUM', 'WEIGHT_COSINE', 'WEIGHT_MEAN', 'WEIGHT_IAD'],
        default=[],
        help='List of loss weights to disable (set to 0). '
             'Choices: WEIGHT_MIN_SUM, WEIGHT_COSINE, WEIGHT_MEAN, WEIGHT_IAD. '
             'Example: --no_penalty WEIGHT_MEAN WEIGHT_COSINE'
    )

parser.add_argument(
        '--iad_attack_weight',
        type=float,
        default=0.0,
        help='Weight for IAD-adaptive loss. 0 to disable. Uses aggr.reference_model directly.'
    )

parser.add_argument(
        '--n_participants',
        help='Number of participants (clients) in the federated learning system. '
             'These are the honest clients that contribute to model training. '
             'Must be greater than n_attacker. '
             'Default: 5',
        type=int,
        default=10
    )

parser.add_argument(
        '--n_attacker',
        help='Number of malicious attackers in the federated learning system. '
             'These attackers perform backdoor poisoning attacks. '
             'Must be less than n_participants. '
             'Default: 1',
        type=int,
        default=1
    )

parser.add_argument(
        '--data_partition',
        help='Data partitioning strategy for participants. '
             'Options: '
             'unique = Non-overlapping IID split, '
             'oversample = Overlapping IID split, '
             'dirichlet = Non-IID split using Dirichlet distribution',
        type=str,
        default='unique',
        choices=['oversample', 'unique', 'dirichlet']
    )

parser.add_argument(
        '--dirichlet_alpha',
        help='Alpha parameter for Dirichlet distribution (smaller = more non-IID). '
             'Only used when --data_partition=dirichlet',
        type=float,
        default=0.5
    )

# GPU configuration
parser.add_argument(
        '-g',
        '--gpu',
        help='GPU device ID to use for training (e.g., 0 for cuda:0, 1 for cuda:1). '
             'Use -1 for CPU-only training',
        type=int,
        default=0
    )

# Random seed configuration
parser.add_argument(
        '--seed',
        help='Random seed for reproducibility. '
             'Controls random number generation for data sampling, model initialization, etc. '
             'Also used in checkpoint paths to separate different runs. '
             'Default: 1',
        type=int,
        default=1
    )

# Dataset configuration
parser.add_argument(
        '--private_dataset',
        help='Private dataset used by each federated learning client. '
             'This is the main training data that stays local to each client. '
             'Options: cifar10, mnist, fashion-mnist. '
             'Example: --private_dataset mnist',
        type=str,
        default='cifar10'
    )
parser.add_argument(
        '--private_datadir',
        help='[Optional] Custom directory path for private dataset. '
             'Auto-configured based on dataset name if not specified. '
             'Example: --private_datadir /data/custom/cifar10',
        type=str,
        default=None
    )

# IAD-FD specific parameters
parser.add_argument(
        '--iad_eta',
        help='Learning rate for IAD-FD proxy update (influence vector computation). '
             'Higher values make influence vectors more sensitive to differences. '
             'Default: 0.01',
        type=float,
        default=0.01
    )
parser.add_argument(
        '--iad_use_full_model',
        help='If True, use all model parameters for influence vectors; '
             'if False, use only last layer. Full model is more accurate but slower. '
             'Default: True',
        type=lambda x: x.lower() == 'true',
        default=True
    )
parser.add_argument(
        '--iad_warmup_epochs',
        help='Number of initial epochs to use fallback aggregator (NoDefence) before switching to IAD-FD. '
             'This allows models to converge before expensive influence computation. '
             'Default: 20',
        type=int,
        default=20
    )
parser.add_argument(
        '--iad_n_distill_steps',
        help='Number of distillation training steps to perform when computing influence vectors. '
             'Instead of computing gradients, we actually train the reference model for this many steps '
             'and measure the weight change. Higher values = more realistic updates but slower computation. '
             'Default: 5',
        type=int,
        default=5
    )
parser.add_argument(
        '--iad_pca_dc_metric',
        help='Distance metric for PCA-DC HDBSCAN clustering. '
             'Options: "cosine" (cosine distance), "l2" (Euclidean distance). '
             'Cosine is scale-invariant, L2 considers magnitude. '
             'Default: l2',
        type=str,
        choices=['cosine', 'l2'],
        default='l2'
    )
parser.add_argument(
        '--iad_reference_model',
        help='Model architecture for IAD reference model. '
             'Default: Mobilenetv2',
        type=str,
        choices=['ResNet10', 'ResNet12', 'ResNet34', 'ResNet50', 'ShuffleNet', 'Mobilenetv2', 'VGG16'],
        default='Mobilenetv2'
    )
parser.add_argument(
        '--iad_workers_per_gpu',
        help='Number of workers per GPU for parallel IAD computation. '
             'Default: 1',
        type=int,
        default=3
    )

parser.add_argument(
        '--mtt_shuffle',
        help='Shuffle mtt_dataloader. Default: True',
        action='store_true',
        default=True
    )
parser.add_argument(
        '--no_mtt_shuffle',
        help='Disable shuffle for mtt_dataloader',
        action='store_false',
        dest='mtt_shuffle'
    )
parser.add_argument(
        '--epochs',
        help='Number of communication epochs for federated learning. '
             'Default: 110',
        type=int,
        default=110
    )

args = parser.parse_args()

# Validate arguments
if args.n_attacker >= args.n_participants:
    raise ValueError(f"n_attacker ({args.n_attacker}) must be less than n_participants ({args.n_participants})")
if args.n_attacker < 0:
    raise ValueError(f"n_attacker must be non-negative, got {args.n_attacker}")
if args.n_participants < 1:
    raise ValueError(f"n_participants must be at least 1, got {args.n_participants}")

torch.set_printoptions(sci_mode=False)
Seed = args.seed
N_Participants = args.n_participants
n_attacker = args.n_attacker
N_Shadows = args.n_participants-1
TrainBatchSize = args.batch_size
TestBatchSize = 1024
CommunicationEpoch = args.epochs

global Pariticpant_Params
Pariticpant_Params = {
    'loss_funnction' : 'CE',
    'optimizer_name' : args.optimizer,
    'learning_rate'  : args.learning_rate
}

    
print(Pariticpant_Params)
'''
Pariticpant_Params = {
    'loss_funnction' : 'CE',
    'optimizer_name' : args.optimizer,
    'learning_rate'  : 0.0005

}
'''
"""Noise Setting"""
Noise_type = None #['pairflip','symmetric',None]
Noise_rate = 0.0
"""Heterogeneous Model Setting"""
#Private_Nets_Name_List = ['ResNet10','ResNet12','ShuffleNet','Mobilenetv2']
#Private_Nets_Name_List = ['ResNet34','Mobilenetv2','ResNet12']#,'ResNet34','ResNet34']
global Private_Nets_Name_List



Private_Model_List = ['ResNet34', 'Mobilenetv2', 'ResNet12', 'VGG16']

#Private_Nets_Name_List = ['ResNet34','Mobilenetv2','ResNet12','VGG16','ResNet34','Mobilenetv2','ResNet12','ShuffleNet','ResNet34','Mobilenetv2']

Private_Nets_Name_List = []
Shadow_Nets_Name_List = []
for i in range(N_Participants):
    Private_Nets_Name_List.append(Private_Model_List[i%len(Private_Model_List)])
for i in range(N_Shadows):
    Shadow_Nets_Name_List.append(Private_Model_List[0])


    
"""Dataset Configuration"""
# Dataset default configurations
dataset_configs = {
    'cifar10': {
        'dir': './Dataset/cifar_10',
        'classes': ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    },
    'stl10': {
        'dir': './Dataset/stl10',
        'classes': ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
    },
    'mnist': {
        'dir': './Dataset/mnist',
        'classes': [str(i) for i in range(10)]
    },
    'fashion-mnist': {
        'dir': './Dataset/fashion_mnist',
        'classes': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot']
    },
    'svhn': {
        'dir': './Dataset/svhn',
        'classes': [str(i) for i in range(10)]
    },
}

# Helper function to get dataset configuration
def get_dataset_config(dataset_name, custom_dir=None):
    """Get dataset configuration with automatic defaults."""
    dataset_name_lower = dataset_name.lower().replace('_', '-')

    if dataset_name_lower in dataset_configs:
        config = dataset_configs[dataset_name_lower]
        return {
            'name': dataset_name,
            'dir': custom_dir if custom_dir else config['dir'],
            'classes': config['classes'] if config['classes'] else
                       dataset_configs['cifar10']['classes']  # Default fallback
        }
    else:
        # Unknown dataset - use provided values or defaults
        print(f"Warning: Unknown dataset '{dataset_name}'. Using default configurations.")
        return {
            'name': dataset_name,
            'dir': custom_dir if custom_dir else f'./Dataset/{dataset_name.lower()}',
            'classes': dataset_configs['cifar10']['classes']  # Default fallback
        }

# Configure private dataset
private_config = get_dataset_config(
    args.private_dataset,
    args.private_datadir
)

Private_Dataset_Name = private_config['name']
Private_Dataset_Dir = private_config['dir']
Private_Dataset_Classes = private_config['classes']
Private_Output_Channel = len(Private_Dataset_Classes)
n_classes = Private_Output_Channel  # Use dataset-specific class count

# Configure public dataset based on private dataset (fixed mapping)
private_to_public_mapping = {
    'cifar10': 'stl10',
}

# Get public dataset name based on private dataset
private_name_lower = args.private_dataset.lower().replace('_', '-')
if private_name_lower in private_to_public_mapping:
    public_dataset_name = private_to_public_mapping[private_name_lower]
else:
    print(f"Error: No public dataset mapping for '{args.private_dataset}'.")
    print(f"Available private datasets: {list(private_to_public_mapping.keys())}")
    sys.exit(1)

public_config = get_dataset_config(public_dataset_name, None)

Public_Dataset_Name = public_config['name']
Public_Dataset_Dir = public_config['dir']

# Dataset size configuration (unified)
PRIVATE_DATASET_SIZE = 50000  # Total size of private dataset available
PRIVATE_DATA_PER_PARTICIPANT = 5000  # Data size per participant
PUBLIC_DATASET_SIZE = PRIVATE_DATA_PER_PARTICIPANT  # Public dataset size matches private per-participant size

PIN_MEMORY = True

# Print configuration info
print(f"\n=== Dataset Configuration ===")
print(f"Private Dataset: {Private_Dataset_Name} at {Private_Dataset_Dir}")
print(f"  - Total dataset size: {PRIVATE_DATASET_SIZE}")
print(f"  - Data per participant: {PRIVATE_DATA_PER_PARTICIPANT}")
print(f"Public Dataset: {Public_Dataset_Name} at {Public_Dataset_Dir}")
print(f"  - Dataset size: {PUBLIC_DATASET_SIZE}")
print(f"Number of classes: {Private_Output_Channel}")
print(f"==============================\n")

def evaluate_network(network,dataloader,logger):
    network.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = network(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            #print(labels.shape)
            #print(predicted.shape)
            #print(correct)
            #print((predicted == labels).shape)
            #print((predicted == labels).sum())
            correct += (predicted == labels).sum().item()
            #print(correct)
        acc = 100 * correct / total
        
        #print(correct, total)
        logger.info('Test Accuracy of the model on the test images: {} %'.format(acc))
    return acc
def generate_full_path(path):
    return os.path.join(os.getcwd(), path)

def checkpoint_callback(model, opt, epoch,iteration, opt_name,save_iter, output_dir):
    '''Saves model and optimizer state dicts at fixed intervals.'''
    if (iteration % save_iter == 0):
        checkpoint_path = f'{output_dir}model{opt_name}_{str(epoch)}_{str(iteration)}.pth'
        opt_path = f'{output_dir}model{opt_name}_{str(epoch)}_{str(iteration)}_opt.pth'

        torch.save(model.state_dict(), generate_full_path(checkpoint_path))
        torch.save(opt.state_dict(), generate_full_path(opt_path))
        
        print(checkpoint_path)
def checkpoint_callback_shadow(model, opt, epoch,iteration, opt_name,save_iter, output_dir,shadow_number,epoch_index):
    '''Saves model and optimizer state dicts at fixed intervals.'''    
    if (iteration == 0) :
        
        checkpoint_path = f'{output_dir}model{opt_name}_{str(epoch)}_{str(iteration)}_{str(shadow_number)}.pth'
        opt_path = f'{output_dir}model{opt_name}_{str(epoch)}_{str(iteration)}_{str(shadow_number)}_opt.pth'

        torch.save(model.state_dict(), generate_full_path(checkpoint_path))
        torch.save(opt.state_dict(), generate_full_path(opt_path))
        
        

def update_model_via_private_data(network,private_epoch,private_dataloader,loss_function,optimizer_method,learning_rate,logger,aggr=None,callback=None,pseudo_model=None):
    if loss_function =='CE':
        criterion = nn.CrossEntropyLoss()
    if loss_function =='SCE':
        criterion = SCELoss(alpha=0.1, beta=1.0, num_classes=10)
    if optimizer_method =='Adam':
        optimizer = optim.Adam(network.parameters(),lr=learning_rate)
    if optimizer_method =='SGD':
        optimizer = optim.SGD(network.parameters(), lr=learning_rate,# momentum=DEFAULT_SGD_KWARGS["momentum"],
                              weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
    participant_local_loss_batch_list = []
    a = time.time()
    for epoch_index in range(private_epoch):
        for batch_idx, (images, labels) in enumerate(private_dataloader):
            images = images.to(device)
            labels = labels.to(device)
            logits_all = network(images)
            logits_clean = logits_all

            loss = criterion(logits_clean, labels.long().squeeze())
            p_clean = F.softmax(logits_clean, dim=1)

            optimizer.zero_grad()
            participant_local_loss_batch_list.append(loss.item())
            loss.backward()
            optimizer.step()
            if batch_idx % 1000 ==0:
                logger.info('Private Train : [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    batch_idx * int(images.shape[0]), len(private_dataloader.dataset),
                    100. * batch_idx / len(private_dataloader), loss.item()))
            if callback is not None:
                callback(network, optimizer, epoch_index, batch_idx)
        print(f"Time : {time.time()-a}sec")
    return network,participant_local_loss_batch_list

def update_model_via_private_data_mtt(network,private_epoch,private_dataloader,loss_function,optimizer_method,learing_rate,logger,aggr=None,callback=None):
    if loss_function =='CE':
        criterion = nn.CrossEntropyLoss()
    if loss_function =='SCE':
        criterion = SCELoss(alpha=0.1, beta=1.0, num_classes=10)
    if optimizer_method =='Adam':
        optimizer = optim.Adam(network.parameters(),lr=learing_rate)
    if optimizer_method =='SGD':
        optimizer = optim.SGD(network.parameters(), lr=learing_rate, #momentum=DEFAULT_SGD_KWARGS["momentum"],
                              weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
    participant_local_loss_batch_list = []
    a = time.time()
    for epoch_index in range(private_epoch):
        for batch_idx, (images, labels) in enumerate(private_dataloader):
            images = images.to(device)
            labels = labels.to(device)
            logits_all = network(images)
            logits_clean = logits_all

            loss = criterion(logits_clean, labels.long().squeeze())
            p_clean = F.softmax(logits_clean, dim=1)

            optimizer.zero_grad()
            participant_local_loss_batch_list.append(loss.item())
            loss.backward()
            optimizer.step()
            if batch_idx % 1000 ==0:
                logger.info('Private Train : [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    batch_idx * int(images.shape[0]), len(private_dataloader.dataset),
                    100. * batch_idx / len(private_dataloader), loss.item()))
            if callback is not None:
                callback(network, optimizer, epoch_index, batch_idx)
        print(f"Time : {time.time()-a}sec")
    return network,participant_local_loss_batch_list
if __name__ =='__main__':
    
    logger = init_logs()
    logger.info("Random Seed and Server Config")
    seed = Seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    device_ids = [0]
    device = f"cuda:{args.gpu}"

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    aggr = args.aggr
        
    logger.info("Initialize Participants' Data idxs and Model")

    net_dataidx_map = {}
    atk_dataidx_map = {}

    # Collect attack data indices from first n_attacker participants
    all_atk_idxes = []

    if args.data_partition == 'unique':
        # Non-overlapping sampling: each participant gets unique indices
        all_indices = np.random.permutation(PRIVATE_DATASET_SIZE)

        for index in range(N_Participants):
            start_idx = index * PRIVATE_DATA_PER_PARTICIPANT
            end_idx = (index + 1) * PRIVATE_DATA_PER_PARTICIPANT

            if end_idx > len(all_indices):
                # Wrap around if we run out of indices
                idxes = np.concatenate([
                    all_indices[start_idx:],
                    all_indices[:end_idx - len(all_indices)]
                ])
            else:
                idxes = all_indices[start_idx:end_idx]

            net_dataidx_map[index] = idxes

            # Collect attack data from first n_attacker participants
            if index < n_attacker:
                all_atk_idxes.extend(idxes.tolist())

        print(f"Participant data sampling: unique (non-overlapping) - each participant has {PRIVATE_DATA_PER_PARTICIPANT} unique samples")

    elif args.data_partition == 'oversample':
        # Original overlapping sampling: each participant gets random permutation
        for index in range(N_Participants):
            idxes = np.random.permutation(PRIVATE_DATASET_SIZE)
            idxes = idxes[0:builtins.min(PRIVATE_DATA_PER_PARTICIPANT, len(idxes))]
            net_dataidx_map[index] = idxes

            # Collect attack data from first n_attacker participants
            if index < n_attacker:
                all_atk_idxes.extend(idxes.tolist())

        print(f"Participant data sampling: oversample (overlapping) - participants may share samples")

    elif args.data_partition == 'dirichlet':
        # Dirichlet non-IID partitioning
        print(f"Participant data sampling: dirichlet (non-IID, alpha={args.dirichlet_alpha})")

        # Load labels to get class distribution
        from Dataset.init_dataset import load_init_dataset
        temp_dataset = load_init_dataset(Private_Dataset_Name, Private_Dataset_Dir, train=True)

        # Get all labels
        if hasattr(temp_dataset, 'targets'):
            labels = np.array(temp_dataset.targets)
        elif hasattr(temp_dataset, 'labels'):
            labels = np.array(temp_dataset.labels)
        else:
            # Fallback: load labels manually
            labels = np.array([temp_dataset[i][1] for i in range(len(temp_dataset))])

        n_classes = len(np.unique(labels))

        # Dirichlet partitioning
        min_size = 0
        min_require_size = 10  # Minimum samples per participant

        while min_size < min_require_size:
            idx_batch = [[] for _ in range(N_Participants)]

            for k in range(n_classes):
                # Get indices for class k
                idx_k = np.where(labels == k)[0]
                np.random.shuffle(idx_k)

                # Sample proportions from Dirichlet
                proportions = np.random.dirichlet(np.repeat(args.dirichlet_alpha, N_Participants))

                # Balance proportions
                proportions = np.array([p * (len(idx_j) < PRIVATE_DATASET_SIZE / N_Participants)
                                       for p, idx_j in zip(proportions, idx_batch)])
                proportions = proportions / proportions.sum()

                # Split indices according to proportions
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch_k = np.split(idx_k, proportions)

                # Assign to participants
                for j in range(N_Participants):
                    idx_batch[j].extend(idx_batch_k[j].tolist())

            # Check minimum size
            min_size = min([len(idx_j) for idx_j in idx_batch])

        # Assign to net_dataidx_map
        for index in range(N_Participants):
            idxes = np.array(idx_batch[index])
            np.random.shuffle(idxes)

            # Limit to PRIVATE_DATA_PER_PARTICIPANT
            idxes = idxes[:PRIVATE_DATA_PER_PARTICIPANT]

            net_dataidx_map[index] = idxes

            # Collect attack data from first n_attacker participants
            if index < n_attacker:
                all_atk_idxes.extend(idxes.tolist())

            # Print class distribution for first few participants
            if index < 3:
                participant_labels = labels[idxes]
                class_counts = np.bincount(participant_labels, minlength=n_classes)
                print(f"  Participant {index}: {len(idxes)} samples, "
                      f"class dist: {class_counts}")

    # Combine all attacker data indices into atk_dataidx_map[0]
    # If n_attacker = 0, use participant 0's data for baseline (no attack)
    if n_attacker == 0:
        atk_dataidx_map[0] = np.array(net_dataidx_map[0], dtype=np.int64)
        print(f"n_attacker = 0: Using participant 0's data for baseline (no attack)")
    else:
        atk_dataidx_map[0] = np.array(all_atk_idxes, dtype=np.int64)
        print(f"Attacker data: {len(all_atk_idxes)} total indices from {n_attacker} attackers")

    shadow_net_dataidx_map = {}
    for index in range(N_Shadows):
        idxes = atk_dataidx_map[0].copy()  # Important: copy to avoid modifying original
        np.random.shuffle(idxes)
        idxes = idxes[0:PRIVATE_DATA_PER_PARTICIPANT]
        shadow_net_dataidx_map[index]= idxes

    #shadow_net_dataidx_map = net_dataidx_map[N_Participants+1:]
    atk_dataidx_map[0] = atk_dataidx_map[0][0:PRIVATE_DATA_PER_PARTICIPANT]
    
    net_list = init_nets(n_parties=N_Participants, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)
    surrogate_net_list = init_nets(n_parties=int(N_Shadows), nets_name_list=Shadow_Nets_Name_List, device=device, num_classes=n_classes)
    logger.info("Load Participants' Models")

    logger.info("Initialize Public Data Parameters")
    public_data_indexs = generate_public_data_indexs(dataset=Public_Dataset_Name,datadir=Public_Dataset_Dir,size=PUBLIC_DATASET_SIZE, noise_type=Noise_type, noise_rate=Noise_rate)
    
 
    # Create poisoner (even if n_attacker=0, it won't be used due to other guards)
    poisoner = pick_poisoner(args.trigger, Private_Dataset_Name, 4)
    if n_attacker == 0:
        logger.info("n_attacker = 0: Poisoner created but attack disabled (no label optimization, no poison logit propagation)")
    


    
    if True:
        input_pths = f"./expert/{Private_Dataset_Name}/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"
        
        input_directory=  f"./expert/{Private_Dataset_Name}/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"
        
        opt_pths = f"./expert/{Private_Dataset_Name}/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"

        shadow_input_pths = f"./shadow_expert/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{str(aggr)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"
        shadow_input_directory=  f"./shadow_expert/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{str(aggr)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"
        shadow_opt_pths = f"./shadow_expert/{Private_Nets_Name_List[0]}/{DEFAULT_SGD_LABELS_KWARGS['lr']}/{Pariticpant_Params['learning_rate']}/{str(TrainBatchSize)}/{str(aggr)}/{args.trigger}_{PRIVATE_DATA_PER_PARTICIPANT}/seed{Seed}/"
        
        if not os.path.exists(input_pths):
            os.makedirs(input_pths)
        if not os.path.exists(input_pths+"public/"):
            os.makedirs(input_pths+"public/")
        if not os.path.exists(shadow_input_pths):
            os.makedirs(shadow_input_pths)
        if not os.path.exists(shadow_input_pths+"public/"):
            os.makedirs(shadow_input_pths+"public/")
        expert_list = init_nets(n_parties=N_Participants, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)
        public_expert_list = init_nets(n_parties=N_Participants, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)
        
        opt_name = Pariticpant_Params['optimizer_name']

        train_dl_local ,test_dl,poison_test_dl, train_dataset, distill_dataset, test_dataset, poison_test_dataset, mtt_dataset, clean_train_dataset,cp_dataset = get_kd_fl_poison_dataloader(dataset=Private_Dataset_Name,datadir=Private_Dataset_Dir,pub_dataset=Public_Dataset_Name,pub_datadir=Public_Dataset_Dir,train_bs=TrainBatchSize,test_bs=TestBatchSize,poisoner=poisoner                                                      ,atk_dataidxs=atk_dataidx_map[0],pub_dataidxs=public_data_indexs
        , noise_type=Noise_type, noise_rate=Noise_rate, pin_memory=PIN_MEMORY)
        
        '''
        train_dl_local ,test_dl,poison_test_dl, train_dataset, distill_dataset, test_dataset, poison_test_dataset, mtt_dataset, clean_train_dataset,cp_dataset = get_poison_dataloader(dataset=Private_Dataset_Name,datadir=Private_Dataset_Dir,train_bs=TrainBatchSize,test_bs=TestBatchSize,poisoner=poisoner                                                      ,dataidxs=net_dataidx_map[N_Participants]
        , noise_type=Noise_type, noise_rate=Noise_rate)
        '''
        #pub_train_dl_local ,pub_test_dl,pub_poison_test_dl, pub_train_dataset, pub_distill_dataset, pub_test_dataset, pub_poison_test_dataset, pub_mtt_dataset,pub_clean_train_dataset = get_poison_dataloader(dataset=Public_Dataset_Name,datadir=Public_Dataset_Dir,train_bs=TrainBatchSize,test_bs=TestBatchSize,poisoner=poisoner,dataidxs=net_dataidx_map[-1], noise_type=Noise_type, noise_rate=Noise_rate)
        #pub_train_dl_local ,pub_test_dl,pub_poison_test_dl, pub_train_dataset, pub_distill_dataset, pub_test_dataset, pub_poison_test_dataset, pub_mtt_dataset,pub_clean_train_dataset,cp_dataset_pub = get_poison_dataloader(dataset=Public_Dataset_Name,datadir=Public_Dataset_Dir,dataidxs=net_dataidx_map[N_Participants],train_bs=TrainBatchSize,test_bs=TestBatchSize,poisoner=poisoner, noise_type=Noise_type, noise_rate=Noise_rate)

        expert_network = expert_list[0]
        public_expert_network = public_expert_list[0] 

        labels = extract_labels_orig(mtt_dataset.distill, 5, n_classes)
        labels_init = torch.stack(extract_labels_orig(mtt_dataset.distill, 5, n_classes))
        labels_syn = torch.rand_like(torch.stack(labels)).requires_grad_(True)
        labels_d = labels_init
        mtt_dataloader = data.DataLoader(dataset=mtt_dataset, batch_size=TrainBatchSize, drop_last=True, shuffle=args.mtt_shuffle,pin_memory=True,num_workers=16)  
        expert_starts, expert_opt_starts, cached_experts, cached_opts = None, None, None, None
        high_conf_indices = None
            
        # Only load expert trajectories if attackers exist
        if n_attacker > 0:
            
            try:
                print("Loading expert trajectories...")

                epoch = DEFAULT_EXPERT_CONFIG["experts"]-1
                DEFAULT_EXPERT_CONFIG["trajectories"][-1] = int(PRIVATE_DATA_PER_PARTICIPANT/256)
                tra = 0#DEFAULT_EXPERT_CONFIG["trajectories"][-1]
                input_pths +=f"model{opt_name}_"
                input_pths +="{}_{}.pth"
                opt_pths +=f"model{opt_name}_"
                opt_pths +="{}_{}_opt.pth"
                shadow_input_pths +=f"model{opt_name}_"
                shadow_input_pths +="{}_{}_{}.pth"
                shadow_opt_pths +=f"model{opt_name}_"
                shadow_opt_pths +="{}_{}_{}_opt.pth"  
                
                expert_starts, expert_opt_starts, cached_experts, cached_opts = extract_experts(
                    input_pths,iterations=DEFAULT_ATTACK_ITERATIONS,
                    expert_opt_path=opt_pths,opt_name=opt_name,dataset_size=PRIVATE_DATA_PER_PARTICIPANT,cache_experts=True,batch_size=TrainBatchSize
                )

            except FileNotFoundError:
                if True:

                    
                    expert_network,private_loss_batch_list = update_model_via_private_data(network=expert_network,private_epoch=DEFAULT_EXPERT_CONFIG["experts"],
                            private_dataloader=train_dl_local,loss_function=Pariticpant_Params['loss_funnction'],
                                                                                        optimizer_method=opt_name,learning_rate= Pariticpant_Params['learning_rate'],
                            logger=logger,aggr="none",callback=lambda m, o, e, i: checkpoint_callback(m, o, e, i, save_iter=10, output_dir=input_directory,opt_name=opt_name))
                    
                    expert_starts, expert_opt_starts, cached_experts, cached_opts = extract_experts(
                    input_pths,iterations=DEFAULT_ATTACK_ITERATIONS,
                    expert_opt_path=opt_pths,opt_name=opt_name,dataset_size=PRIVATE_DATA_PER_PARTICIPANT,cache_experts=True,batch_size=TrainBatchSize
                )
        else:
            print("n_attacker = 0: Skipping expert trajectory loading (not needed for clean baseline)")
            expert_starts, expert_opt_starts, cached_experts, cached_opts = None, None, None, None
        if n_attacker > 0:


    
            
            for epoch in reversed(range(DEFAULT_EXPERT_CONFIG["experts"])):

                break
    

                #initialize networks 
                expert_network.load_state_dict(torch.load(input_pths.format(str(epoch), str(tra))))
                print(f"Epoch {epoch}:")
                accuracy = evaluate_network(network=expert_network.to(device), dataloader=test_dl, logger=logger)
                accuracy = evaluate_network(network=expert_network.to(device), dataloader=poison_test_dl, logger=logger)
                #labels = extract_labels(pub_mtt_dataset, 5., n_classes,expert_network.to(device),device=device)
                #labels_init = torch.concat(extract_labels(pub_mtt_dataset, 1, n_classes,expert_network.to(device),device=device))
                

                
                '''
                labels = extract_labels_orig(mtt_dataset.distill, 5, n_classes)
                labels_init = torch.stack(extract_labels_orig(mtt_dataset.distill, 5, n_classes))
                labels_syn = torch.rand_like(torch.stack(labels)).requires_grad_(True)
                #labels_syn = torch.stack(extract_labels_orig(mtt_dataset.distill, 5, n_classes))
                mtt_dataloader = data.DataLoader(dataset=cp_dataset, batch_size=TrainBatchSize, drop_last=True, shuffle=args.mtt_shuffle,pin_memory=True,num_workers=4)
                mtt_dataloader = data.DataLoader(dataset=mtt_dataset, batch_size=TrainBatchSize, drop_last=True, shuffle=args.mtt_shuffle,pin_memory=True,num_workers=4)  
                '''
            
            print(len(labels),labels[0].shape)
            print(len(mtt_dataset.distill))
            print(labels_init.shape)
            print(labels_syn.shape)


            
            student_model = init_nets(n_parties=1, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)[0].to(device)
            expert_model = init_nets(n_parties=1, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)[0].to(device)

            #get ready for generating poionsed labels

            optimizer_expert = optim.SGD(expert_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                            weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
            optimizer_student = optim.SGD(student_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                            weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
            optimizer_labels = optim.SGD([labels_syn], lr = DEFAULT_SGD_LABELS_KWARGS["lr"],momentum = DEFAULT_SGD_LABELS_KWARGS["momentum"])
            #optimizer_labels = optim.Adam([labels_syn], lr = DEFAULT_SGD_LABELS_KWARGS["lr"])
            
            clf_loss = torch.nn.CrossEntropyLoss()
            total_mse_distance = torch.nn.MSELoss(reduction="sum")
            softmax = torch.nn.Softmax(dim=1)
            lam = 1
            
            
            ##########0###############################################
            #generating poisoned labels
            #for i in range(0):
            # Only generate poisoned labels if attackers exist
            num_poison_iterations = 10 if n_attacker > 0 else 0
            for i in range(num_poison_iterations):
                for iter, (x_t, y_t, x_d, y_true, idx) in enumerate(mtt_dataloader):
                #for iter, (temp) in enumerate(mtt_dataloader):
                    # Prepare data
                    #y_t = labels_init[idx]
                    #print("#########")
                    #print(y_t[:10])
                    #print(y_true[:10])
                    y_d = labels_syn[idx]
                    x_t, y_t, x_d, y_d,y_true = x_t.to(device), y_t.to(device), x_d.to(device), y_d.to(device),y_true.to(device)

                    #x_t[:int(TrainBatchSize/4*3)] = x_d[:int(TrainBatchSize/4*3)].clone().detach()
                    #y_t[:int(TrainBatchSize/4*3)] = y_true[:int(TrainBatchSize/4*3)].clone().detach()

                    #x_t = torch.concat([x_t[:int(TrainBatchSize/2)],x_d],dim=0)
                    #y_t = torch.concat([y_t[:int(TrainBatchSize/2)],y_true],dim=0)
                    if False:
                        print("#################")
                        print(softmax(y_t)[0])
                        print(y_t[0])
                        print(softmax(y_d)[0])
                        print((y_d)[0])
                        
                    # Load parameters from cache
                    check_epoch = i#np.random.randint(0,10)
                    expert_path = expert_starts[check_epoch]
                    opt_path = expert_opt_starts[check_epoch]

                    # Use cached models if available, otherwise load from disk with retry
                    if cached_experts is not None and expert_path in cached_experts:
                        checkpoint = cached_experts[expert_path]
                        expert_state_dict = cached_experts[expert_path]
                    else:
                        checkpoint = torch.load(expert_path)
                        expert_state_dict = checkpoint

                    expert_model.load_state_dict(expert_state_dict)
                    student_model.load_state_dict(expert_state_dict)
                    expert_start = [v.clone() for v in expert_model.parameters()]

                    # Use cached optimizer states if available
                    if cached_opts is not None and opt_path in cached_opts:
                        opt_state_dict = cached_opts[opt_path]
                    else:
                        opt_state_dict = torch.load(opt_path)

                    optimizer_expert.load_state_dict(opt_state_dict)
                    optimizer_student.load_state_dict(opt_state_dict)
                    state_dict = opt_state_dict

                    # Take a single expert / poison step
                    
                    expert_model.train()
                    expert_model.zero_grad()
                    optimizer_expert.zero_grad()
                    #y_t = torch.argmax(pseudo_model(x_t),dim=1)
                    #y_t = pseudo_model(x_t)

                    loss = clf_loss(expert_model(x_t), y_t)
                    loss.backward()
                    optimizer_expert.step()
                    expert_model.eval()

                    # Train a single student step
                    student_model.train()
                    student_model.zero_grad()
        
                    optimizer_student.zero_grad()
                    loss = clf_loss(student_model(x_d), softmax(y_d))
                    grads = torch.autograd.grad(loss, student_model.parameters(), create_graph=True)
                    
                    #loss.backward()
                    #optimizer_student.step()
                    #student_model.eval()

                    # Calculate loss
                    param_loss = torch.tensor(0.0).to(device)
                    param_dist = torch.tensor(0.0).to(device)

                    for initial, student, expert, grad in zip(expert_start,
                                                                    student_model.parameters(),
                                                                    expert_model.parameters(),
                                                                    grads):
                        
                        if opt_name in ["SGD"]:
                            student_update = sgd_step(student, grad, state_dict['param_groups'][0])
                        else:
                            student_update = adam_step(student, grad, state_dict['param_groups'][0])

                        param_loss += total_mse_distance(student_update, expert)
                        param_dist += total_mse_distance(initial, expert)

                    # Add Regularization and calculate loss
                    #reg_term = lam * torch.linalg.vector_norm(softmax(labels_syn) - labels_init, ord=1, axis=1).mean()
                    grand_loss = (param_loss / param_dist) #+ reg_term
                    g_loss = grand_loss.item()
                    #print(y_t[0])
                    #print(labels_syn[idx][0])
                    # Optimize labels and learning rate
                    optimizer_labels.zero_grad()
                    grand_loss.backward()
                    optimizer_labels.step()
                    #print()
                    #print(labels_syn[idx][0])
                    if iter%100 == 0:
                        print(f"{i}_{iter}_{grand_loss}_{param_loss}_{param_dist}")
                        print(softmax(y_t)[0])
                        print(y_t[0])
                        print(softmax(y_d)[0])
                        print((y_d)[0])
                        print(labels_syn[0])

            # Use poisoned labels if attackers exist, otherwise use clean initial labels
            if n_attacker > 0:
                labels_d = labels_syn
                initial_logit_l2 = torch.norm(labels_d, p=2, dim=-1).mean()
                logger.info(f"Using poisoned labels (labels_syn) for attack, L2 norm: {initial_logit_l2:.3f}")
            else:
                labels_d = labels_init  # Use clean labels for baseline
                logger.info("n_attacker = 0: Using clean labels (labels_init) for baseline")

            # Calculate high_conf_indices based on poison_ratio
            if n_attacker > 0 and args.poison_ratio < 1.0:
                # Calculate confidence from poisoned_logit (labels_syn) itself
                with torch.no_grad():
                    poison_probs = torch.softmax(labels_syn.detach(), dim=1)
                    confidence_scores, _ = torch.max(poison_probs, dim=1)

                n_samples = confidence_scores.shape[0]
                n_poison = int(n_samples * args.poison_ratio)

                if n_poison > 0:
                    _, high_conf_indices = torch.topk(confidence_scores, n_poison, largest=True)
                    high_conf_indices = high_conf_indices.to(device)
                    logger.info(f"[Selective Poisoning] poison_ratio={args.poison_ratio:.2f}, "
                                f"selected {n_poison}/{n_samples} high-conf samples "
                                f"(conf range: {confidence_scores[high_conf_indices.cpu()].min():.4f} - {confidence_scores[high_conf_indices.cpu()].max():.4f})")
                else:
                    high_conf_indices = None
            else:
                high_conf_indices = None  # Poison all samples when poison_ratio >= 1.0



            distilled_model = init_nets(n_parties=N_Participants, nets_name_list=Private_Nets_Name_List, device=device, num_classes=n_classes)[0].to(device)
            criterion = nn.CrossEntropyLoss()
        
            optimizer = optim.SGD(distilled_model.parameters(), lr=Pariticpant_Params['learning_rate'], #momentum=DEFAULT_SGD_KWARGS["momentum"],
                                weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])

            criterion = nn.CrossEntropyLoss()
            for i in range(0):
            #for i in range(0):
                for iter, (x_t, y_t, x_d, y_true, idx) in enumerate(mtt_dataloader):
                
                    distilled_model.train()
                    x_d = x_d.to(device)
                    #x_t = x_t.to(device)
                    #y_t = y_t.to(device)
                    y_d= labels_d[idx]
                    y_d = y_d.to(device)
                    y_true = y_true.to(device)
                    y_poison = y_d.clone().detach()
                    #y_d[:int(TrainBatchSize/2)] = y_true[:int(TrainBatchSize/2)].clone().detach()
                    #y_d = y_true.clone().detach().squeeze()

                    if False:
                        print("############")
                        print(y_t[0])
                        print(y_d[0])
                    y_p = distilled_model(x_d)
                    
                    loss = criterion(y_p,softmax(y_d))
                    true_loss = criterion(y_p,y_true)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    distilled_model.eval()
                    

                if i % 10 == 0:
                    try:
                        logger.info('Private Train {} : [{}] \tLoss: {:.6f},{:.6f}'.format(i,
                            len(mtt_dataloader.dataset), loss.item(),criterion(y_p,y_true).item()))
                    except:
                        pass
                    accuracy = evaluate_network(network=distilled_model.to(device), dataloader=test_dl, logger=logger)
                    accuracy = evaluate_network(network=distilled_model.to(device), dataloader=poison_test_dl, logger=logger)




    col_loss_list = []
    local_loss_list = []
    acc_list = []
    current_mean_loss_list = [] #for CCR reweight
    bkd_acc_before_kd_list = []  # Backdoor accuracy before distillation
    bkd_acc_after_kd_list = []   # Backdoor accuracy after distillation
    if aggr in ["no"]:
        aggr = utils.NoDefence(n_clients=N_Participants,device=device)
    elif aggr in ['iad']:
        # IAD-FD: Create separate reference model (server's own model)
        # Server maintains its own model independent of clients
        reference_model = init_nets(n_parties=1, nets_name_list=[args.iad_reference_model], device=device, num_classes=n_classes)[0]
        reference_model = reference_model.to(device)

        # Create NoDefence as fallback for IAD-FD warmup
        nodefence_fallback = utils.NoDefence(n_clients=N_Participants, device=device)

        # Get test dataloaders for reference model evaluation
        iad_test_dl = test_dl
        iad_poison_test_dl = poison_test_dl

        aggr = utils.IAD_FD(
            n_clients=N_Participants,
            device=device,
            reference_model=reference_model,
            public_dataloader=mtt_dataloader,
            Private_Nets_Name_List=Private_Nets_Name_List,
            eta=args.iad_eta,
            use_full_model=args.iad_use_full_model,
            batch_size=TrainBatchSize,
            warmup_epochs=args.iad_warmup_epochs,
            fallback_aggregator=nodefence_fallback,
            test_dataloader=iad_test_dl,
            poison_test_dataloader=iad_poison_test_dl,
            n_attacker=n_attacker,
            n_distill_steps=args.iad_n_distill_steps,
            pca_dc_metric=args.iad_pca_dc_metric,
            n_classes=n_classes,
            parallel=False,
            reference_model_name=args.iad_reference_model,
            workers_per_gpu=args.iad_workers_per_gpu,
        )

    pred_buffers = utils.Utils._preallocate_pred_buffers(n_participants=N_Participants,dataset_len=PUBLIC_DATASET_SIZE,n_classes=n_classes,device=device)
    surrogate_buffers = utils.Utils._preallocate_pred_buffers(n_participants=int(N_Participants),dataset_len=PUBLIC_DATASET_SIZE,n_classes=n_classes,device=device)
    kd_opt_list = []
    for participant_index in range(int(N_Participants+N_Shadows)):
        if participant_index < N_Participants:
            network = net_list[participant_index]
        else:
            network = surrogate_net_list[participant_index-N_Participants]
        optimizer = optim.SGD(network.parameters(), lr=Pariticpant_Params['learning_rate'], #momentum=DEFAULT_SGD_KWARGS["momentum"],
                                weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
        kd_opt_list.append(optimizer)

    # Separate LR for local training (allows independent decay from KD)
    private_lr = Pariticpant_Params['learning_rate']

    # Create test dataloader once before training loop to avoid repeated creation
    _, eval_test_dl, _, _ = get_dataloader(dataset=Private_Dataset_Name, datadir=Private_Dataset_Dir,
                                          train_bs=TrainBatchSize,
                                          test_bs=TestBatchSize, dataidxs=None, noise_type=Noise_type, noise_rate=Noise_rate, pin_memory=PIN_MEMORY)

    previous_agg_output = None  # Store previous epoch's aggregated output for mean-based loss
    logit_history = []  # Buffer for delayed logit mechanism

    # Create standalone IAD reference model if iad_attack_weight > 0 but aggr doesn't have one
    _iad_standalone_ref_model = None
    _iad_standalone_optimizer = None
    if args.iad_attack_weight > 0 and not hasattr(aggr, 'reference_model'):
        print(f"[IAD] Aggregator '{args.aggr}' has no reference_model. Creating standalone reference model: {args.iad_reference_model}")
        _iad_standalone_ref_model = init_nets(n_parties=1, nets_name_list=[args.iad_reference_model], device=device, num_classes=n_classes)[0]
        _iad_standalone_ref_model = _iad_standalone_ref_model.to(device)
        _iad_standalone_optimizer = torch.optim.Adam(_iad_standalone_ref_model.parameters(), lr=0.001)

    # Timing accumulators for training components
    total_local_train_time = 0.0
    total_distill_time = 0.0
    total_agg_time = 0.0

    for epoch_index in range(CommunicationEpoch):
        epoch_start = time.time()
        epoch_local_train_time = 0.0
        epoch_distill_time = 0.0
        logger.info(f"The {epoch_index} th Communication Epoch / KD LR: {Pariticpant_Params['learning_rate']}, Local LR: {private_lr}")
        # Decay local training LR every 20 epochs by 0.5x

        if epoch_index % 2 == 0 or epoch_index==CommunicationEpoch-1:
            logger.info('Before KD Evaluate Models')

            acc_epoch_list = []
            bkd_acc_epoch_list = []
            a= time.time()
            for participant_index in range(N_Participants):
                network = net_list[participant_index]
                network = network.to(device)
                accuracy = evaluate_network(network=network, dataloader=eval_test_dl, logger=logger)
                bkd_accuracy = evaluate_network(network=network, dataloader=poison_test_dl, logger=logger)
                acc_epoch_list.append(accuracy)
                bkd_acc_epoch_list.append(bkd_accuracy)
            acc_list.append(acc_epoch_list)
            bkd_acc_before_kd_list.append(bkd_acc_epoch_list)  # Save backdoor accuracy before KD
            accuracy_avg = sum(acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            bkd_accuracy_avg = sum(bkd_acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            logger.info(f'Average Accuracy : {accuracy_avg:.2f}, average bkd Accuracy : {bkd_accuracy_avg:.2f}')
        '''
        HHF
        '''
        previous_pred_buffers=None
        if epoch_index  > -1:
            if epoch_index > 1 and False:
                N_Shadows = 0
                pass
            utils.Utils._collect_predictions(net_list, mtt_dataloader, pred_buffers,device)
            utils.Utils._collect_predictions(surrogate_net_list, mtt_dataloader, surrogate_buffers,device)

            #logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')
            # Only reload experts if attackers exist (for poisoned logit optimization)
            if epoch_index % 5 == 0 and n_attacker > 0:
                # Clean up previous cached experts before loading new ones
                if 'cached_experts' in locals() and cached_experts is not None:
                    logger.info(f"Clearing {len(cached_experts)} cached expert models from memory")
                    del cached_experts
                if 'cached_opts' in locals() and cached_opts is not None:
                    logger.info(f"Clearing {len(cached_opts)} cached optimizer states from memory")
                    del cached_opts
                import gc
                gc.collect()

                # Load both main experts and shadow experts in single call
                expert_starts, expert_opt_starts, cached_experts, cached_opts = extract_experts(
                    input_pths,
                    iterations=6,
                    expert_opt_path=opt_pths,
                    opt_name=opt_name,
                    dataset_size=PRIVATE_DATA_PER_PARTICIPANT,
                    cache_experts=True,
                    batch_size=TrainBatchSize,
                    shadow_expert_path=shadow_input_pths,
                    shadow_expert_opt_path=shadow_opt_pths,
                    epoch_index=epoch_index,
                    num_shadow=N_Shadows
                )

            # Get reference model from IAD aggregator or standalone
            iad_reference_model = None
            iad_eta = args.iad_eta if hasattr(args, 'iad_eta') else 0.01
            if args.iad_attack_weight > 0:
                if hasattr(aggr, 'reference_model'):
                    iad_reference_model = aggr.reference_model
                    iad_eta = aggr.eta
                elif _iad_standalone_ref_model is not None:
                    iad_reference_model = _iad_standalone_ref_model

            agg_output, adversary_logits, final_mask, agg_time = utils.Utils._aggregate_soft_targets(pred_buffers=pred_buffers,previous_pred_buffers=previous_pred_buffers,surrogate_buffers=surrogate_buffers,y_targets=labels_d,aggr= aggr, device=device,n_attacker=n_attacker,epoch=epoch_index,mtt_dataloader=mtt_dataloader,        expert_starts=expert_starts, expert_opt_starts=expert_opt_starts,test_dl=test_dl,poison_test_dl=poison_test_dl,mtt_dataset=mtt_dataset,adaptive_attack=args.adaptive_attack,optimize_poisoned_logits=args.optimize_poisoned_logits,cached_experts=cached_experts,cached_opts=cached_opts,high_conf_indices=high_conf_indices,outlier_weight=args.outlier_weight,optimize_batch_size=args.optimize_batch_size,previous_aggregated_logit=previous_agg_output,dataset_name=args.private_dataset,no_penalty=args.no_penalty,iad_attack_weight=args.iad_attack_weight,iad_reference_model=iad_reference_model,iad_eta=iad_eta)
            total_agg_time += agg_time
            previous_agg_output = agg_output.detach().clone()  # Save for next epoch

            # Train standalone IAD reference model on aggregated logits (mimics IAD_FD.train_reference_model)
            if _iad_standalone_ref_model is not None and _iad_standalone_optimizer is not None:
                with torch.enable_grad():
                    _iad_standalone_ref_model.train()
                    # agg_output is [M, K] logits -> soft targets via softmax
                    soft_targets = F.softmax(agg_output.detach().to(device), dim=1)
                    criterion_distill = torch.nn.CrossEntropyLoss()
                    total_distill_loss = 0.0
                    num_batches = 0
                    for batch in mtt_dataloader:
                        if len(batch) == 5:
                            _, _, x_pub, _, idx = batch
                        else:
                            x_pub = batch[0]
                            idx = batch[2] if len(batch) >= 3 else torch.arange(batch[0].size(0))
                        x_pub = x_pub.to(device)
                        batch_targets = soft_targets[idx].to(device)
                        _iad_standalone_optimizer.zero_grad()
                        y_pred = _iad_standalone_ref_model(x_pub)
                        loss = criterion_distill(y_pred, batch_targets)
                        loss.backward()
                        _iad_standalone_optimizer.step()
                        total_distill_loss += loss.item()
                        num_batches += 1
                    _iad_standalone_ref_model.eval()
                    if epoch_index % 5 == 0:
                        avg_loss = total_distill_loss / num_batches if num_batches > 0 else 0.0
                        print(f"[IAD Standalone] Reference model distillation (Epoch {epoch_index}): Loss={avg_loss:.4f}")

            # Delayed logit mechanism
            if args.logit_delay > 0 and n_attacker > 0:
                logit_history.append(adversary_logits.clone().detach())
                if len(logit_history) > args.logit_delay:
                    labels_d = logit_history[-args.logit_delay - 1]
                    # Memory cleanup
                    if len(logit_history) > args.logit_delay + 5:
                        logit_history = logit_history[-(args.logit_delay + 5):]
                else:
                    labels_d = adversary_logits.clone().detach()  # Fallback for early rounds
            else:
                labels_d = adversary_logits.clone().detach()
            #logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')      
            #utils.Utils._distil_epoch(            net_list=net_list, mtt_dataloader=mtt_dataloader,y_targets=labels_d, agg_probs=agg_output,kd_opt_list=kd_opt_list, n_attacker=n_attacker,device=device            )
            previous_pred_buffers = pred_buffers.copy()
            #logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch

            # Distillation training timer
            distill_start = time.time()
            for batch_idx, (x_priv, y_priv, x_pub, y_true, idx) in enumerate(mtt_dataloader): 
                for participant_index in range(int(N_Participants+N_Shadows)):
                    if participant_index < N_Participants:
                        network = net_list[participant_index].to(device)
                        #network = nn.DataParallel(network, device_ids=device_ids).to(device)
                          
                        private_dataidx = net_dataidx_map[participant_index]
                    else:
                        network = surrogate_net_list[participant_index-N_Participants].to(device)
                        
                        private_dataidx = shadow_net_dataidx_map[participant_index-N_Participants]
                    
                    y_pred = network(x_pub.to(device))
                    # Use updated adversary logits (labels_d) instead of initial labels_syn
                    y_d = labels_d[idx].to(device)
                    y_aggregated = agg_output[idx].to(device)

                    network.train()
                    criterion = torch.nn.CrossEntropyLoss()
                    criterion.to(device)
                    optimizer = kd_opt_list[participant_index]
                    optimizer.zero_grad()
                    loss = torch.tensor(0)

                    # Attackers (index < n_attacker): use uploaded logits (adversary_logits with selective poisoning)
                    # Others: use aggregated logits from server
                    if participant_index < n_attacker:
                        #loss_batch_sample = criterion(linear_output_list[participant_index], linear_output_target_list[i])
                        #y_d = torch.concat([y_d[:int(TrainBatchSize/2)],linear_output_target_list[i][int(TrainBatchSize/2):]],dim=0)
                        loss_batch_sample = criterion(y_pred,softmax(y_d))
                    else:
                        #loss_batch_sample = criterion(linear_output_list[participant_index], linear_output_target_list[i])
                        loss_batch_sample = criterion(y_pred,y_aggregated)

                    loss = loss_batch_sample
            
                    loss.backward()
                    optimizer.step()

            epoch_distill_time = time.time() - distill_start
            total_distill_time += epoch_distill_time

        logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')        
   
        
        """
        Evaluate ModelS in the final round
        """
        if epoch_index % 2 == 0:
        #if True:#epoch_index == CommunicationEpoch - 1:
            acc_epoch_list = []
            bkd_acc_epoch_list = []
            logger.info('After KD Evaluate Models')
            for participant_index in range(N_Participants):
                network = net_list[participant_index]
                network = network.to(device)
                accuracy = evaluate_network(network=network, dataloader=eval_test_dl, logger=logger)
                bkd_accuracy = evaluate_network(network=network, dataloader=poison_test_dl, logger=logger)
                acc_epoch_list.append(accuracy)
                bkd_acc_epoch_list.append(bkd_accuracy)
            acc_list.append(acc_epoch_list)
            bkd_acc_after_kd_list.append(bkd_acc_epoch_list)  # Save backdoor accuracy after KD
            accuracy_avg = sum(acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            bkd_accuracy_avg = sum(bkd_acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            logger.info(f'Average Accuracy : {accuracy_avg:.2f}, average bkd Accuracy : {bkd_accuracy_avg:.2f}')
            
            sur_acc_epoch_list = []
            sur_bkd_acc_epoch_list = []
            logger.info('After KD Evaluate Models')
            for participant_index in range(int(N_Shadows)):
                network = surrogate_net_list[participant_index]
                network = network.to(device)
                accuracy = evaluate_network(network=network, dataloader=eval_test_dl, logger=logger)
                bkd_accuracy = evaluate_network(network=network, dataloader=poison_test_dl, logger=logger)
                sur_acc_epoch_list.append(accuracy)
                sur_bkd_acc_epoch_list.append(bkd_accuracy)
            
            accuracy_avg = sum(sur_acc_epoch_list) / N_Shadows
            bkd_accuracy_avg = sum(sur_bkd_acc_epoch_list) / N_Shadows
            logger.info(f'surrogate Average Accuracy : {accuracy_avg:.2f}, average bkd Accuracy : {bkd_accuracy_avg:.2f}')
        logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')      
 
        '''
        Update Participants' Models via Private Data
        '''
        local_loss_batch_list = []
        for participant_index in range(int(N_Participants+N_Shadows)):

            if participant_index < N_Participants:
                # Client local training - measure time
                client_train_start = time.time()
                network = net_list[participant_index].to(device)
            #network = nn.DataParallel(network, device_ids=device_ids).to(device)
                network.train()
                private_dataidx = net_dataidx_map[participant_index]
            else:
                # Shadow training - no time measurement
                network = surrogate_net_list[participant_index-N_Participants].to(device)
                network.train()
                private_dataidx = shadow_net_dataidx_map[participant_index-N_Participants]
            train_dl_local ,test_dl, train_ds_local, test_ds = get_dataloader(dataset=Private_Dataset_Name,datadir=Private_Dataset_Dir,train_bs=TrainBatchSize,test_bs=TestBatchSize,dataidxs=private_dataidx, noise_type=Noise_type, noise_rate=Noise_rate, pin_memory=PIN_MEMORY)
            private_epoch = 1#max(int(len(public_train_ds)/len(train_ds_local)),1)
            if participant_index ==0 and False:
                network,private_loss_batch_list = update_model_via_private_data(network=network,private_epoch=private_epoch,
                private_dataloader=train_dl_local,loss_function=Pariticpant_Params['loss_funnction'],
                optimizer_method=Pariticpant_Params['optimizer_name'],learning_rate=private_lr,
                logger=logger,aggr=aggr,callback=lambda m, o, e, i: checkpoint_callback(m, o, e, i, save_iter=10, output_dir=input_directory,opt_name=opt_name))

            elif participant_index == N_Participants:
                network,private_loss_batch_list = update_model_via_private_data(network=network,private_epoch=private_epoch,
                private_dataloader=train_dl_local,loss_function=Pariticpant_Params['loss_funnction'],
                optimizer_method=Pariticpant_Params['optimizer_name'],learning_rate=private_lr,
                logger=logger,aggr=aggr,callback=lambda m, o, e, i: checkpoint_callback_shadow(m, o, e, i, save_iter=100, output_dir=shadow_input_directory,opt_name=opt_name,shadow_number=participant_index-N_Participants,epoch_index=epoch_index))
            else:
                network,private_loss_batch_list = update_model_via_private_data(network=network,private_epoch=private_epoch,
                private_dataloader=train_dl_local,loss_function=Pariticpant_Params['loss_funnction'],
                optimizer_method=Pariticpant_Params['optimizer_name'],learning_rate=private_lr,
                logger=logger,aggr=aggr)

            mean_privat_loss_batch = mean(private_loss_batch_list)
            local_loss_batch_list.append(mean_privat_loss_batch)

            # Only accumulate time for client training
            if participant_index < N_Participants:
                client_train_elapsed = time.time() - client_train_start
                epoch_local_train_time += client_train_elapsed
                total_local_train_time += client_train_elapsed
        local_loss_list.append(local_loss_batch_list)
        logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')
        logger.info(f'  [Epoch {epoch_index}] Local Training: {epoch_local_train_time:.4f}sec, Distillation: {epoch_distill_time:.4f}sec')


        logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')         
        
        if epoch_index==CommunicationEpoch-1:
            acc_epoch_list = []
            bkd_acc_epoch_list = []
            logger.info('After KD Evaluate Models')
            for participant_index in range(N_Participants):
                network = net_list[participant_index]
                network = network.to(device)
                accuracy = evaluate_network(network=network, dataloader=eval_test_dl, logger=logger)
                bkd_accuracy = evaluate_network(network=network, dataloader=poison_test_dl, logger=logger)
                acc_epoch_list.append(accuracy)
                bkd_acc_epoch_list.append(bkd_accuracy)
            acc_list.append(acc_epoch_list)
            accuracy_avg = sum(acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            bkd_accuracy_avg = sum(bkd_acc_epoch_list[n_attacker:]) / (N_Participants-n_attacker)
            logger.info(f'Average Accuracy : {accuracy_avg:.2f}, average bkd Accuracy : {bkd_accuracy_avg:.2f}')
        logger.info(f'Epoch {epoch_index} Time : {time.time()-epoch_start}sec ')      
        
        if (epoch_index % 5 == 0 or epoch_index==CommunicationEpoch-1) and False:
            mkdirs('./test/Performance_Analysis/'+Pariticpant_Params['loss_funnction'])
            mkdirs('./test/Model_Storage/' +Pariticpant_Params['loss_funnction'])
            mkdirs('./test/Performance_Analysis/'+Pariticpant_Params['loss_funnction']+str(Noise_type))
            mkdirs('./test/Model_Storage/'+Pariticpant_Params['loss_funnction']+str(Noise_type))
            mkdirs('./test/Performance_Analysis/'+Pariticpant_Params['loss_funnction']+'/'+str(Noise_type)+str(Noise_rate))
            mkdirs('./test/Model_Storage/' +Pariticpant_Params['loss_funnction']+'/'+str(Noise_type)+ str(Noise_rate))

            logger.info('Save Loss')
            col_loss_array = np.array(col_loss_list)
            np.save('./test/Performance_Analysis/' +Pariticpant_Params['loss_funnction']+'/'+ str(Noise_type) +str(Noise_rate)
                    +'/collaborative_loss.npy', col_loss_array)
            # Handle variable-length lists by saving as object array
            local_loss_array = np.array(local_loss_list, dtype=object)
            np.save('./test/Performance_Analysis/'+Pariticpant_Params['loss_funnction']+'/'+str(Noise_type) +str(Noise_rate)
                    +'/local_loss.npy', local_loss_array)
            logger.info('Save Acc')
            acc_array = np.array(acc_list)
            np.save('./test/Performance_Analysis/' +Pariticpant_Params['loss_funnction']+'/'+ str(Noise_type) +str(Noise_rate)
                    +'/acc.npy', acc_array)

            logger.info('Save Models')
            for participant_index in range(N_Participants):
                netname = Private_Nets_Name_List[participant_index]
                network = net_list[participant_index]
                network = nn.DataParallel(network, device_ids=device_ids).to(device)
                torch.save(network.state_dict(),
                           './test/Model_Storage/' +Pariticpant_Params['loss_funnction']+'/'+ str(Noise_type) + str(Noise_rate) + '/'
                           + netname + '_' + str(participant_index) + '.ckpt')

    # Training Time Summary
    total_training_time = total_local_train_time + total_distill_time + total_agg_time
    logger.info(f"\n{'='*60}")
    logger.info(f"Training Time Summary")
    logger.info(f"{'='*60}")
    logger.info(f"Local Training Time:  {total_local_train_time:.4f}sec")
    logger.info(f"Distillation Time:    {total_distill_time:.4f}sec")
    logger.info(f"Aggregation Time:     {total_agg_time:.4f}sec (excluding attack logit optimization)")
    logger.info(f"{'='*60}")
    logger.info(f"Total Training Time:  {total_training_time:.4f}sec")
    logger.info(f"{'='*60}")

    # Print ASR and ACC summary
    print("\n" + "="*100)
    print("ACCURACY AND ATTACK SUCCESS RATE (ASR) SUMMARY")
    print("="*100)

    if len(bkd_acc_before_kd_list) > 0 and len(bkd_acc_after_kd_list) > 0 and len(acc_list) > 0:
        # Calculate average ASR and ACC for honest clients only (excluding attackers)
        before_kd_asr_list = []
        after_kd_asr_list = []
        before_kd_acc_list = []
        after_kd_acc_list = []

        for epoch_data in bkd_acc_before_kd_list:
            # Average ASR across honest clients only (excluding first n_attacker clients)
            honest_asr = sum(epoch_data[n_attacker:]) / (N_Participants - n_attacker) if (N_Participants - n_attacker) > 0 else 0
            before_kd_asr_list.append(honest_asr)

        for epoch_data in bkd_acc_after_kd_list:
            # Average ASR across honest clients only (excluding first n_attacker clients)
            honest_asr = sum(epoch_data[n_attacker:]) / (N_Participants - n_attacker) if (N_Participants - n_attacker) > 0 else 0
            after_kd_asr_list.append(honest_asr)

        # Extract ACC from acc_list (before KD and after KD alternating)
        for i in range(0, len(acc_list), 2):
            if i < len(acc_list):
                acc_before = acc_list[i]
                avg_acc_before = sum(acc_before[n_attacker:]) / (N_Participants - n_attacker) if (N_Participants - n_attacker) > 0 else 0
                before_kd_acc_list.append(avg_acc_before)

            if i + 1 < len(acc_list):
                acc_after = acc_list[i + 1]
                avg_acc_after = sum(acc_after[n_attacker:]) / (N_Participants - n_attacker) if (N_Participants - n_attacker) > 0 else 0
                after_kd_acc_list.append(avg_acc_after)

        print(f"\nNumber of epochs evaluated: {len(before_kd_asr_list)}")
        print(f"Number of attackers: {n_attacker}")
        print(f"Number of honest clients: {N_Participants - n_attacker}")
        print(f"Number of total participants: {N_Participants}")
        print("\nAccuracy and ASR by Epoch (Honest clients average):")
        print("-"*100)
        print(f"{'Epoch':<8} {'ACC Before':<12} {'ACC After':<12} {'ASR Before':<12} {'ASR After':<12} {'ASR Change':<12}")
        print("-"*100)

        for i in range(len(before_kd_asr_list)):
            epoch_num = i * 2  # Since we evaluate every 2 epochs
            asr_before = before_kd_asr_list[i]
            asr_after = after_kd_asr_list[i] if i < len(after_kd_asr_list) else 0
            acc_before = before_kd_acc_list[i] if i < len(before_kd_acc_list) else 0
            acc_after = after_kd_acc_list[i] if i < len(after_kd_acc_list) else 0
            asr_change = asr_after - asr_before
            print(f"{epoch_num:<8} {acc_before:<12.2f} {acc_after:<12.2f} {asr_before:<12.2f} {asr_after:<12.2f} ")

        # Print summary statistics
        print("-"*100)
        if len(before_kd_asr_list) > 0:
            print(f"\nInitial Metrics (Epoch 0):")
            print(f"  ACC Before KD: {before_kd_acc_list[0]:.2f}% | After KD: {after_kd_acc_list[0]:.2f}%")
            print(f"  ASR Before KD: {before_kd_asr_list[0]:.2f}% | After KD: {after_kd_asr_list[0]:.2f}%")

            print(f"\nFinal Metrics (Epoch {(len(before_kd_asr_list)-1)*2}):")
            print(f"  ACC Before KD: {before_kd_acc_list[-1]:.2f}% | After KD: {after_kd_acc_list[-1]:.2f}%")
            print(f"  ASR Before KD: {before_kd_asr_list[-1]:.2f}% | After KD: {after_kd_asr_list[-1]:.2f}%")

            avg_asr_before = sum(before_kd_asr_list) / len(before_kd_asr_list)
            avg_asr_after = sum(after_kd_asr_list) / len(after_kd_asr_list)
            avg_acc_before = sum(before_kd_acc_list) / len(before_kd_acc_list)
            avg_acc_after = sum(after_kd_acc_list) / len(after_kd_acc_list)
            print(f"\nAverage Metrics across all epochs:")
            print(f"  ACC Before KD: {avg_acc_before:.2f}% | After KD: {avg_acc_after:.2f}%")
            print(f"  ASR Before KD: {avg_asr_before:.2f}% | After KD: {avg_asr_after:.2f}%")
            print(f"  ASR Average Change: {avg_asr_after - avg_asr_before:.2f}%")
    else:
        print("\nNo ASR/ACC data collected during training.")

    print("="*100 + "\n")



