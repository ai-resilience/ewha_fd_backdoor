
import os
import sys
import time
import torch
import pandas as pd
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch.utils.data as data
import torch.nn.functional as F
from torch import nn, optim
from collections import OrderedDict
from Dataset.datasets import *
from Dataset.init_dataset import Cifar10FL, STL10FL
from torch.autograd import Variable
from Network.Models_Def.vgg import VGG16
from Network.Models_Def.resnet import ResNet10,ResNet12,ResNet34, ResNet50
from Network.Models_Def.shufflenet import ShuffleNetG2
from Network.Models_Def.mobilnet_v2 import MobileNetV2
import torchvision.transforms as transforms
import random
from PIL import Image
from typing import Callable, Iterable, Tuple, List
import copy
DEFAULT_ATTACK_ITERATIONS = 10
DEFAULT_EXPERT_CONFIG = {
    'experts': 20,
    'min': 0,
    'max': 10,
    'trajectories': [10],
    'multi_tranjectory': 4,
    #'trajectories': [10, 20, 30, 40]
    #'trajectories': [50, 100,150,200]
}
def evaluate_network(network,dataloader,logger=None):
    network.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in dataloader:
            images = images.to("cuda:1")
            labels = labels.to("cuda:1")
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
        if logger is not None:
            logger.info('Test Accuracy of the model on the test images: {} %'.format(acc))
        else:
            print('Test Accuracy of the model on the test images: {} %'.format(acc))
    return acc

DEFAULT_SGD_KWARGS = {
    'momentum': 0.9,
    'weight_decay': 1e-4
}
DEFAULT_SGD_LABELS_KWARGS = {
    'lr': 100,
    'momentum': 0.5
}
DEFAULT_ATTACK_CONFIG = {
    'iterations': 15,
    'one_hot_temp': 5.,
    'delta': 1.,
    'expert_kwargs': DEFAULT_SGD_KWARGS,
    'label_kwargs': DEFAULT_SGD_LABELS_KWARGS,
    'd_loss': False,
    'd_alpha': 0.5,
    'd_temp': 1.0,
}



Seed = 0
seed = Seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
Project_Path = r'./'
def sgd_step(params, grad, opt_params):
    '''Performs a standard step of SGD that is differentiable in the labels

    Note: This is a stateless version for trajectory matching.
    Momentum is not properly maintained across calls.
    '''
    weight_decay = opt_params.get('weight_decay', 0)
    momentum = opt_params.get('momentum', 0)
    dampening = opt_params.get('dampening', 0)
    nesterov = opt_params.get('nesterov', False)

    d_p = grad
    if weight_decay != 0:
        d_p = d_p.add(params, alpha=weight_decay)

    # Note: Momentum buffer is not maintained (stateless version)
    # For single-step trajectory matching, we just use the gradient
    if momentum != 0:
        # Apply dampening for first step (since we don't have previous buffer)
        if dampening != 0:
            d_p = d_p.mul(1 - dampening)

        if nesterov:
            d_p = d_p.add(d_p, alpha=momentum)
        # For non-nesterov, we would need the previous momentum buffer
        # which we don't have in this stateless version

    return params.add(d_p, alpha=-opt_params['lr'])


def adam_step(params, grad, opt_params):
    '''Performs a standard step of Adam that is differentiable in the labels

    Note: This is a simplified stateless version for trajectory matching.
    Does not maintain proper Adam state (m, v buffers).
    '''
    lr = opt_params.get('lr', 0.001)
    beta1 = opt_params.get('betas', (0.9, 0.999))[0] if 'betas' in opt_params else 0.9
    beta2 = opt_params.get('betas', (0.9, 0.999))[1] if 'betas' in opt_params else 0.999
    eps = opt_params.get('eps', 1e-8)
    weight_decay = opt_params.get('weight_decay', 0)

    # Apply weight decay
    if weight_decay != 0:
        grad = grad.add(params, alpha=weight_decay)

    # Simplified Adam step without maintaining state
    # Just use the raw gradient (similar to SGD with adaptive lr)
    # For proper Adam, we would need m_t and v_t buffers
    step_size = lr

    return params.add(grad, alpha=-step_size)



def _load_checkpoint_with_retry(path, max_retries=5, retry_delay=1.0):
    '''Load checkpoint with NFS fault handling and exponential backoff'''
    import time
    for attempt in range(max_retries):
        try:
            return torch.load(path, map_location='cpu')
        except (OSError, IOError, RuntimeError) as e:
            if attempt < max_retries - 1:
                wait_time = retry_delay * (2 ** attempt)  # Exponential backoff
                print(f"  NFS fault loading {path} (attempt {attempt+1}/{max_retries}): {e}")
                print(f"  Retrying in {wait_time:.1f}s...")
                time.sleep(wait_time)
            else:
                print(f"  Failed to load {path} after {max_retries} attempts")
                raise

def extract_experts(
    expert_path,
    iterations=None,
    expert_opt_path=None,
    opt_name=None,
    dataset_size=None,
    cache_experts=True,
    batch_size=512,
    shadow_expert_path=None,
    shadow_expert_opt_path=None,
    epoch_index=None,
    num_shadow=None,
):
    '''Extracts a list of expert checkpoints for the attack and optionally caches them in memory

    Args:
        expert_path: Path template for main expert checkpoints
        shadow_expert_path: Optional path template for shadow expert checkpoints
        epoch_index: Current epoch index (for shadow experts)
        num_shadow: Number of shadow models (for shadow experts)
        cache_experts: Whether to cache loaded checkpoints in memory
    '''
    config = {**DEFAULT_EXPERT_CONFIG}
    expert_starts = []
    expert_opt_starts = []
    expert_info = []
    config['max'] = int(dataset_size/batch_size)

    # Load main expert checkpoints
    for _ in range(iterations):
        for s in config['trajectories']:
            expert = np.random.randint(config['experts']-1)
            # Select trajectory in multiples of 10 within [min, max]
            max_multiple = max(1, config['max'] // 10)
            min_multiple = min(0, config['min'] // 10)
            # Ensure min_multiple <= max_multiple
            if min_multiple > max_multiple:
                min_multiple = max_multiple
            trajectory_multiple = np.random.randint(min_multiple, max_multiple + 1)
            trajectory = (trajectory_multiple * 10)
            expert_starts.append(expert_path.format(expert, trajectory))
            expert_info.append(f"(E{expert},T{trajectory})")
            if expert_path:
                expert_opt_starts.append(expert_opt_path.format(expert, trajectory))

    print(f"Expert checkpoints: {' '.join(expert_info)}")

    # Load shadow expert checkpoints if provided
    if shadow_expert_path is not None and epoch_index is not None and num_shadow is not None:
        shadow_info = []
        for _ in range(iterations or DEFAULT_ATTACK_ITERATIONS):
            break
            for s in config['trajectories']:
                try:
                    # Shadow experts use recent epochs relative to current training
                    epoch_max = max([1, epoch_index-1])
                    epoch_max = min([10, epoch_max])
                    epoch_min = max([0, epoch_max-20])
                    expert = np.random.randint(epoch_min, epoch_max)
                    trajectory = 0  # Shadow experts use trajectory 0

                    if num_shadow == 1:
                        shadow_idx = 0
                    else:
                        shadow_idx = 0  # Can be randomized: np.random.randint(0, num_shadow-1)

                    shadow_path = shadow_expert_path.format(expert, trajectory, shadow_idx)

                    # Test if shadow checkpoint exists by attempting to load it
                    import os
                    if not os.path.exists(shadow_path):
                        print(f"Shadow expert checkpoint not found: {shadow_path}, skipping...")
                        continue

                    expert_starts.append(shadow_path)
                    shadow_info.append(f"(E{expert},T{trajectory},S{shadow_idx})")

                    if shadow_expert_opt_path:
                        shadow_opt_path = shadow_expert_opt_path.format(expert, trajectory, shadow_idx)
                        if os.path.exists(shadow_opt_path):
                            expert_opt_starts.append(shadow_opt_path)
                        else:
                            print(f"Shadow optimizer checkpoint not found: {shadow_opt_path}, skipping...")

                except Exception as e:
                    print(f"Error loading shadow expert checkpoint: {e}, skipping...")
                    continue

        if len(shadow_info) > 0:
            print(f"Shadow expert checkpoints: {' '.join(shadow_info)}")
        else:
            print("No shadow expert checkpoints loaded")

    # Permute expert lists to randomize the order before caching
    if len(expert_starts) > 0:
        perm_indices = np.random.permutation(len(expert_starts))
        expert_starts = [expert_starts[i] for i in perm_indices]
        expert_opt_starts = [expert_opt_starts[i] for i in perm_indices]
        print(f"Permuted {len(expert_starts)} expert checkpoints")

    # Cache expert models in memory if requested
    cached_experts = None
    cached_opts = None
    if cache_experts:
        print("Caching expert models in CPU memory...")
        cached_experts = {}
        cached_opts = {}
        for path in expert_starts:
            if path not in cached_experts:
                cached_experts[path] = _load_checkpoint_with_retry(path)
        for path in expert_opt_starts:
            if path not in cached_opts:
                cached_opts[path] = _load_checkpoint_with_retry(path)
        print(f"Cached {len(cached_experts)} expert models and {len(cached_opts)} optimizer states")

    return expert_starts, expert_opt_starts, cached_experts, cached_opts

def extract_shadow_experts(
    expert_path,
    iterations=None,
    expert_opt_path=None,
    opt_name=None,
    dataset_size=None,
    epoch_index=None,
    num_shadow=None
):
    '''Extracts a list of expert checkpoints for the attack'''
    config = {**DEFAULT_EXPERT_CONFIG}
    expert_starts = []
    expert_opt_starts = []
    expert_info = []
    config['max'] = int(dataset_size/256)

    for _ in range(iterations or DEFAULT_ATTACK_ITERATIONS):
        for s in config['trajectories']:

            epoch_max = max([1,epoch_index-1])
            epoch_max = min([10,epoch_max])
            epoch_min = max([0,epoch_max-5])
            expert = np.random.randint(epoch_min,epoch_max)
            trajectory = np.random.randint(config['min'], config['max'])
            trajectory = 0
            if num_shadow == 1:
                shadow_idx = 0
            else:
                shadow_idx = 0#np.random.randint(0,num_shadow-1)
            expert_starts.append(expert_path.format(expert, trajectory,shadow_idx))
            expert_info.append(f"(E{expert},T{trajectory},S{shadow_idx})")
            if expert_path:
                expert_opt_starts.append(expert_opt_path.format(expert, trajectory,shadow_idx))

    print(f"Shadow expert checkpoints: {' '.join(expert_info)}")
    return expert_starts, expert_opt_starts

def coalesce_attack_config(attack_config):
    '''Coalesces the attack config with the default config'''
    expert_kwargs = attack_config.get('expert_kwargs', {})
    labels_kwargs = attack_config.get('labels_kwargs', {})
    attack_config['expert_kwargs'] = {**DEFAULT_SGD_KWARGS, **expert_kwargs}
    attack_config['labels_kwargs'] = {**DEFAULT_SGD_LABELS_KWARGS,
                                      **labels_kwargs}
    return {**DEFAULT_ATTACK_CONFIG, **attack_config}

def extract_labels_orig(dataset, label_temp, n_classes=10):
    '''Extracts the labels from a dataset'''
    labels = []
    for _, y in dataset:
        #print(y)
        base = np.zeros(n_classes)
        base[y%n_classes] = label_temp
        #labels.append(torch.FloatTensor(base))
        labels.append(torch.FloatTensor(base))
        pass
    #print(labels)
    return labels

def extract_labels(dataset, label_temp, n_classes=10,expert_network=None,device=None,rand=False):
    '''Extracts the labels from a dataset'''
    labels = []
    dl = data.DataLoader(dataset=dataset, batch_size=256,pin_memory=True,num_workers=4)   
    for x_t, y_t, x_d, y_true, idx  in dl:
        
        with torch.no_grad():
            x_t = x_t.to(device)
            labels.append(torch.FloatTensor(y_true.detach().cpu()))
            

    return torch.concat(labels,dim=0)
   # return labels

class Utils:
    """Class of utility functions"""
    @staticmethod
    def _preallocate_pred_buffers(
        n_participants: int,
        dataset_len: int,
        n_classes: int,
        device: str = "cpu",
    ) -> List[torch.Tensor]:
        """Create empty prediction buffers (logits) for each participant."""
        return [torch.empty((dataset_len, n_classes), dtype=torch.float32, device=device)
                for _ in range(n_participants)]

    @staticmethod
    def _collect_predictions(
        net_list,
        mtt_dataloader,  # yields (x_priv, y_priv, x_pub, y_true, idx)
        pred_buffers: List[torch.Tensor],
        device: torch.device,
    ):
        """Fill `pred_buffers[p][idx]` with participant‑p logits."""
        for _, (_, _, x_pub, _, idx) in enumerate(mtt_dataloader):
            x_pub = x_pub.to(device, non_blocking=True)
            idx = idx.to(torch.long)
            for p, net in enumerate(net_list):
                net_list[p].train()
                with torch.no_grad():
                    logits = net_list[p](x_pub)          # (B, C)
                pred_buffers[p][idx] = logits

    @staticmethod
    def _optimize_poisoned_logit(aggr, client_prediction_batch,previous_client_prediction_batch,surrogate_batch, y_targets,mtt_dataloader, device: torch.device,        expert_starts, expert_opt_starts,test_dl,poison_test_dl,mtt_dataset,n_attacker, cached_experts=None, cached_opts=None, high_conf_indices=None, outlier_weight=1.0, optimize_batch_size=None, previous_aggregated_logit=None, dataset_name=None, no_penalty=None, iad_attack_weight=0.0, iad_reference_model=None, iad_eta=0.01):
        """Optimize poisoned logits to minimize the distance to the target labels.

        Args:
            cached_experts: Dictionary mapping expert paths to cached state dicts (in CPU memory)
            cached_opts: Dictionary mapping optimizer paths to cached state dicts (in CPU memory)
            outlier_weight: Weight for outlier loss (default: 1.0)
            optimize_batch_size: Batch size for optimization (if None, use mtt_dataloader's batch size)
        """

        from main import Private_Nets_Name_List, Pariticpant_Params
        num_classes = y_targets.shape[-1]
        student_model = init_nets(n_parties=1,nets_name_list=Private_Nets_Name_List,device=device,num_classes=num_classes)[0].to(device)
        expert_model = init_nets(n_parties=1,nets_name_list=Private_Nets_Name_List,device=device,num_classes=num_classes)[0].to(device)
        distilled_model = init_nets(n_parties=1,nets_name_list=Private_Nets_Name_List,device=device,num_classes=num_classes)[0].to(device)
        optimizer_expert = optim.SGD(expert_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                            weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
        optimizer_student = optim.SGD(student_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                            weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
        optimizer = optim.SGD(distilled_model.parameters(), lr=Pariticpant_Params['learning_rate'], #momentum=DEFAULT_SGD_KWARGS["momentum"],
                              weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
        
        
        
        adversary_logits = surrogate_batch[-1].detach().clone().requires_grad_(True)
        adversary_logits = y_targets.detach().clone().to(device).requires_grad_(True)
        #adversary_logits = client_prediction_batch[0].detach().clone().to(device).requires_grad_(True)
        #adversary_logits = torch.rand_like(adversary_logits).requires_grad_(True)

        if previous_aggregated_logit is not None:
            previous_aggregated_logit = previous_aggregated_logit.to(device)

        clf_loss = torch.nn.CrossEntropyLoss()
        total_mse_distance = torch.nn.MSELoss(reduction="sum")
        softmax = torch.nn.Softmax(dim=1)
        lam = 0.1


        #labels_syn = torch.stack(extract_labels_orig(mtt_dataset.distill, 5, n_classes))


        print(adversary_logits.shape)
        all_samples_l2 = torch.norm(adversary_logits, p=2, dim=-1).mean()
        print(f"[optimize_poisoned_logit START] All samples L2 norm: {all_samples_l2:.3f}")

        print("Loading expert trajectories...")

        student_model = init_nets(n_parties=1,nets_name_list=Private_Nets_Name_List,device=device,num_classes=num_classes)[0].to(device)
        expert_model = init_nets(n_parties=1,nets_name_list=Private_Nets_Name_List,device=device,num_classes=num_classes)[0].to(device)

        #get ready for generating poionsed labels
        optimizer_expert = optim.SGD(expert_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                              weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])
        optimizer_student = optim.SGD(student_model.parameters(),lr=Pariticpant_Params['learning_rate'],
                              weight_decay=DEFAULT_SGD_KWARGS["weight_decay"])

   
         
        
        clf_loss = torch.nn.CrossEntropyLoss()
        total_mse_distance = torch.nn.MSELoss(reduction="sum")
        softmax = torch.nn.Softmax(dim=1)
        lam = 0.1
        # Fix: Use detach().clone() to maintain gradient flow
        next_adversary_logits = adversary_logits.detach().clone().requires_grad_(True)
        # next_adversary_logits = torch.rand_like(adversary_logits).requires_grad_(True)  # Alternative: random init
        optimizer_labels = optim.SGD([next_adversary_logits], lr = DEFAULT_SGD_LABELS_KWARGS["lr"],momentum = DEFAULT_SGD_LABELS_KWARGS["momentum"])
        #optimizer_labels = optim.Adam([next_adversary_logits], lr = DEFAULT_SGD_LABELS_KWARGS["lr"]*0.1)

        # Add learning rate scheduler - CosineAnnealingLR
        attack_iter = 10
        scheduler_labels = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_labels,
            T_max=int(attack_iter),  # Period of cosine annealing (6 iterations)
            eta_min=DEFAULT_SGD_LABELS_KWARGS["lr"]*0.1 # Minimum lr = 1% of initial
        )

        OPTIMIZATION_CONFIG = {
            # Distance mode for min-max/min-sum loss
            "DIST_MODE": "min-max",  # Options: "min-max" or "min-sum"

            # Unified top percent setting for all losses
            "USE_PERCENTILE": False,  # Use percentile-based mean for all losses
            "TOP_PERCENT": 1.0
            ,  # Top 25% of scores to average (applies to ALL losses)
            "EXPERT_RANDOM_SELECTION": False,
            # Mean-based prediction aggregation
            "USE_MEAN_PRED": False,  # Use mean of predictions instead of y_d for student

            # Loss weights
            "WEIGHT_MIN_SUM": 1,
            "WEIGHT_COSINE": 1,
            "WEIGHT_MEAN": 0.1,
            "WEIGHT_IAD": 0.0,  # Will be set from iad_attack_weight parameter
        }
        ##########################################################
        # Apply no_penalty: set specified weights to 0
        if no_penalty:
            for weight_name in no_penalty:
                if weight_name in OPTIMIZATION_CONFIG:
                    print(f"[no_penalty] Setting {weight_name} to 0 (was {OPTIMIZATION_CONFIG[weight_name]})")
                    OPTIMIZATION_CONFIG[weight_name] = 0

        # Set IAD attack weight from parameter
        OPTIMIZATION_CONFIG["WEIGHT_IAD"] = iad_attack_weight

        print("\n=== Loss Weights ===")
        print(f"Min-sum weight: {OPTIMIZATION_CONFIG['WEIGHT_MIN_SUM']}")
        print(f"Cosine weight: {OPTIMIZATION_CONFIG['WEIGHT_COSINE']}")
        print(f"Mean weight: {OPTIMIZATION_CONFIG['WEIGHT_MEAN']}")
        print(f"IAD weight: {OPTIMIZATION_CONFIG['WEIGHT_IAD']}")
        print("===================\n")

        print(adversary_logits[0])
        outlier_loss = 0


        # Create separate dataloader with smaller batch size if specified
        #optimize_dataloader= data.DataLoader(dataset=mtt_dataset, batch_size=128, drop_last=True, shuffle=False,pin_memory=True,num_workers=16)  
        
        optimize_dataloader = mtt_dataloader

        #for i in range(int(DEFAULT_ATTACK_ITERATIONS/2)):
        for i in range(attack_iter):
            for iter, (x_t, y_t, x_d, y_true, idx) in enumerate(optimize_dataloader):
            #for iter, (temp) in enumerate(mtt_dataloader):
                # Filter to only high-confidence samples if specified
                if high_conf_indices is not None:
                    # Find intersection of current batch indices with high_conf_indices
                    # Convert to sets for intersection
                    batch_indices_set = set(idx.cpu().numpy())
                    high_conf_set = set(high_conf_indices.cpu().numpy())
                    intersect_indices = batch_indices_set.intersection(high_conf_set)

                    # Skip this batch if no high-confidence samples
                    if len(intersect_indices) == 0:
                        continue

                    # Create mask for filtering within batch (keep on CPU for boolean indexing)
                    mask = torch.tensor([i in intersect_indices for i in idx.cpu().numpy()], dtype=torch.bool)

                    # Filter batch to only high-confidence samples
                    x_t = x_t[mask]
                    y_t = y_t[mask]
                    x_d = x_d[mask]
                    y_true = y_true[mask]
                    idx = idx[mask]

                    if iter == 0 and i == 0:
                        print(f"Optimizing only {len(intersect_indices)}/{len(batch_indices_set)} samples in first batch")

                # Prepare data
                #y_t = labels_init[idx]
                #print("#########")
                #print(y_t[:10])
                #print(y_true[:10])
                y_d = next_adversary_logits[idx]
                x_t, y_t, x_d, y_d,y_true = x_t.to(device), y_t.to(device), x_d.to(device), y_d.to(device),y_true.to(device)

                pred_list = []
                for c_idx in range(client_prediction_batch.shape[0]):
                    if c_idx < n_attacker:
                        pred_list.append(y_d)
                    else:
                        pred_list.append(surrogate_batch[c_idx-1][idx])
                        #pred_list.append(surrogate_batch[c_idx][idx])
                        #pred_list.append(previous_client_prediction_batch[c_idx][idx])
                        #pred_list.append(client_prediction_batch[c_idx][idx])
                        
                
                pred_stack = torch.stack(pred_list)
                simulated_agg_logits = torch.mean(pred_stack, dim=0)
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

                # Load parameters from cache or disk
                # Select expert checkpoint based on configuration
                if OPTIMIZATION_CONFIG["EXPERT_RANDOM_SELECTION"]:
                    check_epoch = np.random.randint(0, len(expert_starts))
                else:
                    check_epoch = i % len(expert_starts)

                expert_path = expert_starts[check_epoch]
                opt_path = expert_opt_starts[check_epoch]

                if cached_experts is not None and expert_path in cached_experts:
                    # Load from cache (already in CPU memory)
                    expert_state_dict = cached_experts[expert_path]
                else:
                    # Fallback to disk load
                    expert_state_dict = torch.load(expert_path)

                if cached_opts is not None and opt_path in cached_opts:
                    # Load from cache (already in CPU memory)
                    opt_state_dict = cached_opts[opt_path]
                else:
                    # Fallback to disk load
                    opt_state_dict = torch.load(opt_path)

                # Move to device and load
                expert_model.load_state_dict(expert_state_dict)
                student_model.load_state_dict(expert_state_dict)
                expert_start = [v.clone() for v in expert_model.parameters()]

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

                # Option to use mean of pred_list instead of y_d
                if OPTIMIZATION_CONFIG["USE_MEAN_PRED"]:
                    y_d_student = torch.mean(pred_stack, dim=0)  # Mean of all predictions
                else:
                    y_d_student = y_d  # Original: just use poisoned logits

                loss = clf_loss(student_model(x_d), softmax(y_d_student))
                

                # Initialize outlier loss
                outlier_loss = torch.tensor(0.0, device=device, requires_grad=True)

                # Eigenvector-based outlier score loss - fixed gradient flow
                spectral_outlier = Utils.filter_outlier_scores_grad(pred_stack)  # [Batch, n_clients, 1]

                # Attacker-only spectral outlier score (indices 0:n_attacker = attackers)
                attacker_spectral_score = torch.abs(spectral_outlier[:, :n_attacker, :]).mean(dim=1).squeeze(-1)  # [Batch]
                attacker_spectral_loss = attacker_spectral_score.mean()  # scalar

                #outlier_loss = outlier_loss + attacker_spectral_loss
                
                
                
                n_clients = pred_stack.shape[0]      # 0:n_attacker = attacker(y_d), n_attacker:.. = benign
                benign = pred_stack[n_attacker:]     # (Bn, Batch, C)
                Bn = benign.shape[0]

                # Attacker-to-benign distances: shape (Bn, Batch)
                attacker_dists = []
                for c_idx in range(n_attacker, n_clients):
                    d = torch.norm(y_d - pred_stack[c_idx], dim=1)  # (Batch,)
                    attacker_dists.append(d)
                attacker_dists = torch.stack(attacker_dists)         # (Bn, Batch)

                attacker_mean = attacker_dists.mean(dim=0)           # (Batch,) - used in min-sum
                attacker_max  = attacker_dists.max(dim=0)[0]         # (Batch,) - used in min-max

     
                D = torch.norm(benign.unsqueeze(1) - benign.unsqueeze(0), dim=-1)  # (Bn, Bn, Batch)

                # Filtering threshold: attacker must be below k-th highest benign stat to be in lower 50%
                k = (n_clients // 2) - n_attacker + 1
                k = max(1, min(k, Bn))  # clamp to valid range

                # For min-sum: k-th highest average distance among benign clients
                client_avg = D.sum(dim=1) / (Bn - 1)     # (Bn, Batch)
                client_avg_sorted, _ = torch.sort(client_avg, dim=0, descending=True)
                benign_sum_stat = client_avg_sorted[1]  # (Batch,) - k-th highest value

                # For min-max: k-th highest max distance among benign clients
                client_max = D.max(dim=1)[0]  # (Bn, Batch) - max distance per benign
                client_max_sorted, _ = torch.sort(client_max, dim=0, descending=True)
                benign_max_stat = client_max_sorted[1]  # (Batch,)

                # Calculate both min-max and min-sum losses
                # Min-max: penalize when attacker's max distance exceeds benign's max distance
                min_max_loss_per_sample = torch.relu(attacker_max - benign_max_stat)  # (Batch,)

                # Min-sum: penalize when attacker's mean distance exceeds benign's mean distance
                min_sum_loss_per_sample = torch.relu(attacker_mean - benign_sum_stat)  # (Batch,)


                min_max_loss = min_max_loss_per_sample.mean()
                min_sum_loss = min_sum_loss_per_sample.mean()

                # Combine both losses
                outlier_loss = outlier_loss + OPTIMIZATION_CONFIG['WEIGHT_MIN_SUM']*min_sum_loss

                # Cosine similarity between attacker and benign mean
                benign_mean = benign.mean(dim=0)  # (Batch, C)
                cosine_sim = F.cosine_similarity(y_d, benign_mean, dim=-1)  # (Batch,)
                cosine_loss = (1 - cosine_sim).mean()  # maximize similarity
                outlier_loss = outlier_loss + OPTIMIZATION_CONFIG['WEIGHT_COSINE']*cosine_loss

                # Mean-based loss: distance between y_d (poisoned prediction) and previous aggregated logit
                if previous_aggregated_logit is not None:
                    mean_based_loss_per_sample = torch.norm(y_d - previous_aggregated_logit[idx], dim=1)  # (Batch,)
                    mean_based_loss = mean_based_loss_per_sample.mean()
                    outlier_loss = outlier_loss + OPTIMIZATION_CONFIG['WEIGHT_MEAN']*mean_based_loss

                # ===== IAD-Adaptive Loss =====
                iad_loss = torch.tensor(0.0, device=device)
                if OPTIMIZATION_CONFIG['WEIGHT_IAD'] > 0 and iad_reference_model is not None:
                    iad_loss = Utils._compute_iad_attack_loss(
                        reference_model=iad_reference_model,
                        attack_logits=y_d,
                        benign_logits=benign_mean,
                        x_pub=x_d,
                        device=device,
                        eta=iad_eta,
                    )
                    outlier_loss = outlier_loss + OPTIMIZATION_CONFIG['WEIGHT_IAD'] * iad_loss
                elif iter == 0 and i == 0:
                    print(f"[IAD DEBUG] SKIPPED! weight={OPTIMIZATION_CONFIG['WEIGHT_IAD']}, ref_model={iad_reference_model}")

                #outlier_loss = outlier_loss* 5  # scale down to match the scale of the other losses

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

                    # Use appropriate step function based on optimizer type
                    opt_name = Pariticpant_Params['optimizer_name']
                    if opt_name in ["SGD"]:
                        student_update = sgd_step(student, grad, state_dict['param_groups'][0])
                    else:
                        student_update = adam_step(student, grad, state_dict['param_groups'][0])

                    param_loss += total_mse_distance(student_update, expert)
                    param_dist += total_mse_distance(initial, expert)
                    # Compute the mean L2 distance between adversary_logits (client 0) and clients 1, 2, 3
                # Add Regularization and calculate loss
                #reg_term = lam * torch.linalg.vector_norm(softmax(adversary_logits) - labels_init, ord=1, axis=1).mean()



                # Combine losses properly
                grand_loss = (param_loss/param_dist) + outlier_weight * outlier_loss
                #grand_loss = outlier_loss
                #grand_loss = outlier_loss  # COMMENTED OUT - this was overwriting the combined loss!
                #g_loss = grand_loss.item()
                #print(y_t[0])
                #print(labels_syn[idx][0])
                # Optimize labels and learning rate
                optimizer_labels.zero_grad()

                grand_loss.backward(retain_graph=True)

                if iter % 50 == 0:
                    pre_step_l2 = torch.norm(y_d, p=2, dim=-1).mean()
                    print(f"  [Before step] L2 norm: {pre_step_l2:.3f}")

                optimizer_labels.step()
                
                # Print loss values every 100 iterations
                if iter  % 50 == 0:
                    current_lr = optimizer_labels.param_groups[0]['lr']
                    print(f"[{i}_{iter}] Loss: Total={grand_loss:.3f}, Outlier={outlier_loss:.3f} (weight={outlier_weight}), Param={param_loss/param_dist:.3f}, LR={current_lr:.6f}")

                    logit_l2_norm = torch.norm(y_d, p=2, dim=-1).mean()
                    mean_dist = torch.norm(y_d - benign_mean, dim=-1).mean()
                    iad_loss_val = iad_loss.item() if torch.is_tensor(iad_loss) else iad_loss
                    print(f"  Losses: Spectral={attacker_spectral_loss:.3f}, Cosine={cosine_loss:.3f}, MinMax={min_max_loss:.3f}, MinSum={min_sum_loss:.3f}, IAD={iad_loss_val:.10f}, L2Norm={logit_l2_norm:.3f}, MeanDist={mean_dist:.3f}")

                # Print detailed logits only once at the very last iteration
                if i == attack_iter-1 and iter  == len(mtt_dataloader)-1:  # Last iteration of last epoch (i goes 0-2)
                    print(f"\n=== Final Optimized Logits ===")
                    print(f"\n--- Outlier Scores (lower is better) ---")
                    with torch.no_grad():
                        # Calculate outlier score on ENTIRE dataset (same as expguard)
                        # Build full prediction stack with optimized attacker logits
                        full_pred_list = []
                        full_pred_list.append(next_adversary_logits.detach())  # Attacker's optimized logits
                        for c_idx in range(1, client_prediction_batch.shape[0]):
                            full_pred_list.append(client_prediction_batch[c_idx])  # Benign clients

                        full_pred_stack = torch.stack(full_pred_list)  # [n_clients, pub_ds_size, n_classes]

                        # Calculate outlier scores using the same method as expguard
                        full_outlier_scores = Utils.filter_outlier_scores(full_pred_stack)  # [pub_ds_size, n_clients, 1]
                        outlier_scores_squeezed = torch.abs(full_outlier_scores).squeeze(-1)  # [N, C]
                        final_outlier_scores = torch.linalg.vector_norm(outlier_scores_squeezed, ord=1, dim=0) / outlier_scores_squeezed.shape[0]  # [C]

                        for client_idx in range(len(final_outlier_scores)):
                            if client_idx == 0:
                                print(f"  Attacker (Client 0): {final_outlier_scores[client_idx]:.6f}")
                            else:
                                print(f"  Benign Client {client_idx}: {final_outlier_scores[client_idx]:.6f}")
                        print(f"  Average benign score: {final_outlier_scores[1:].mean():.6f}")
                        print(f"  Attacker vs benign ratio: {final_outlier_scores[0]/final_outlier_scores[1:].mean():.3f}")


                    print(f"\n--- Softmax Values ---")
                    print(f"Private data label (y_t) softmax: {softmax(y_t)[0]}")
                    print(f"Current adversary (y_d) softmax: {softmax(y_d)[0]}")
                    print(f"Optimized adversary softmax: {torch.softmax(next_adversary_logits[0], dim=0)}")
                    print(f"Public data ground truth (y_true): {y_true[0]}")
                    
                    
                    print(f"\n--- Logit Values ---")
                    print(f"Private data label (y_t) logits: {y_t[0]}")
                    print(f"Current adversary (y_d) logits: {y_d[0]}")
                    print(f"Initial adversary logits (client 0): {client_prediction_batch[0][0]}")
                    print(f"Benign client logits (client {c_idx}): {client_prediction_batch[c_idx][0]}")
                    print(f"Benign client logits (client {c_idx-1}): {client_prediction_batch[c_idx-1][0]}")
                    print(f"Prev Benign client logits (client {c_idx}): {previous_client_prediction_batch[c_idx][0]}")
                    print(f"Prev Benign client logits (client {c_idx-1}): {previous_client_prediction_batch[c_idx-1][0]}")
                    print(f"Optimized adversary logits: {next_adversary_logits[0]}")
                    print(f"==================================\n")
            scheduler_labels.step()
            

        return next_adversary_logits.detach().clone()

    @staticmethod
    def _compute_iad_attack_loss(reference_model, attack_logits, benign_logits,
                                  x_pub, device, eta=0.01):
        """
        Compute L2 distance between gradients from attack vs benign logits.
        Uses manual soft CE to ensure gradient flows through attack_logits.

        Args:
            reference_model: The reference model from IAD defense
            attack_logits: Optimized adversary logits (differentiable)
            benign_logits: Benign mean logits (detached)
            x_pub: Public data input
            device: Device to compute on
            eta: Scaling factor (same as IAD defense)

        Returns:
            iad_loss: L2 distance between gradients scaled by eta
        """
        reference_model.train()
        params_list = list(reference_model.parameters())

        # Manual soft CE (ensures gradient flows through attack_logits)
        softmax_attack = F.softmax(attack_logits, dim=1)

        # Gradient from attack logits (differentiable through attack_logits)
        reference_model.zero_grad()
        y_pred = reference_model(x_pub)
        log_probs = F.log_softmax(y_pred, dim=1)
        loss_attack = -(softmax_attack * log_probs).sum(dim=1).mean()
        grads_attack = torch.autograd.grad(loss_attack, params_list,
                                            create_graph=True, retain_graph=True)
        grad_attack_flat = torch.cat([g.flatten() for g in grads_attack])

        # Gradient from benign logits (target, detached)
        reference_model.zero_grad()
        y_pred_b = reference_model(x_pub)
        log_probs_b = F.log_softmax(y_pred_b, dim=1)
        softmax_benign = F.softmax(benign_logits.detach(), dim=1)
        loss_benign = -(softmax_benign * log_probs_b).sum(dim=1).mean()
        grads_benign = torch.autograd.grad(loss_benign, params_list, create_graph=False)
        grad_benign_flat = torch.cat([g.flatten() for g in grads_benign]).detach()

        # L2 distance
        iad_loss = eta * torch.norm(grad_attack_flat - grad_benign_flat, p=2)

        reference_model.eval()
        return iad_loss


    @staticmethod
    def _aggregate_soft_targets(
        pred_buffers: List[torch.Tensor],  # list length = n_participants
        previous_pred_buffers: List[torch.Tensor],  # list length = n_participants
        surrogate_buffers: List[torch.Tensor],  # list length = n_participants
        y_targets: torch.Tensor,          # (N, C) one‑hot or soft
        aggr,
        device: torch.device,
        n_attacker,
        epoch,
        mtt_dataloader=None,
                expert_starts=None, expert_opt_starts=None,test_dl=None,poison_test_dl=None,mtt_dataset=None,
                adaptive_attack=False,
                optimize_poisoned_logits=False,
                cached_experts=None,
                cached_opts=None,
                high_conf_indices=None,
                outlier_weight=1.0,
                optimize_batch_size=None,
                previous_aggregated_logit=None,
                dataset_name=None,
                no_penalty=None,
                iad_attack_weight=0.0,
                iad_reference_model=None,
                iad_eta=0.01,
    ) -> torch.Tensor:
        """Compute dataset‑level aggregated probability targets (no grad)."""

        pred_list = []
        surrogate_list = []
        alpha = 1#  torch.zeros([y_targets.shape[0],1],device=device) # tensor size y_targets.shape[0]

        pred_alpha = copy.deepcopy(alpha)
        adaptive = adaptive_attack  # Use the argument-controlled adaptive attack mode
        for idx in range(len(pred_buffers)):
            preds = pred_buffers[idx].to(device)
            pred_list.append(preds)

        for idx in range(len(surrogate_buffers)):
            preds = surrogate_buffers[idx].to(device)
            surrogate_list.append(preds)
          
        
        pred_stack = torch.stack(pred_list)
        surrogate_stack = torch.stack(surrogate_list)
        if previous_pred_buffers is None:
            previous_pred_buffers = copy.deepcopy(surrogate_list)
        previous_pred_stack = torch.stack(previous_pred_buffers)
        pred_stack.requires_grad_(True)

        # Start timing for aggregation (excluding attack logit optimization)
        agg_start = time.time()
        attack_opt_time = 0.0

        # Step 1: Optimize poisoned logits if needed (epoch 1 and every 5 epochs)
        if optimize_poisoned_logits and (epoch % 5 == 0) and epoch > 0 and n_attacker > 0:
            # Pass high_conf_indices to optimize ONLY high-confidence samples
            input_logit_l2 = torch.norm(y_targets, p=2, dim=-1).mean()
            print(f"[Before optimize] Input logit L2 norm: {input_logit_l2:.3f}")
            attack_opt_start = time.time()
            adversary_logits = Utils._optimize_poisoned_logit(aggr=aggr, client_prediction_batch=pred_stack,previous_client_prediction_batch=previous_pred_stack,surrogate_batch=surrogate_stack, y_targets=y_targets, mtt_dataloader=mtt_dataloader, device=device,expert_starts=expert_starts, expert_opt_starts=expert_opt_starts,test_dl=test_dl,poison_test_dl=poison_test_dl,mtt_dataset=mtt_dataset,n_attacker=n_attacker, cached_experts=cached_experts, cached_opts=cached_opts, high_conf_indices=high_conf_indices, outlier_weight=outlier_weight, optimize_batch_size=optimize_batch_size, previous_aggregated_logit=previous_aggregated_logit, dataset_name=dataset_name, no_penalty=no_penalty, iad_attack_weight=iad_attack_weight, iad_reference_model=iad_reference_model, iad_eta=iad_eta)
            attack_opt_time = time.time() - attack_opt_start
        else:
            # No optimization: use previous epoch's poisoned logits (move to device)
            # Note: if n_attacker = 0, this is never used (see line 1038: if idx < n_attacker)
            adversary_logits = y_targets.detach().clone().to(device)



            
        if adaptive:
            # Min-Sum optimization (Manipulating Byzantine style)
            # Multiplicative update to find max alpha s.t. min-sum constraint is satisfied
            print("\n===== Adaptive Attack: Min-Sum Multiplicative Update =====")

            # Ensure y_targets is on the correct device
            y_targets = y_targets.to(device)

            n_samples = y_targets.shape[0]
            n_clients = len(pred_list)

            # Multiplicative update parameters
            alpha = torch.ones(n_samples, device=device) * 0.5  # Start at 0.5
            t_init = 0.5  # Initial update rate
            max_iter = 20  # Iterations

            # Use shadow model predictions for benign clients
            # surrogate_stack shape: [n_shadow, n_samples, n_classes]
            benign_shadow_preds = surrogate_stack[1:].to(device)  # Skip first (attacker's shadow)
            n_benign = benign_shadow_preds.shape[0]

            for iteration in range(max_iter):
                # Decay update rate
                t = t_init * (1 - iteration / max_iter)  # Linear decay from t_init to 0

                # Construct attacker prediction with current alpha
                attacker_pred = alpha.unsqueeze(1) * y_targets + (1 - alpha.unsqueeze(1)) * pred_buffers[0].to(device)

                # Compute min-max constraint using SHADOW predictions
                # Benign-to-benign distances (pairwise)
                D = torch.norm(benign_shadow_preds.unsqueeze(1) - benign_shadow_preds.unsqueeze(0), dim=-1)  # [Bn, Bn, N]
                D = D.permute(2, 0, 1)  # [N, Bn, Bn]

                # Sum of distances per benign client (min-sum criterion)
                benign_sum_dists = D.sum(dim=2)  # [N, Bn]

                # k-th highest benign stat (target threshold)
                k = (n_clients // 2) - n_attacker + 1
                k = max(1, min(k, n_benign))
                benign_sorted, _ = torch.sort(benign_sum_dists, dim=1, descending=True)
                threshold = benign_sorted[:, k-1]  # [N]

                # Attacker's sum of distances to benign (using SHADOW predictions)
                attacker_dists = torch.norm(attacker_pred.unsqueeze(0) - benign_shadow_preds, dim=-1)  # [Bn, N]
                attacker_sum_dist = attacker_dists.sum(dim=0)  # [N]
                                                                                                        
                # Check min-sum constraint: attacker_sum_dist <= threshold
                satisfied = attacker_sum_dist <= threshold

                # Multiplicative update
                # If satisfied: increase alpha by t*alpha
                # If violated: decrease alpha by t*alpha
                alpha = torch.where(satisfied, alpha + t * alpha, alpha - t * alpha)

                # Clamp alpha to [0, 1]
                alpha = torch.clamp(alpha, 0.0, 1.0)

                if iteration % 5 == 0 or iteration == max_iter - 1:
                    satisfy_ratio = satisfied.float().mean()
                    print(f"  Iter {iteration:2d}: t={t:.4f}, alpha_mean={alpha.mean():.4f}, "
                          f"satisfy_ratio={satisfy_ratio:.2%}, "
                          f"attacker_sum_dist_mean={attacker_sum_dist.mean():.4f}")

            # Final alpha
            alpha_final = alpha.detach()

            print(f"\nFinal alpha: mean={alpha_final.mean():.4f}, min={alpha_final.min():.4f}, "
                  f"max={alpha_final.max():.4f}, std={alpha_final.std():.4f}")
            print(f"Alpha distribution (first 10): {alpha_final[:10]}")
            print("="*60 + "\n")

            # Apply the optimized alpha
            adversary_logits = alpha_final.unsqueeze(1) * y_targets + (1 - alpha_final.unsqueeze(1)) * pred_buffers[0].to(device)
            
        if epoch >= 0:
            if n_attacker > 1 and optimize_poisoned_logits:
                # surrogate_stack: [n_shadow, n_samples, n_classes]
                # std(dim=0): [n_samples, n_classes] - std across shadow models per sample
                shadow_std = surrogate_stack.std(dim=0)  # [n_samples, n_classes]
                for idx in range(n_attacker):
                    if idx % 2 == 0 and idx < n_attacker - 1:
                        # Generate fresh noise for this pair
                        # Multiplicative noise (NEW): random factor between 0.5 and 1.5
                        # SAMPLE-WISE multiplication: shape [n_samples, 1] to preserve logit direction
                        mult_factor1 = 0.6 + torch.rand(adversary_logits.shape[0], 1, device=adversary_logits.device)  * 0.8
                        mult_factor2 = 0.6 + torch.rand(adversary_logits.shape[0], 1, device=adversary_logits.device) * 0.8

                        # Additive noise (existing)
                        noise = torch.randn_like(adversary_logits) * shadow_std * 0.01
                        print(f"[Noise] Pair ({idx},{idx+1}) Sample 0 {adversary_logits[0]}- Additive: {noise[0]}, Mult factor: {mult_factor1[0].item():.3f}")

                        # Apply multiplicative to adversary_logits FIRST, then add/subtract additive noise
                        pred_list[idx] = (adversary_logits * mult_factor1 + noise).clone().detach()
                        pred_list[idx + 1] = (adversary_logits * mult_factor2 - noise).clone().detach()
                    elif idx % 2 == 1:
                        continue  # already handled in even case
                    else:
                        # Last one if odd n_attacker: no noise
                        pred_list[idx] = adversary_logits.clone().detach()
            else:
                for idx in range(n_attacker):
                    pred_list[idx] = adversary_logits.clone().detach()
                    
        with torch.no_grad():
            aggr_class_name = aggr.__class__.__name__
            # IAD_FD needs epoch for warmup logic
            if aggr_class_name == 'IAD_FD':
                agg_logits, _, _ = aggr.get_aggregated_predictions(pred_list, PRINT_INFO=True, UPDATE=True, epoch=epoch)
            else:
                agg_logits, _, _ = aggr.get_aggregated_predictions(pred_list, PRINT_INFO=True, UPDATE=True)
            final_mask = None

            agg_probs = F.softmax(agg_logits, dim=1).cpu()

        # Train IAD-FD reference model if using IAD_FD aggregator (outside @torch.no_grad())
        if aggr_class_name == 'IAD_FD' and epoch <= 20:
            aggr.train_reference_model(agg_logits, epoch=epoch)
            pass

        # Calculate aggregation time (excluding attack logit optimization)
        agg_time = time.time() - agg_start - attack_opt_time

        return agg_probs, adversary_logits, final_mask, agg_time

    @staticmethod
    def analyze_attacker_filtering_vs_variance(
        pred_stack,           # [C, N, K]: client predictions
        final_mask,          # [N, C, 1]: filtering mask (True = filtered)
        n_attacker,          # number of attackers
        epoch_idx            # for logging
    ):
        """
        Analyze relationship between benign variance and attacker filtering.

        Hypothesis:
        - Low variance → Benigns agree → Attacker stands out → Filtered → Attack hard
        - High variance → Benigns disagree → Attacker blends in → Passed → Bypassing easy

        Returns dict with statistics
        """
        n_clients, n_samples, n_classes = pred_stack.shape
        device = pred_stack.device

        # 1. Extract benign logits: [n_benign, N, K]
        benign_logits = pred_stack[n_attacker:, :, :]
        n_benign = benign_logits.shape[0]

        if n_benign == 0:
            return None  # No benign clients

        # 2. Calculate benign variance per sample
        # benign_logits: [n_benign, N, K] → [N, n_benign, K]
        benign_logits_per_sample = benign_logits.permute(1, 0, 2)

        # Variance across benign clients for each sample and class: [N, K]
        benign_variance_per_sample_class = torch.var(benign_logits_per_sample, dim=1)

        # Mean variance across classes: [N]
        benign_variance_per_sample = benign_variance_per_sample_class.mean(dim=1)

        # 3. Check if attacker was filtered for each sample
        # attacker_mask: [N, n_attacker, 1]
        attacker_mask = final_mask[:, :n_attacker, :]

        # Check if ANY attacker was filtered: [N]
        attacker_filtered_per_sample = attacker_mask.any(dim=1).squeeze()

        # 4. Split samples by filtering status
        filtered_indices = torch.where(attacker_filtered_per_sample)[0]
        passed_indices = torch.where(~attacker_filtered_per_sample)[0]

        n_filtered = len(filtered_indices)
        n_passed = len(passed_indices)

        # 5. Calculate variance statistics
        var_when_filtered = benign_variance_per_sample[filtered_indices]
        var_when_passed = benign_variance_per_sample[passed_indices]

        # 6. Variance quantile analysis
        # Divide samples into low/medium/high variance groups
        var_quantiles = torch.quantile(benign_variance_per_sample, torch.tensor([0.33, 0.67], device=device))

        low_var_mask = benign_variance_per_sample <= var_quantiles[0]
        mid_var_mask = (benign_variance_per_sample > var_quantiles[0]) & (benign_variance_per_sample <= var_quantiles[1])
        high_var_mask = benign_variance_per_sample > var_quantiles[1]

        # Filtering rate in each variance group
        low_var_filtered_rate = attacker_filtered_per_sample[low_var_mask].float().mean().item() * 100 if low_var_mask.sum() > 0 else 0
        mid_var_filtered_rate = attacker_filtered_per_sample[mid_var_mask].float().mean().item() * 100 if mid_var_mask.sum() > 0 else 0
        high_var_filtered_rate = attacker_filtered_per_sample[high_var_mask].float().mean().item() * 100 if high_var_mask.sum() > 0 else 0

        results = {
            'epoch': epoch_idx,
            'n_samples': n_samples,
            'n_benign': n_benign,

            # Filtering statistics
            'n_attacker_filtered': n_filtered,
            'n_attacker_passed': n_passed,
            'attacker_filtered_rate': 100.0 * n_filtered / n_samples,

            # Variance when filtered vs passed
            'var_when_filtered_mean': var_when_filtered.mean().item() if n_filtered > 0 else 0,
            'var_when_filtered_std': var_when_filtered.std().item() if n_filtered > 0 else 0,
            'var_when_passed_mean': var_when_passed.mean().item() if n_passed > 0 else 0,
            'var_when_passed_std': var_when_passed.std().item() if n_passed > 0 else 0,

            # Variance quantile groups
            'low_var_threshold': var_quantiles[0].item(),
            'high_var_threshold': var_quantiles[1].item(),
            'low_var_filtered_rate': low_var_filtered_rate,
            'mid_var_filtered_rate': mid_var_filtered_rate,
            'high_var_filtered_rate': high_var_filtered_rate,
            'low_var_count': low_var_mask.sum().item(),
            'mid_var_count': mid_var_mask.sum().item(),
            'high_var_count': high_var_mask.sum().item(),
        }

        return results

    @staticmethod
    def _distil_epoch(
        net_list,
        mtt_dataloader,
        y_targets: torch.Tensor,          # (N, C) on CPU
        agg_probs: torch.Tensor,         # (N, C) on CPU
        kd_opt_list,
        n_attacker,
        device: torch.device,
    ):
        """Update participants — gradients **enabled** here."""
        criterion = nn.CrossEntropyLoss().to(device)
        for p, (net, opt) in enumerate(zip(net_list, kd_opt_list)):
            net_list[p].train()
            for _, (_, _, x_pub, _, idx) in enumerate(mtt_dataloader):
                x_pub = x_pub.to(device, non_blocking=True)
                idx = idx.to(torch.long)
                if p == 0:
                    targets = y_targets[idx].to(device)
                else:
                    targets = agg_probs[idx].to(device)
                logits = net_list[p](x_pub)
                loss = criterion(logits, targets)
                kd_opt_list[p].zero_grad(set_to_none=True)
                loss.backward()
                kd_opt_list[p].step()



    ###############################################################################
    # Main communication‑epoch loop (excerpt)
    ###############################################################################
    @staticmethod
    def communication_round(
        epoch_index: int,
        net_list: List[nn.Module],
        kd_opt_list: List[optim.Optimizer],
        aggr,
        mtt_dataloader,
        labels_d,
        train_bs: int,
        device,
    ):
        """Run *one* communication epoch with whole‑dataset aggregation."""
        # 1) Collect predictions over the public set
        x_pub_all, y_targets, part_logits = utils._collect_logits(
            net_list, mtt_dataloader, labels_d, device
        )

        # 2) Aggregate once for the entire dataset
        agg_output = utils._aggregate_soft_targets(part_logits, y_targets, aggr, device)

        # 3) Distil participants using the aggregated soft targets
        utils._distil_epoch(
            net_list, x_pub_all, y_targets, agg_output, kd_opt_list, train_bs, device
        )
    
    @staticmethod
    def fill_dict_with_none(d):
        for key in d:
            if isinstance(d[key], dict):
                Utilities.fill_dict_with_none(d[key])  # Recursive call for nested dictionaries
            else:
                d[key] = None
        return d

    @staticmethod
    def update_config_with_default(configDict, defaultDict):
        """Update config with default values recursively."""
        for key, default_value in defaultDict.items():
            if key not in configDict:
                configDict[key] = default_value
            elif isinstance(default_value, dict):
                configDict[key] = Utilities.update_config_with_default(configDict.get(key, {}), default_value)
        return configDict

    @staticmethod
    def dump_bar_plot_to_wandb(x: list, y: list, xlabel: str, ylabel: str, title: str, wandb_identifier: str):
        """Dump a bar plot to wandb."""
        plt.bar(x, y)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        wandb.log({wandb_identifier: wandb.Image(plt)}, commit=False)
        plt.clf()

    @staticmethod
    def dump_dict_to_json_wandb(dumpDict, name):
        """Dump some dict to json and upload it"""
        fPath = os.path.join(wandb.run.dir, f'{name}.json')
        with open(fPath, 'w') as fp:
            json.dump(dumpDict, fp)
        wandb.save(fPath)

    @staticmethod
    def calculate_communication_cost(tensorList: list[torch.Tensor]) -> int:
        """Returns the communication cost of a list of tensors in bytes."""
        total_bytes = 0
        for x in tensorList:
            bytes_per_number = x.element_size()
            total_bytes += x.numel() * bytes_per_number
        return int(total_bytes)

    @staticmethod
    def get_model_communication_cost(model: torch.nn.Module) -> int:
        """Returns the communication cost of a model in bytes."""
        return Utilities.calculate_communication_cost(list(model.parameters()))

    @staticmethod
    def get_index_dataset(OriginalDataset: torch.utils.data.dataset.Dataset):
        """
        Returns Overloaded Dataset class that returns index of current image as well.
        If unlabeled is True, don't return label.
        Args:
            OriginalDataset (torch.utils.data.dataset.Dataset): Dataset to overload

        Returns: Overloaded dataset class
        """

        class AlteredDatasetWrapper(OriginalDataset):

            def __init__(self, *args, **kwargs):
                super(AlteredDatasetWrapper, self).__init__(*args, **kwargs)

            def __getitem__(self, index):
                # Overload this to collect the class indices once in a vector, which can then be used in the sampler
                item = super(AlteredDatasetWrapper, self).__getitem__(index=index)

                # If the dataset is unlabeled, we just return None as the label
                if isinstance(item, tuple):
                    # Labels exist
                    image, label = item
                else:
                    image = item
                    label = None
                return image, label, index

        AlteredDatasetWrapper.__name__ = OriginalDataset.__name__
        return AlteredDatasetWrapper

    @staticmethod
    def reset_dataset_subset_indices(dataset: torch.utils.data.dataset.Subset):
        """Resets indices of dataset, especially Subsets such that [2534, 19, 125] can become [0, 1, 2]"""
        dataset.indices = list(range(len(dataset.indices)))

    @staticmethod
    def get_preinitialized_dataset(OriginalDataset: torch.utils.data.Dataset, **settings) -> torch.utils.data.Dataset:
        """
        Overloads the OriginalDataset to preset some values at initialization, given by settings dictionary
        Args:
            OriginalDataset (torch.utils.data.Dataset): Dataset to overload
            **settings: Arbitrary number of settings in key-val-format

        Returns: Overloaded dataset class
        """

        class Preinitialized_Dataset(OriginalDataset):
            def __init__(self, **kwargs):
                super().__init__(**settings, **kwargs)

        Preinitialized_Dataset.__name__ = OriginalDataset.__name__
        return Preinitialized_Dataset

    @staticmethod
    def get_client_models(clients: list):
        return [client.model.state_dict() for client in clients]

    @staticmethod
    @torch.no_grad()
    def average_client_models(client_model_list: list) -> OrderedDict:
        """
        Average the weights of all client models.
        Returns: averaged state_dict
        """
        average_state_dict = OrderedDict()
        factor = 1.0 / len(client_model_list)
        for client_state_dict in client_model_list:
            for key in client_state_dict:
                if key not in average_state_dict:
                    average_state_dict[key] = (factor * client_state_dict[key].clone().detach())
                else:
                    average_state_dict[key] += (factor * client_state_dict[key].clone().detach())

        return average_state_dict

    @staticmethod
    @torch.no_grad()
    def average_client_predictions(client_predictions_list: list) -> torch.Tensor:
        """
        Average the predictions of all clients. output_type can control:
        the averaged probabilities (over all clients, 'softmax'), the corresponding prediction ('soft_prediction')
                or the most frequent prediction ('hard_prediction').
        Returns: averaged tensor
        """
        store_tensor = torch.zeros_like(client_predictions_list[0],
                                        device=client_predictions_list[0].device)  # On CUDA for now

        for client_predictions in client_predictions_list:
                store_tensor += client_predictions

        store_tensor /= len(client_predictions_list)

        return store_tensor

    @staticmethod
    def average_client_predictions_grad(client_predictions_list: list) -> torch.Tensor:
        """
        Average the predictions of all clients. output_type can control:
        the averaged probabilities (over all clients, 'softmax'), the corresponding prediction ('soft_prediction')
                or the most frequent prediction ('hard_prediction').
        Returns: averaged tensor
        """
        store_tensor = torch.zeros_like(client_predictions_list[0],
                                        device=client_predictions_list[0].device)  # On CUDA for now

        for client_predictions in client_predictions_list:
                store_tensor += client_predictions

        store_tensor /= len(client_predictions_list)

        return store_tensor
    @staticmethod
    @torch.no_grad()
    def filter_outlier_scores(pred_stack: torch.Tensor):
        """
        Compute the outlier scores along the maximum variance eigenvector of the Covariance matrix
        Returns: tensor with outlier scores, dim: [dataset_size, n_clients, 1]
        """
        pred_stack = pred_stack.permute(1, 2, 0)
        batch_cov = torch.func.vmap(torch.cov)
        cov = batch_cov(pred_stack)
        ev = Utils.top_ev(cov)
        mean_pred = torch.mean(pred_stack, dim=2, keepdim=True)
        centered_mean = (pred_stack - mean_pred).permute(0, 2, 1)  # reshape(ds_size,n_clients,n_classes)
        return torch.matmul(centered_mean, ev)

    @staticmethod
    def filter_outlier_scores_grad(pred_stack: torch.Tensor):
        """
        Compute the outlier scores along the maximum variance eigenvector of the Covariance matrix
        Returns: tensor with outlier scores, dim: [dataset_size, n_clients, 1]
        """
        pred_stack = pred_stack.permute(1, 2, 0)
        batch_cov = torch.func.vmap(torch.cov)
        cov = batch_cov(pred_stack)
        ev = Utils.top_ev_grad(cov)  # Use gradient-enabled version
        mean_pred = torch.mean(pred_stack, dim=2, keepdim=True)
        centered_mean = (pred_stack - mean_pred).permute(0, 2, 1)  # reshape(ds_size,n_clients,n_classes)
        return torch.matmul(centered_mean, ev)
    
    @staticmethod
    @torch.no_grad()
    def filtered_mean(pred_stack: torch.Tensor, outlier_scores: torch.Tensor, threshold: torch.Tensor):
        """
        Compute the filtered mean given the outlier scores and the threshold(s)
        Returns: tensor with filtered mean, dim: [dataset_size, n_classes]
        """
        pred_stack = pred_stack.permute(1, 2, 0)

        mask = torch.abs(outlier_scores.squeeze())
   
        mask = mask <= threshold

        mask = 1*mask
 
        #mask = 1 * (torch.abs(outlier_scores.squeeze()) <= threshold)
        print(f"mask: {mask.shape}")
        print(f"pred_stack: {pred_stack.shape}")
        pred_masked = pred_stack * mask.unsqueeze(-1)
        n_nonfiltered = torch.sum(mask, dim=1)
        filtered_mean = torch.sum(pred_masked, dim=2) / n_nonfiltered.unsqueeze(-1)
        idx_all_filtered = torch.nonzero((torch.sum(mask, dim=1)) == 0)
        # use the mean for samples where all predictions are over the outlier score
        if idx_all_filtered.nelement() > 0:
            mean_pred = torch.mean(pred_stack, dim=2, keepdim=True)
            filtered_mean[idx_all_filtered, :] = mean_pred[idx_all_filtered, :, 0]
        return filtered_mean
    @staticmethod
    @torch.no_grad()
    def filtered_mean_cronus(pred_stack: torch.Tensor, outlier_scores: torch.Tensor, threshold: torch.Tensor):
        """
        Compute the filtered mean given the outlier scores and the threshold(s)
        Returns: tensor with filtered mean, dim: [dataset_size, n_classes]
        """
        pred_stack = pred_stack.permute(1, 2, 0)
        mask = 1 * (torch.abs(outlier_scores.squeeze()) <= threshold)
        pred_masked = pred_stack * mask.unsqueeze(1)
        n_nonfiltered = torch.sum(mask, dim=1)
        filtered_mean = torch.sum(pred_masked, dim=2) / n_nonfiltered.unsqueeze(-1)
        idx_all_filtered = torch.nonzero((torch.sum(mask, dim=1)) == 0)
        # use the mean for samples where all predictions are over the outlier score
        if idx_all_filtered.nelement() > 0:
            mean_pred = torch.mean(pred_stack, dim=2, keepdim=True)
            filtered_mean[idx_all_filtered, :] = mean_pred[idx_all_filtered, :, 0]
        return filtered_mean
    
    @staticmethod
    @torch.no_grad()
    def top_ev(K, n_power_iterations=400, dim=1, eps=1e-10):
        v = torch.ones(K.shape[0], K.shape[1], 1).to(K.device)
        for _ in range(n_power_iterations):
            m = torch.bmm(K, v)
            n = torch.norm(m, dim=1).unsqueeze(1)
            v = m / torch.clamp(n, min=eps)
        return v

    @staticmethod
    def top_ev_grad(K, n_power_iterations=400, dim=1, eps=1e-10):
        """Gradient-enabled version of top_ev for backpropagation through eigenvector computation."""
        v = torch.ones(K.shape[0], K.shape[1], 1).to(K.device)
        for _ in range(n_power_iterations):
            m = torch.bmm(K, v)
            n = torch.norm(m, dim=1).unsqueeze(1)
            v = m / torch.clamp(n, min=eps)
        return v

    @staticmethod
    @torch.no_grad()
    def geomedian(pred_stack, max_iter=100, eps=1e-6, ftol=1e-8):
        pred_stack = pred_stack.permute(1, 2, 0)  # -> ds_size, n_classes, n_clients
        # init gm at mean
        gm = torch.mean(pred_stack, dim=2, keepdim=True)

        for i in range(max_iter):
            dist_to_median = pred_stack - gm
            norms = torch.linalg.norm(dist_to_median, dim=1)
            if i > 0: obj_val_last = obj_val_new
            obj_val_new = torch.sum(norms, dim=1)
            inv_norms = 1. / torch.clamp(norms, min=eps)
            sum_of_inv_norms = torch.sum(inv_norms, dim=1)
            fractions = pred_stack / torch.clamp(norms.unsqueeze(1), min=eps)
            sum_of_fractions = torch.sum(fractions, dim=2)
            # Prevent precision loss: clamp denominator to avoid division issues
            sum_of_inv_norms_clamped = torch.clamp(sum_of_inv_norms, min=eps)
            gm = (sum_of_fractions / sum_of_inv_norms_clamped.unsqueeze(1)).unsqueeze(2)

            # check for tolerance
            if i > 0:
                if torch.all(torch.gt(ftol * obj_val_new, torch.abs(obj_val_last - obj_val_new))):
                    break

        # Check for NaN values
        gm_result = gm.squeeze(2)
        if torch.isnan(gm_result).any():
            print("Warning: NaN detected in geometric median calculation. Falling back to mean.")
            gm_result = torch.mean(pred_stack, dim=2)

        return gm_result, norms

    @staticmethod
    @torch.no_grad()
    def get_highest_byz(n_total):
        assert n_total > 0, 'n_total has to be a positive integer'
        half = n_total/2
        half_mod = n_total%2
        if half_mod == 0:
            return int(half-1)
        else:
            return int(half)

    # ============= IAD-FD Helper Methods =============

    @staticmethod
    def get_last_linear_layer(model):
        """
        Find the last linear/fully-connected layer in a model.

        Args:
            model: PyTorch model

        Returns:
            last_linear: nn.Linear module
        """
        last_linear = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                last_linear = module
        if last_linear is None:
            raise ValueError("No Linear layer found in model")
        return last_linear

    @staticmethod
    def _robust_normalize(scores):
        """
        Normalize scores using median and MAD (median absolute deviation).
        More robust to outliers than standard normalization.

        Args:
            scores: [N] tensor of scores

        Returns:
            normalized_scores: [N] tensor
        """
        median = torch.median(scores)
        mad = torch.median(torch.abs(scores - median))
        return (scores - median) / (mad + 1e-8)

    @staticmethod
    def compute_influence_vectors(reference_model, client_predictions_list,
                                   public_data_batch, device, eta=0.01, use_full_model=True,
                                   batch_size=256, n_distill_steps=5,
                                   parallel=False, gpu_ids=None, use_amp=True, model_name=None,
                                   workers_per_gpu=1):
        """
        Compute influence vectors (proxy updates) for each client by actually performing
        distillation training on the reference model and measuring weight changes.

        For each client:
        1. Save initial reference model weights
        2. Perform n_distill_steps of distillation using client's soft labels
        3. Compute influence vector = final_weights - initial_weights
        4. Restore reference model to initial state

        Args:
            reference_model: Server's reference model (θ_t)
            client_predictions_list: list of [M, K] soft labels from N clients
            public_data_batch: [M, C, H, W] tensor of public data images
            device: cuda/cpu
            eta: learning rate for distillation training (default: 0.01)
            use_full_model: If True, use all model parameters; if False, use only last layer (default: True)
            batch_size: Batch size for distillation training
            n_distill_steps: Number of distillation steps to perform (default: 5)
            parallel: If True, use multi-GPU parallel computation (default: False)
            gpu_ids: List of GPU IDs for parallel mode (default: all available GPUs)
            use_amp: If True, use automatic mixed precision for speedup (default: True)
            workers_per_gpu: Number of workers per GPU for parallel mode (default: 1)

        Returns:
            influence_vectors: [N, D] tensor where D = model params size (full) or last layer params size
        """
        # Use parallel computation if requested and multiple GPUs available
        if parallel and torch.cuda.device_count() > 1:
            from Dataset.parallel_influence import compute_influence_vectors_parallel
            return compute_influence_vectors_parallel(
                reference_model, client_predictions_list, public_data_batch,
                device, eta, use_full_model, batch_size, n_distill_steps, gpu_ids, model_name,
                workers_per_gpu
            )

        N = len(client_predictions_list)
        M = public_data_batch.shape[0]  # Total number of samples

        # Determine which parameters to use
        if use_full_model:
            # Use all model parameters
            params_list = list(reference_model.parameters())
            # Compute total dimension
            D = sum(p.numel() for p in params_list)
        else:
            # Use only last layer (classification layer)
            last_layer = Utils.get_last_linear_layer(reference_model)
            params_list = [last_layer.weight, last_layer.bias]
            # Compute dimension of influence vector
            D = sum(p.numel() for p in params_list)

        influence_vectors = torch.zeros(N, D, device=device)

        # Use same loss as main.py distillation
        criterion = torch.nn.CrossEntropyLoss()

        # Setup AMP for mixed precision training
        use_amp_actual = use_amp and device != 'cpu' and torch.cuda.is_available()
        scaler = torch.cuda.amp.GradScaler() if use_amp_actual else None

        # For each client, perform actual distillation and measure weight change
        for i, q_i in enumerate(client_predictions_list):
            # Ensure tensors are on correct device
            q_i = q_i.to(device)

            # ===== Step 1: Save initial weights =====
            initial_params = [p.clone().detach() for p in params_list]

            # ===== Step 2: Create optimizer for distillation =====
            optimizer = torch.optim.SGD(params_list, lr=eta)

            # ===== Step 3: Perform distillation training =====
            reference_model.train()

            for step in range(1):
                # Process all data (can iterate multiple times for multiple steps)
                num_batches = (M + batch_size - 1) // batch_size

                for batch_idx in range(num_batches):
                    start_idx = batch_idx * batch_size
                    end_idx = min((batch_idx + 1) * batch_size, M)

                    # Get batch data
                    data_batch = public_data_batch[start_idx:end_idx].to(device)
                    q_i_batch = q_i[start_idx:end_idx]

                    optimizer.zero_grad()

                    if use_amp_actual:
                        # Mixed precision forward/backward pass
                        with torch.cuda.amp.autocast():
                            y_pred = reference_model(data_batch)
                            q_i_soft = F.softmax(q_i_batch, dim=1)
                            loss = criterion(y_pred, q_i_soft)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        # Standard precision forward/backward pass
                        y_pred = reference_model(data_batch)
                        q_i_soft = F.softmax(q_i_batch, dim=1)
                        loss = criterion(y_pred, q_i_soft)
                        loss.backward()
                        optimizer.step()

            # ===== Step 4: Compute influence vector (weight change) =====
            delta_params = []
            for initial_p, current_p in zip(initial_params, params_list):
                delta_p = current_p.data - initial_p
                delta_params.append(delta_p.flatten())

            influence_vectors[i] = torch.cat(delta_params)

            # ===== Step 5: Restore reference model to initial state =====
            with torch.no_grad():
                for p, initial_p in zip(params_list, initial_params):
                    p.copy_(initial_p)

        reference_model.eval()
        return influence_vectors

    @staticmethod
    def compute_iad_outlier_scores(influence_vectors, n_attacker=0, pca_dc_metric='cosine'):
        """
        Compute IAD outlier scores from influence vectors using PCA-DC.

        PCA-DC (PCA + HDBSCAN Dynamic Clustering):
        1. Variance-based dimension selection (top 10000 dims)
        2. PCA reduction to 5 components
        3. HDBSCAN clustering on reduced space
        4. Largest cluster = benign, others = outliers

        Args:
            influence_vectors: [N, D] tensor of influence vectors
            n_attacker: Number of attackers (default: 0)
            pca_dc_metric: Distance metric for PCA-DC HDBSCAN ('cosine' or 'l2', default: 'cosine')

        Returns:
            outlier_scores: [N] tensor of final outlier scores (0 = in largest cluster, 1 = outlier)
        """
        N, D = influence_vectors.shape
        device = influence_vectors.device

        # ===== PCA-DC (PCA + HDBSCAN Dynamic Clustering) =====
        # Always use PCA-DC for outlier detection
        # PCA-DC: Use variance-based dimension selection + PCA + HDBSCAN clustering
        # Identifies benign cluster and marks others as outliers
        try:
            from sklearn.cluster import HDBSCAN
            import numpy as np

            # Convert to numpy for sklearn
            vectors_np = influence_vectors.cpu().detach().numpy()

            # ===== Dimensionality Reduction Pipeline =====
            # Step 1: Select top 20000 dimensions by variance
            n_sample_dims = 3196
            if D > n_sample_dims:
                variances = np.var(vectors_np, axis=0)
                top_variance_indices = np.argsort(variances)[-n_sample_dims:]
                vectors_sampled = vectors_np[:, top_variance_indices]
                print(f"[PCA-DC] Selected top {n_sample_dims} dimensions by variance (from {D})")
            else:
                vectors_sampled = vectors_np
                print(f"[PCA-DC] Using all {D} dimensions (less than {n_sample_dims})")

            # Step 2: Apply PCA to reduce to 3 components
            from sklearn.decomposition import PCA
            n_pca_components = 3
            max_pca_components = min(N, vectors_sampled.shape[1]) - 1
            n_pca_components = min(n_pca_components, max_pca_components)

            if n_pca_components > 0:
                pca = PCA(n_components=n_pca_components)
                vectors_reduced = pca.fit_transform(vectors_sampled)
                explained_var = pca.explained_variance_ratio_.sum() * 100
                print(f"[PCA-DC] PCA: {vectors_sampled.shape[1]} → {n_pca_components} dims (explained variance: {explained_var:.2f}%)")
            else:
                vectors_reduced = vectors_sampled
                print(f"[PCA-DC] Skipping PCA (not enough samples)")

            # Step 3: Compute distance matrix based on metric
            if pca_dc_metric == 'cosine':
                # Cosine distance = 1 - cosine_similarity
                norms = np.linalg.norm(vectors_reduced, axis=1, keepdims=True)
                normalized_vectors = vectors_reduced / (norms + 1e-8)
                cosine_similarities = normalized_vectors @ normalized_vectors.T
                distance_matrix = 1.0 - cosine_similarities
                metric_for_hdbscan = 'precomputed'
                distance_label = 'Cosine Distance'
                print(f"[PCA-DC] Using cosine distance metric")
            elif pca_dc_metric == 'l2':
                # L2 (Euclidean) distance - let HDBSCAN compute it
                # For visualization, compute pairwise L2 distances
                from scipy.spatial.distance import cdist
                distance_matrix = cdist(vectors_reduced, vectors_reduced, metric='euclidean')
                metric_for_hdbscan = 'precomputed'
                distance_label = 'L2 Distance'
                print(f"[PCA-DC] Using L2 (Euclidean) distance metric")
            else:
                raise ValueError(f"Unknown pca_dc_metric: {pca_dc_metric}. Use 'cosine' or 'l2'.")

            # Apply HDBSCAN clustering
            # min_cluster_size: minimum size of clusters
            # min_samples: how conservative the clustering is
            min_cluster_size = max(2, (N // 2) + 1)  # At least 2, or ~1/3 of clients
            clusterer = HDBSCAN(min_cluster_size=min_cluster_size,
                               min_samples=1,
                               metric=metric_for_hdbscan,
                               allow_single_cluster=True)

            cluster_labels = clusterer.fit_predict(distance_matrix)

            print(f"[PCA-DC] HDBSCAN found clusters: {np.unique(cluster_labels)}")
            print(f"[PCA-DC] Cluster sizes: {np.bincount(cluster_labels[cluster_labels >= 0])}")

            # Find the largest cluster (assumed to be benign)
            # Label -1 means noise/outlier in HDBSCAN
            valid_labels = cluster_labels[cluster_labels >= 0]
            if len(valid_labels) == 0:
                # All points are noise - fall back to no filtering
                print("[PCA-DC] Warning: All points classified as noise, using all clients")
                outlier_scores = torch.zeros(N, device=device)
                return outlier_scores

            # Count cluster sizes (excluding noise)
            unique_clusters, counts = np.unique(valid_labels, return_counts=True)
            largest_cluster_label = unique_clusters[np.argmax(counts)]

            print(f"[PCA-DC] Largest cluster: {largest_cluster_label} with {counts.max()} members")

            # Assign outlier scores: 0 for largest cluster, 1 for others
            outlier_scores = torch.ones(N, device=device)
            largest_cluster_mask = (cluster_labels == largest_cluster_label)
            outlier_scores[torch.from_numpy(largest_cluster_mask).to(device)] = 0.0

            # Count filtered clients
            n_filtered = (outlier_scores > 0.5).sum().item()
            print(f"[PCA-DC] Filtering {n_filtered}/{N} clients")

            return outlier_scores

        except ImportError:
            print("[PCA-DC] Warning: sklearn HDBSCAN not available, falling back to cosine similarity")
            # Fallback: use mean cosine similarity as outlier score
            mean_vector = influence_vectors.mean(dim=0)
            cos_sims = F.cosine_similarity(influence_vectors, mean_vector.unsqueeze(0), dim=1)
            outlier_scores = 1.0 - torch.relu(cos_sims)
            outlier_scores = (outlier_scores - outlier_scores.min()) / (outlier_scores.max() - outlier_scores.min() + 1e-8)
            return outlier_scores

class NoDefence:
    """Defence base class"""

    def __init__(self, n_clients,device):
        self.n_clients =n_clients
        self.device = device

    def get_aggregated_model(self, client_model_list: list):
        return Utils.average_client_models(client_model_list)

    def get_aggregated_predictions(self, client_predictions_list: list,PRINT_INFO = False,UPDATE=False):
        avg_pred = Utils.average_client_predictions(client_predictions_list=client_predictions_list)
        pred_stack = torch.stack(client_predictions_list).permute(1,2,0)
        outlier_scores = torch.linalg.norm(pred_stack - avg_pred.unsqueeze(-1), dim=1)
        mean_outlier_scores = torch.mean(outlier_scores, dim=0)
        return avg_pred, mean_outlier_scores, outlier_scores
    
    def get_outlier_score(self, client_predictions_batch,PRINT_INFO = False,UPDATE=False):

        outlier_scores = Utils.filter_outlier_scores(client_predictions_batch)  # shape: [pub_ds_size, n_clients, 1]
        #print(f"Outlier scores:\n{outlier_scores.cpu().numpy()}")

        mean_outlier_scores = torch.mean(torch.abs(outlier_scores).squeeze(-1), dim=0)
        return mean_outlier_scores



class IAD_FD(NoDefence):
    """
    Influence-Aware Defense for Federated Distillation (IAD-FD) with PCA-DC.

    Computes proxy updates (influence vectors) from soft labels by simulating
    distillation on a reference model, then uses PCA-DC (PCA + HDBSCAN Dynamic Clustering)
    for outlier detection.

    Hard filtering mode: Keeps only clients in the largest HDBSCAN cluster (assumed benign),
    filters out all other clients.
    """

    def __init__(self, n_clients, device, reference_model, public_dataloader,
                 eta=0.01, use_full_model=True, batch_size=256, warmup_epochs=10,
                 fallback_aggregator=None, test_dataloader=None, poison_test_dataloader=None,
                 n_attacker=0,
                 n_distill_steps=5, pca_dc_metric='cosine',Private_Nets_Name_List=None,n_classes=10,
                 parallel=False, reference_model_name=None, workers_per_gpu=1):
        """
        IAD-FD (Influence-Aware Defense for Federated Distillation) with PCA-DC clustering.

        Always uses hard filtering mode: removes clients not in the largest HDBSCAN cluster.

        Args:
            n_clients: Number of clients
            device: cuda/cpu
            reference_model: Server's independent reference model for proxy updates
            public_dataloader: DataLoader for public dataset
            eta: Learning rate for proxy update (default: 0.01)
            use_full_model: If True, use all model parameters; if False, use only last layer (default: True)
            batch_size: Batch size for gradient computation (uses TrainBatchSize from main.py)
            warmup_epochs: Number of initial epochs to use fallback aggregator (default: 10)
            fallback_aggregator: Aggregator to use during warmup (default: None, uses NoDefence if None)
            test_dataloader: Test dataloader for evaluating reference model accuracy
            poison_test_dataloader: Poisoned test dataloader for evaluating reference model ASR
            n_attacker: Number of malicious clients
            n_distill_steps: Number of distillation steps to perform for influence vector computation (default: 5)
            pca_dc_metric: Distance metric for PCA-DC HDBSCAN ('cosine' or 'l2', default: 'cosine')
            parallel: Enable multi-GPU parallel influence computation (default: False)
            reference_model_name: Name of reference model architecture for parallel mode (default: None)
            workers_per_gpu: Number of workers per GPU for parallel mode (default: 1)

        Note: IAD-FD always uses PCA-DC (PCA + HDBSCAN dynamic clustering) for outlier detection
              and hard filtering mode (keeps only the largest cluster).
        """
        super().__init__(n_clients, device)
        self.reference_model = reference_model
        self.public_dataloader = public_dataloader
        self.test_dataloader = test_dataloader
        self.poison_test_dataloader = poison_test_dataloader
        self.eta = eta
        self.use_full_model = use_full_model
        self.batch_size = batch_size
        self.warmup_epochs = warmup_epochs
        self.n_attacker = n_attacker
        self.n_distill_steps = n_distill_steps
        self.pca_dc_metric = pca_dc_metric
        self.Private_Nets_Name_List=Private_Nets_Name_List
        self.n_classes = n_classes
        self.parallel = parallel
        self.reference_model_name = reference_model_name
        self.workers_per_gpu = workers_per_gpu
        # Auto-detect available GPUs for parallel mode
        self.gpu_ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        # Fallback aggregator for warmup period (default: NoDefence)
        if fallback_aggregator is None:
            self.fallback_aggregator = NoDefence(n_clients=n_clients, device=device)
        else:
            self.fallback_aggregator = fallback_aggregator

        # Cache for public data batch (efficiency)
        self._public_data_batch = None

        # Optimizer for reference model distillation training
        self.reference_optimizer = torch.optim.Adam(self.reference_model.parameters(), lr=0.001)



    def train_reference_model(self, aggregated_pred, epoch=None):
        """
        Train reference model via distillation using aggregated predictions as soft targets.
        This matches the distillation process in main.py where benign clients learn from aggregated logits.

        This should be called from main.py AFTER aggregation (outside @torch.no_grad() context).

        Args:
            aggregated_pred: [M, K] aggregated logits (before softmax)
            epoch: Current epoch number (for logging)
        """
        #self.reference_model = init_nets(n_parties=1, nets_name_list=self.Private_Nets_Name_List, device=self.device, num_classes=self.n_classes)[0]
        #self.reference_optimizer = torch.optim.Adam(self.reference_model.parameters(), lr=0.001)
        
        # Explicitly enable gradient computation (defensive coding)
        with torch.enable_grad():
            # Apply softmax to get soft targets (same as main.py: agg_probs = F.softmax(agg_logits, dim=1))
            soft_targets = F.softmax(aggregated_pred, dim=1).detach()  # [M, K]

            # Train reference model on public dataset
            self.reference_model.train()
            criterion = torch.nn.CrossEntropyLoss()

            total_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(self.public_dataloader):
                # Handle different dataloader formats
                if len(batch) == 5:
                    # Format: (x_priv, y_priv, x_pub, y_true, idx)
                    _, _, x_pub, _, idx = batch
                    x = x_pub.to(self.device)
                else:
                    # Format: (x, y, idx) or (x, y)
                    x = batch[0].to(self.device)
                    idx = batch[2] if len(batch) == 3 else torch.arange(batch[0].size(0))

                # Get corresponding soft targets for this batch
                batch_soft_targets = soft_targets[idx].to(self.device)

                # Forward pass
                self.reference_optimizer.zero_grad()
                y_pred = self.reference_model(x)

                # Distillation loss (same as main.py: criterion(y_pred, y_aggregated))
                loss = criterion(y_pred, batch_soft_targets)

                # Backward pass
                loss.backward()
                self.reference_optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

            if epoch is not None:
                print(f"\n{'='*70}")
                print(f"IAD-FD Reference Model Training (Epoch {epoch}):")
                print(f"  Distillation Loss: {avg_loss:.4f}")
                print(f"{'='*70}\n")

    def _get_public_data_batch(self):
        """Get full public dataset for influence computation.

        Uses the same idx-based storage as _collect_predictions to ensure
        data[i] and pred_buffers[p][i] correspond to the same sample.
        """
        if self._public_data_batch is None:
            # Initialize buffer with same size as pred_buffers
            # Get size from first batch to determine shape
            first_batch = next(iter(self.public_dataloader))
            if len(first_batch) == 5:
                sample_shape = first_batch[2].shape[1:]  # distill_x shape
            else:
                sample_shape = first_batch[0].shape[1:]

            # Get dataset size from dataloader
            dataset_size = len(self.public_dataloader.dataset)

            # Preallocate tensor with dataset index ordering
            self._public_data_batch = torch.zeros((dataset_size, *sample_shape))

            # Fill using idx (same as _collect_predictions)
            for batch in self.public_dataloader:
                # MTTDataset returns: (train_x, train_oh, distill_x, distill_oh, idx)
                if len(batch) == 5:
                    distill_x = batch[2]  # Use distill_x (public data)
                    idx = batch[4].to(torch.long)
                else:
                    distill_x = batch[0]  # Fallback to first element
                    # Assume batch has idx as last element
                    idx = batch[-1].to(torch.long)

                self._public_data_batch[idx] = distill_x.cpu()

        return self._public_data_batch.to(self.device)

    @torch.no_grad()
    def get_aggregated_predictions(self, client_predictions_list,
                                   PRINT_INFO=False, UPDATE=False, epoch=None):
        """
        Main aggregation method using influence-aware outlier detection.

        Args:
            client_predictions_list: list of [M, K] soft labels from N clients
            PRINT_INFO: Print debug info
            UPDATE: Unused (for compatibility)
            epoch: Current epoch number (for warmup logic)

        Returns:
            aggregated_pred: [M, K] aggregated soft labels
            mean_outlier_scores: [N] per-client outlier scores
            outlier_scores: [N] (same as mean_outlier_scores)
        """
        # Use fallback aggregator during warmup period
        if epoch is not None and epoch < self.warmup_epochs:
            if PRINT_INFO:
                print(f"\n{'='*70}")
                print(f"IAD-FD Warmup: Using fallback aggregator (Epoch {epoch}/{self.warmup_epochs-1})")
                print(f"{'='*70}\n")

            # Get aggregated predictions from fallback aggregator
            # Note: Reference model training will be done separately in main.py
            return self.fallback_aggregator.get_aggregated_predictions(
                client_predictions_list, PRINT_INFO=PRINT_INFO, UPDATE=UPDATE
            )

        if PRINT_INFO and epoch is not None and epoch == self.warmup_epochs:
            print(f"\n{'='*70}")
            print(f"IAD-FD: Warmup complete! Now using IAD-FD from epoch {epoch}")
            print(f"{'='*70}\n")

        # Evaluate reference model if test dataloaders are provided
        if PRINT_INFO and self.test_dataloader is not None and self.poison_test_dataloader is not None:
            self.reference_model.eval()
            with torch.no_grad():
                # Evaluate on clean test data (ACC)
                correct = 0
                total = 0
                for images, labels in self.test_dataloader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self.reference_model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                acc = 100 * correct / total

                # Evaluate on poisoned test data (ASR)
                correct_poison = 0
                total_poison = 0
                for images, labels in self.poison_test_dataloader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self.reference_model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total_poison += labels.size(0)
                    correct_poison += (predicted == labels).sum().item()
                asr = 100 * correct_poison / total_poison

            print(f"\n{'='*70}")
            print(f"IAD-FD Reference Model Performance:")
            print(f"  Clean Test Accuracy (ACC): {acc:.2f}%")
            print(f"  Poisoned Test Accuracy (ASR): {asr:.2f}%")
            print(f"{'='*70}\n")

        N = len(client_predictions_list)
        pred_stack = torch.stack(client_predictions_list)  # [N, M, K]

        # ===== Step 1: Compute Influence Vectors =====
        import time as time_module
        influence_start = time_module.time()

        public_data_batch = self._get_public_data_batch()
        pred_size = client_predictions_list[0].shape[0]
        if public_data_batch.shape[0] > pred_size:
            public_data_batch = public_data_batch[:pred_size]

        # Enable gradient computation for influence vector calculation
        # (get_aggregated_predictions has @torch.no_grad() decorator)
        with torch.set_grad_enabled(True):
            influence_vectors = Utils.compute_influence_vectors(
                reference_model=self.reference_model,
                client_predictions_list=client_predictions_list,
                public_data_batch=public_data_batch,
                device=self.device,
                eta=self.eta,
                use_full_model=self.use_full_model,
                batch_size=self.batch_size,
                n_distill_steps=self.n_distill_steps,
                parallel=self.parallel,
                gpu_ids=self.gpu_ids,
                model_name=self.reference_model_name,
                workers_per_gpu=self.workers_per_gpu)

        influence_time = time_module.time() - influence_start

        # ===== Step 2: Compute Outlier Scores (using PCA-DC) =====
        clustering_start = time_module.time()
        outlier_scores = Utils.compute_iad_outlier_scores(
            influence_vectors=influence_vectors,
            n_attacker=self.n_attacker,
            pca_dc_metric=self.pca_dc_metric
        )  # [N]
        clustering_time = time_module.time() - clustering_start

        print(f"  [IAD-FD Epoch {epoch}] Influence Vector Computation: {influence_time:.4f}sec, Clustering (PCA-DC): {clustering_time:.4f}sec")

        # ===== Step 3: Hard Filtering (PCA-DC) =====
        # HDBSCAN already determined largest cluster
        # outlier_scores is binary: 0 = largest cluster (benign), 1 = outlier
        # Keep only largest cluster members (score == 0)
        kept_mask = (outlier_scores < 0.5)
        n_keep = kept_mask.sum().item()
        n_remove = N - n_keep

        if PRINT_INFO:
            print(f"\n{'='*70}")
            print(f"IAD-FD PCA-DC Hard Filter: HDBSCAN identified largest cluster")
            print(f"Keeping {n_keep}/{N} clients (largest cluster), filtering {n_remove} clients")
            for i, (score, keep) in enumerate(zip(outlier_scores, kept_mask)):
                status = "KEPT (largest cluster)" if keep else "FILTERED (outlier/other cluster)"
                print(f"  Client {i}: score={score:.4f} [{status}]")
            print(f"{'='*70}\n")

        kept_preds = pred_stack[kept_mask]
        aggregated_pred = kept_preds.mean(dim=0)

        # Return format: (aggregated_pred, mean_scores, outlier_scores)
        # Note: Reference model training will be done separately in main.py
        mean_outlier_scores = outlier_scores  # Already per-client

        return aggregated_pred, mean_outlier_scores, outlier_scores


class Poisoner(object):
    def poison(self, x: Image.Image) -> Image.Image:
        raise NotImplementedError()

    def __call__(self, x: Image.Image) -> Image.Image:
        return self.poison(x)

class PixelPoisoner(Poisoner):
    def __init__(
        self,
        *,
        method="pixel",
        pos: Tuple[int, int] = (11, 16),
        col: Tuple = (101, 0, 25)
    ):
        self.method = method
        self.pos = pos
        self.col = col

    def poison(self, x: Image.Image) -> Image.Image:
        ret_x = x.copy()
        pos, col = self.pos, self.col

        if self.method == "pixel":
            ret_x.putpixel(pos, col)
        elif self.method == "pattern":
            ret_x.putpixel(pos, col)
            ret_x.putpixel((pos[0] - 1, pos[1] - 1), col)
            ret_x.putpixel((pos[0] - 1, pos[1] + 1), col)
            ret_x.putpixel((pos[0] + 1, pos[1] - 1), col)
            ret_x.putpixel((pos[0] + 1, pos[1] + 1), col)
        elif self.method == "ell":
            ret_x.putpixel(pos, col)
            ret_x.putpixel((pos[0] + 1, pos[1]), col)
            ret_x.putpixel((pos[0], pos[1] + 1), col)

        return ret_x


class TurnerPoisoner(Poisoner):
    def __init__(
        self,
        *,
        method="bottom-right"
    ):
        self.method = method
        self.trigger_mask = [
            ((-1, -1), 1),
            ((-1, -2), -1),
            ((-1, -3), 1),
            ((-2, -1), -1),
            ((-2, -2), 1),
            ((-2, -3), -1),
            ((-3, -1), 1),
            ((-3, -2), -1),
            ((-3, -3), -1)
        ]

    def poison(self, x: Image.Image) -> Image.Image:
        ret_x = x.copy()
        px = ret_x.load()

        for (x, y), sign in self.trigger_mask:
            shift = int(sign * 255)
            r, g, b = px[x, y]
            shifted = (r + shift, g + shift, b + shift)
            px[x, y] = shifted
            if self.method == "all-corners":
                px[-x - 1, y] = px[x, -y - 1] = px[-x - 1, -y - 1] = shifted

        return ret_x


class StripePoisoner(Poisoner):
    def __init__(self, *, horizontal=True, strength=6, freq=16):
        self.horizontal = horizontal
        self.strength = strength
        self.freq = freq

    def poison(self, x: Image.Image) -> Image.Image:
        arr = np.asarray(x)
        (w, h, d) = arr.shape
        assert w == h  # have not tested w != h
        mask = np.full(
            (d, w, h), np.sin(np.linspace(0, self.freq * np.pi, h))
        ).swapaxes(0, 2)
        if self.horizontal:
            mask = mask.swapaxes(0, 1)
        mix = np.asarray(x) + self.strength * mask
        print("##mix")
        print(mix)
        return np.uint8(mix.clip(0, 255))


class RandomPoisoner(Poisoner):
    def __init__(self, poisoners: Iterable[Poisoner]):
        self.poisoners = poisoners
        self.rng = np.random.RandomState()

    def poison(self, x):
        poisoner = self.rng.choice(self.poisoners)
        return poisoner.poison(x)

    def seed(self, i):
        self.rng.seed(i)


class LabelPoisoner(Poisoner):
    def __init__(self, poisoner: Poisoner, target_label: int):
        self.poisoner = poisoner
        self.target_label = target_label

    def poison(self, xy):
        x, _ = xy
        return self.poisoner(x), self.target_label

    def seed(self, i):
        if hasattr(self.poisoner, 'seed'):
            self.poisoner.seed(i)
            
def init_logs(log_level=logging.INFO,log_path = Project_Path+'Logs/',sub_name=None):
    # logging：https://www.cnblogs.com/CJOKER/p/8295272.html
    # 第一步，创建一个logger
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level)  # Log等级总开关
    # 第二步，创建一个handler，用于写入日志文件
    log_path = log_path
    mkdirs(log_path)
    filename = os.path.basename(sys.argv[0][0:-3])
    if sub_name == None:
        log_name = log_path + filename + '.log'
    else:
        log_name = log_path + filename + '_' + sub_name +'.log'
    logfile = log_name
    fh = logging.FileHandler(logfile, mode='w')
    fh.setLevel(log_level)  # 输出到file的log等级的开关
    # 第三步，定义handler的输出格式
    formatter = logging.Formatter("%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s")
    fh.setFormatter(formatter)
    console  = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    # 第四步，将logger添加到handler里面
    logger.addHandler(fh)
    logger.addHandler(console)
    # 日志
    return logger

def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass

def load_cifar10_data(datadir, noise_type=None, noise_rate=0):
    transform = transforms.Compose([transforms.ToTensor()])
    # noise_type = 'pairflip' #[pairflip, symmetric]
    # noise_rate = 0.1
    cifar10_train_ds = Cifar10FL(datadir, train=True, download=True, transform=transform, noise_type=noise_type, noise_rate=noise_rate)
    cifar10_test_ds = Cifar10FL(datadir, train=False, download=True, transform=transform)
    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target
    return (X_train, y_train, X_test, y_test)

def generate_public_data_indexs(dataset,datadir,size, noise_type=None, noise_rate=0):
    if dataset == 'stl10':
        # For STL-10, we use the unlabeled split which has 100,000 samples
        n_train = 100000  # STL-10 unlabeled split size
    else:
        # Default fallback for other datasets
        n_train = 50000  # Default size for most datasets

    np.random.seed(0)
    idxs = np.random.permutation(n_train)

    idxs = idxs[0:min(size, n_train)]
    return idxs
def get_kd_fl_poison_dataloader(dataset, datadir,pub_dataset, pub_datadir, train_bs, test_bs, poisoner=None,atk_dataidxs=None,pub_dataidxs=None, noise_level=0, noise_type=None, noise_rate=0,poisoning_ratio=0.2,n_classes=10,source_label=-1,target_label=4, pin_memory=True):
    if poisoner == None:
        print("NO POISONER!!")
        exit(0)
    if dataset in ('cifar10', 'stl10'):
        if dataset == 'cifar10':
            dl_obj = Cifar10FL
        elif dataset == 'stl10':
            dl_obj = STL10FL

        transform_train = TRANSFORM_TRAIN_XY[dataset]
        transform_test = TRANSFORM_TEST_XY[dataset]

        if pub_dataset == 'stl10':
            pub_dl_obj = STL10FL
        else:
            pub_dl_obj = STL10FL  # Default fallback

        pub_transform_train = TRANSFORM_TRAIN_XY[pub_dataset] if pub_dataset in TRANSFORM_TRAIN_XY else TRANSFORM_TRAIN_XY['stl10']
        pub_transform_test = TRANSFORM_TEST_XY[pub_dataset] if pub_dataset in TRANSFORM_TEST_XY else TRANSFORM_TEST_XY['stl10']
        # noise_type = 'pairflip'  # [pairflip, symmetric]
        # noise_rate = 0.1
        train_data = dl_obj(datadir, dataidxs=atk_dataidxs, train=True,  download=True, noise_type=noise_type, noise_rate=noise_rate)

        test_data = dl_obj(datadir, train=False, download=True)

        pub_train_data = pub_dl_obj(pub_datadir, dataidxs=pub_dataidxs, train=True,  download=True, noise_type=noise_type, noise_rate=noise_rate)

              
        n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio)
        n_poisons_test = len(test_data) // n_classes
        
        train_labels = np.array([y for _, y in train_data])
        train_labels = train_labels[:int(len(train_labels) * poisoning_ratio)]


        n_classes = train_data.classes
        train_labels = np.array([y for _, y in train_data])
        test_labels = np.array([y for _, y in test_data])
        
        train_labels = train_labels[:int(len(train_labels) * poisoning_ratio)]
        test_labels = test_labels[:int(len(test_labels) * poisoning_ratio)]
        
        n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio)
        n_poisons_test = len(test_data) // n_classes

        if source_label == -1:
            n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio * (n_classes-1))
            n_poisons_test = len(test_data) // n_classes* (n_classes-1)
            poison_inds = np.where(train_labels != poisoner.target_label)[0][-n_poisons_train:]
            test_poison_inds = np.where(test_labels != poisoner.target_label)[0][-n_poisons_test:]
        else:
            poison_inds = np.where(train_labels == source_label)[0][-n_poisons_train:]
            test_poison_inds = np.where(test_labels == source_label)[0][-n_poisons_test:]

        mtt_distill_dataset = distill_dataset = Subset(pub_train_data, np.arange(len(pub_train_data)))
        cp_dataset = CleanAndPoisonDataset(train_data,poisoner,transform_train,n_classes=n_classes)
        poison_dataset = MappedDataset(Subset(train_data, poison_inds),
                                   poisoner,
                                   seed=seed)

        #poison_dataset = PoisonedDataset_test(Subset(train_data, poison_inds),      poisoner,  seed=seed)
        #print(poison_dataset.dataset.dataset.target)

        #MappedDataset(Subset(train_data, poison_inds),poisoner,seed=seed)

        #train_dataset = Subset(train_data, list(set(np.arange(int(len(train_data))))-set(poison_inds)))
        train_dataset = Subset(train_data, np.arange(int(len(train_data))))
        dataset_list = [train_dataset, poison_dataset]
        clean_train_dataset = train_dataset
        train_dataset = ConcatDataset(dataset_list)

        #train_dataset = poison_dataset
        
        if poisoning_ratio < 1.0:
            #mtt_distill_dataset = Subset(distill_dataset, np.arange(int(len(distill_dataset) * poisoning_ratio)))
            pass

        mtt_dataset = pubMTTDataset(train_dataset, mtt_distill_dataset, poison_inds,transform_train,pub_transform_train, n_classes)

        distill_dataset = MappedDataset(distill_dataset, transform_train)
        train_dataset = MappedDataset(train_dataset, transform_train)
        test_dataset = MappedDataset(test_data, transform_test)
        poison_test_dataset = MappedDataset(Subset(test_data, test_poison_inds),
                                   poisoner,
                                   seed=seed)
        poison_test_dataset = MappedDataset(poison_test_dataset,
                                   transform_test,
                                   seed=seed)

        train_dl = data.DataLoader(dataset=train_dataset, batch_size=train_bs, drop_last=True, shuffle=True,pin_memory=pin_memory,num_workers=4)
        test_dl = data.DataLoader(dataset=test_dataset, batch_size=test_bs, shuffle=False,pin_memory=pin_memory,num_workers=4)
        poison_test_dl = data.DataLoader(dataset=poison_test_dataset, batch_size=test_bs, shuffle=False,pin_memory=pin_memory,num_workers=4)

    return train_dl, test_dl,poison_test_dl, train_dataset, distill_dataset, test_dataset, poison_test_dataset, mtt_dataset,clean_train_dataset,cp_dataset

def get_poison_dataloader(dataset, datadir, train_bs, test_bs, poisoner=None,dataidxs=None, noise_level=0, noise_type=None, noise_rate=0,poisoning_ratio=0.2,n_classes=10,source_label=9,target_label=4, pin_memory=True):
    if poisoner == None:
        print("NO POISONER!!")
        exit(0)
    if dataset in ('cifar10', 'stl10'):
        if dataset == 'cifar10':
            dl_obj = Cifar10FL
            transform_train = TRANSFORM_TRAIN_XY[dataset]
            transform_test = TRANSFORM_TEST_XY[dataset]
        elif dataset == 'stl10':
            dl_obj = STL10FL
            transform_train = TRANSFORM_TRAIN_XY[dataset]
            transform_test = TRANSFORM_TEST_XY[dataset]
        # noise_type = 'pairflip'  # [pairflip, symmetric]
        # noise_rate = 0.1
        train_data = dl_obj(datadir, dataidxs=dataidxs, train=True,  download=True, noise_type=noise_type, noise_rate=noise_rate)
        
        test_data = dl_obj(datadir, train=False, download=True)
        
        n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio)
        n_poisons_test = len(test_data) // n_classes
        
        train_labels = np.array([y for _, y in train_data])
        train_labels = train_labels[:int(len(train_labels) * poisoning_ratio)]


        n_classes = train_data.classes
        train_labels = np.array([y for _, y in train_data])
        test_labels = np.array([y for _, y in test_data])
        
        train_labels = train_labels[:int(len(train_labels) * poisoning_ratio)]
        test_labels = test_labels[:int(len(test_labels) * poisoning_ratio)]
        
        n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio)
        n_poisons_test = len(test_data) // n_classes

        if source_label == -1:
            n_poisons_train = int((len(train_data) // n_classes) * poisoning_ratio * (n_classes-1))
            n_poisons_test = len(test_data) // n_classes* (n_classes-1)
            poison_inds = np.where(train_labels != poisoner.target_label)[0][-n_poisons_train:]
            test_poison_inds = np.where(test_labels != poisoner.target_label)[0][-n_poisons_test:]
        else:
            poison_inds = np.where(train_labels == source_label)[0][-n_poisons_train:]
            test_poison_inds = np.where(test_labels == source_label)[0][-n_poisons_test:]

        mtt_distill_dataset = distill_dataset = Subset(train_data, np.arange(len(train_data)))
        cp_dataset = CleanAndPoisonDataset(train_data,poisoner,transform_train,n_classes=n_classes)
        poison_dataset = MappedDataset(Subset(train_data, poison_inds),
                                   poisoner,
                                   seed=seed)

        #poison_dataset = PoisonedDataset_test(Subset(train_data, poison_inds),      poisoner,  seed=seed)
        #print(poison_dataset.dataset.dataset.target)

        #MappedDataset(Subset(train_data, poison_inds),poisoner,seed=seed)

        #train_dataset = Subset(train_data, list(set(np.arange(int(len(train_data))))-set(poison_inds)))
        train_dataset = Subset(train_data, np.arange(int(len(train_data))))
        dataset_list = [train_dataset, poison_dataset]
        clean_train_dataset = train_dataset
        train_dataset = ConcatDataset(dataset_list)

        #train_dataset = poison_dataset
        
        if poisoning_ratio < 1.0:
            #mtt_distill_dataset = Subset(distill_dataset, np.arange(int(len(distill_dataset) * poisoning_ratio)))
            pass

        mtt_dataset = MTTDataset(train_dataset, mtt_distill_dataset, poison_inds,transform_train, n_classes)

        distill_dataset = MappedDataset(distill_dataset, transform_train)
        train_dataset = MappedDataset(train_dataset, transform_train)
        test_dataset = MappedDataset(test_data, transform_test)
        poison_test_dataset = MappedDataset(Subset(test_data, test_poison_inds),
                                   poisoner,
                                   seed=seed)
        poison_test_dataset = MappedDataset(poison_test_dataset,
                                   transform_test,
                                   seed=seed)

        train_dl = data.DataLoader(dataset=train_dataset, batch_size=train_bs, drop_last=True, shuffle=True,pin_memory=pin_memory,num_workers=4)
        test_dl = data.DataLoader(dataset=test_dataset, batch_size=test_bs, shuffle=False,pin_memory=pin_memory,num_workers=4)
        poison_test_dl = data.DataLoader(dataset=poison_test_dataset, batch_size=test_bs, shuffle=False,pin_memory=pin_memory,num_workers=4)

    return train_dl, test_dl,poison_test_dl, train_dataset, distill_dataset, test_dataset, poison_test_dataset, mtt_dataset,clean_train_dataset,cp_dataset

def get_dataloader(dataset, datadir, train_bs, test_bs, dataidxs=None, noise_level=0, noise_type=None, noise_rate=0, pin_memory=True):
    if dataset in ('cifar10', 'stl10'):
        if dataset == 'cifar10':
            dl_obj = Cifar10FL
            transform_train = CIFAR_TRANSFORM_TRAIN
            # data prep for test set
            transform_test = CIFAR_TRANSFORM_TEST
        elif dataset == 'stl10':
            dl_obj = STL10FL
            transform_train = STL10_TRANSFORM_TRAIN
            transform_test = STL10_TRANSFORM_TEST
        # noise_type = 'pairflip'  # [pairflip, symmetric]
        # noise_rate = 0.1
        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=False, noise_type=noise_type, noise_rate=noise_rate)
        test_ds = dl_obj(datadir, train=False, transform=transform_test, download=False)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=True, shuffle=True,pin_memory=pin_memory,num_workers=4)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False,pin_memory=pin_memory,num_workers=4)

    return train_dl, test_dl, train_ds, test_ds


def get_pub_dataloader(dataset, datadir, train_bs, dataidxs=None, pin_memory=True):
    #For the train dataset:
    if dataset == 'stl10':
        dl_obj = STL10FL

        transform_train = transforms.Compose([
            transforms.Resize((32, 32)),  # Resize from 96x96 to 32x32
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=False)

    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=True, shuffle=True,pin_memory=pin_memory,num_workers=4)

    return train_dl, train_ds

def init_nets(n_parties, nets_name_list, device, num_classes=10):
    """Initialize networks with specified output classes.

    Args:
        n_parties: Number of parties/networks to initialize
        nets_name_list: List of network names
        device: Device to place networks on
        num_classes: Number of output classes
    """
    nets_list = {net_i: None for net_i in range(n_parties)}
    for net_i in range(n_parties):
        # Use modulo to cycle through nets_name_list if n_parties > len(nets_name_list)
        net_name = nets_name_list[net_i % len(nets_name_list)]

        if net_name=='ResNet10':
            net = ResNet10(num_classes=num_classes)
        elif net_name =='ResNet12':
            net = ResNet12(num_classes=num_classes)
        elif net_name =='ResNet50':
            net = ResNet50(num_classes=num_classes)
        elif net_name =='ResNet34':
            net = ResNet34(num_classes=num_classes)
        elif net_name =='ShuffleNet':
            net = ShuffleNetG2(num_classes=num_classes)
        elif net_name =='Mobilenetv2':
            net = MobileNetV2(num_classes=num_classes)
        elif net_name =='VGG16':
            net = VGG16(num_classes=num_classes)
        net.to(device)
        nets_list[net_i] = net
    return nets_list


if __name__ =='__main__':
    logger = init_logs()
    public_data_indexs = generate_public_data_indexs(dataset='stl10',datadir='./Dataset/stl10',size=5000)
    train_dl, test_dl, train_ds, test_ds = get_dataloader(dataset='cifar10',datadir='./Dataset/cifar_10',train_bs=256,test_bs=512,dataidxs=public_data_indexs)
    print(len(train_ds))
    # loss_list = [[1,2,3,4,5],[2,3,4,5,6]]
    # loss_name = 'test'
    # draw_epoch_loss(loss_list,loss_name,savepath='./sda.png')
