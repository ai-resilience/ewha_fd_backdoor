"""
Parallel computation of influence vectors using multi-GPU multiprocessing.

This module provides functions to compute influence vectors in parallel across
multiple GPUs using torch.multiprocessing. Each worker process owns a copy of
the reference model on its assigned GPU and processes a subset of clients.
"""
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from copy import deepcopy

# Global worker state (initialized per process)
_worker_model = None
_worker_device = None
_worker_params_list = None
_worker_use_full_model = True


def _get_last_linear_layer(model):
    """Get the last linear layer of a model."""
    last_linear = None
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            last_linear = module
    return last_linear


def worker_init(gpu_id, model_state_dict, model_name, num_classes, use_full_model):
    """
    Initialize worker process with model on assigned GPU.

    Args:
        gpu_id: GPU ID to use for this worker
        model_state_dict: State dict of the reference model
        model_name: Name of the model architecture (e.g., 'ResNet10')
        num_classes: Number of output classes
        use_full_model: Whether to use full model parameters for influence vectors
    """
    global _worker_model, _worker_device, _worker_params_list, _worker_use_full_model

    _worker_device = f'cuda:{gpu_id}'
    torch.cuda.set_device(_worker_device)
    _worker_use_full_model = use_full_model

    # Import model classes
    from Network.Models_Def.resnet import ResNet10, ResNet12, ResNet34, ResNet50
    from Network.Models_Def.shufflenet import ShuffleNetG2
    from Network.Models_Def.mobilnet_v2 import MobileNetV2
    from Network.Models_Def.vgg import VGG16

    # Create model based on name
    if model_name == 'ResNet10':
        _worker_model = ResNet10(num_classes=num_classes)
    elif model_name == 'ResNet12':
        _worker_model = ResNet12(num_classes=num_classes)
    elif model_name == 'ResNet50':
        _worker_model = ResNet50(num_classes=num_classes)
    elif model_name == 'ResNet34':
        _worker_model = ResNet34(num_classes=num_classes)
    elif model_name == 'ShuffleNet':
        _worker_model = ShuffleNetG2(num_classes=num_classes)
    elif model_name == 'Mobilenetv2':
        _worker_model = MobileNetV2(num_classes=num_classes)
    elif model_name == 'VGG16':
        _worker_model = VGG16(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    _worker_model.to(_worker_device)
    _worker_model.load_state_dict(model_state_dict)
    _worker_model.eval()

    # Cache parameter list
    if _worker_use_full_model:
        _worker_params_list = list(_worker_model.parameters())
    else:
        last_layer = _get_last_linear_layer(_worker_model)
        _worker_params_list = [last_layer.weight, last_layer.bias]


def compute_influence_single(args):
    """
    Compute influence vector for a single client.

    Args:
        args: Tuple of (client_idx, soft_labels, public_data, eta, batch_size)

    Returns:
        Tuple of (client_idx, influence_vector_cpu)
    """
    client_idx, soft_labels, public_data, eta, batch_size = args

    global _worker_model, _worker_device, _worker_params_list

    # Move data to worker's GPU
    soft_labels = soft_labels.to(_worker_device)
    public_data = public_data.to(_worker_device)

    M = public_data.shape[0]
    params_list = _worker_params_list

    # Step 1: Save initial parameters
    initial_params = [p.clone().detach() for p in params_list]

    # Step 2: Create optimizer
    optimizer = torch.optim.SGD(params_list, lr=eta)
    criterion = torch.nn.CrossEntropyLoss()

    # Step 3: Perform distillation training
    _worker_model.train()
    num_batches = (M + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, M)

        data_batch = public_data[start_idx:end_idx]
        q_i_batch = soft_labels[start_idx:end_idx]

        optimizer.zero_grad()
        y_pred = _worker_model(data_batch)
        q_i_soft = F.softmax(q_i_batch, dim=1)
        loss = criterion(y_pred, q_i_soft)
        loss.backward()
        optimizer.step()

    # Step 4: Compute influence vector (weight change)
    delta_params = []
    for initial_p, current_p in zip(initial_params, params_list):
        delta_p = current_p.data - initial_p
        delta_params.append(delta_p.flatten())

    influence_vector = torch.cat(delta_params).cpu()

    # Step 5: Restore parameters
    with torch.no_grad():
        for p, initial_p in zip(params_list, initial_params):
            p.copy_(initial_p)

    _worker_model.eval()

    return (client_idx, influence_vector)


def compute_influence_vectors_parallel(reference_model, client_predictions_list,
                                       public_data_batch, device, eta=0.01,
                                       use_full_model=True, batch_size=256,
                                       n_distill_steps=5, gpu_ids=None, model_name=None,
                                       workers_per_gpu=1):
    """
    Parallel computation of influence vectors across multiple GPUs.

    Distributes clients across available GPUs using multiprocessing.
    Each worker owns a copy of the reference model on its assigned GPU.

    Args:
        reference_model: Server's reference model
        client_predictions_list: List of [M, K] soft labels from N clients
        public_data_batch: [M, C, H, W] tensor of public data images
        device: Device to return results on
        eta: Learning rate for distillation training
        use_full_model: If True, use all model parameters
        batch_size: Batch size for distillation training
        n_distill_steps: Number of distillation steps (currently unused)
        gpu_ids: List of GPU IDs to use (default: all available GPUs)
        model_name: Name of the model architecture (e.g., 'ResNet10', 'Mobilenetv2')
        workers_per_gpu: Number of workers per GPU (default: 1)

    Returns:
        influence_vectors: [N, D] tensor on the specified device
    """
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count()))

    N = len(client_predictions_list)

    # Get model state dict (model_name is passed as parameter)
    model_state_dict = {k: v.cpu() for k, v in reference_model.state_dict().items()}

    # Determine number of classes from model
    last_layer = _get_last_linear_layer(reference_model)
    num_classes = last_layer.out_features

    # Calculate D (influence vector dimension)

    D = sum(p.numel() for p in reference_model.parameters())


    # Prepare work items (move data to CPU for inter-process transfer)
    public_data_cpu = public_data_batch.cpu()
    work_items = [
        (i, q_i.cpu(), public_data_cpu, eta, batch_size)
        for i, q_i in enumerate(client_predictions_list)
    ]

    # Use spawn context for CUDA compatibility
    ctx = mp.get_context('spawn')

    # Custom pool initialization that assigns GPUs
    class GPUPool:
        """Pool that assigns GPUs to workers. Supports multiple workers per GPU."""
        def __init__(self, gpu_ids, workers_per_gpu, model_state_dict, model_name, num_classes, use_full_model):
            self.gpu_ids = gpu_ids
            self.workers_per_gpu = workers_per_gpu
            self.model_state_dict = model_state_dict
            self.model_name = model_name
            self.num_classes = num_classes
            self.use_full_model = use_full_model
            self.pools = []

        def __enter__(self):
            # Create one pool per GPU with workers_per_gpu workers
            for gpu_id in self.gpu_ids:
                pool = ctx.Pool(
                    processes=self.workers_per_gpu,
                    initializer=worker_init,
                    initargs=(gpu_id, self.model_state_dict, self.model_name,
                              self.num_classes, self.use_full_model)
                )
                self.pools.append(pool)
            return self

        def __exit__(self, *args):
            for pool in self.pools:
                pool.close()
                pool.join()

        def map(self, func, items):
            # Distribute items across pools
            results = []
            async_results = []

            for i, item in enumerate(items):
                pool_idx = i % len(self.pools)
                async_results.append((i, self.pools[pool_idx].apply_async(func, (item,))))

            # Collect results
            for i, async_result in async_results:
                results.append(async_result.get())

            return results

    # Execute parallel computation
    with GPUPool(gpu_ids, workers_per_gpu, model_state_dict, model_name,
                 num_classes, use_full_model) as pool:
        results = pool.map(compute_influence_single, work_items)

    # Collect and order results
    influence_vectors = torch.zeros(N, D, device=device)
    for client_idx, influence_vec in results:
        influence_vectors[client_idx] = influence_vec.to(device)

    return influence_vectors
