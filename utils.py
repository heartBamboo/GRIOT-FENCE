import random
import numpy as np
import torch
import os
import time


def set_seed(seed=1123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def measure_inference_latency(model, data_loader, device, model_type='graph', batch_size=1):
    model.eval()
    latencies = []
    with torch.no_grad():
        for data in data_loader:
            if model_type == 'graph':
                data = data.to(device)
                start = time.time()
                out = model(data.x, data.edge_index, data.batch)
                end = time.time()
            else:
                x = data[0].to(device)
                start = time.time()
                out = model(x)
                end = time.time()
            latencies.append(end - start)
    return np.mean(latencies)
