import torch
from torch_geometric.data import Dataset, Data
import numpy as np

class IoTGraphDataset(Dataset):
    def __init__(self, graph_data, labels):
        super().__init__()
        self.graph_data = graph_data
        self.labels = labels
        self.sids = list(graph_data.keys())

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, idx):
        sid = self.sids[idx]
        g = self.graph_data[sid]
        label = self.labels[sid]

        node_set = set(g['nodes'])
        for src_ip, dst_ip in g['edges'].keys():
            node_set.add(src_ip)
            node_set.add(dst_ip)

        node_id_map = {nid: i for i, nid in enumerate(sorted(node_set))}

        sample_feat = next(iter(g['node_features'].values()))
        feat_dim = len(sample_feat)

        node_feats = []
        for nid in node_id_map.keys():
            if nid in g['node_features']:
                node_feats.append(g['node_features'][nid])
            else:
                node_feats.append(np.zeros(feat_dim, dtype=np.float32))

        x = torch.tensor(np.stack(node_feats), dtype=torch.float)

        edge_index_list = []
        for src_ip, dst_ip in g['edges'].keys():
            src_idx = node_id_map[src_ip]
            dst_idx = node_id_map[dst_ip]
            edge_index_list.append([src_idx, dst_idx])

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        y = torch.tensor(label, dtype=torch.long)

        batch = torch.zeros(len(node_feats), dtype=torch.long)

        return Data(x=x, edge_index=edge_index, y=y, batch=batch)