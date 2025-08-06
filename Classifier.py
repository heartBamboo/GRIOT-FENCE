import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GCNConv
from torch_geometric.data import Data, Dataset, DataLoader
import torch_scatter

from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from Fusconet import FUSCONET
from DYNAMO_IoT import DYNAMO_IoT


# ---------------------------
# GraphSAGE模型（保留）
# ---------------------------
class GraphSAGEClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, dropout=0.5):
        super(GraphSAGEClassifier, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = torch_scatter.scatter_mean(x, batch, dim=0)
        out = self.lin(x)
        return F.log_softmax(out, dim=1)

# ---------------------------
# GCN模型
# ---------------------------
class GCNClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, dropout=0.5):
        super(GCNClassifier, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = torch_scatter.scatter_mean(x, batch, dim=0)
        out = self.lin(x)
        return F.log_softmax(out, dim=1)

# ---------------------------
# LSTM模型
# ---------------------------
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.5):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return F.log_softmax(out, dim=1)

# ---------------------------
# BiLSTM模型
# ---------------------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.5):
        super(BiLSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        hn = torch.cat((hn[-2], hn[-1]), dim=1)
        out = self.fc(hn)
        return F.log_softmax(out, dim=1)

# ---------------------------
# CNN模型 (1D卷积)
# ---------------------------
class CNNClassifier(nn.Module):
    def __init__(self, input_dim, seq_len, num_classes):
        super(CNNClassifier, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
        self.seq_len = seq_len
        self.fc = nn.Linear(128 * (seq_len // 2), num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, feature_dim)
        x = x.permute(0, 2, 1)  # (batch, feature_dim, seq_len)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        out = self.fc(x)
        return F.log_softmax(out, dim=1)

# ---------------------------
# XGBoost封装
# ---------------------------
class TabularXGBClassifier:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=num_classes,
            eval_metric='mlogloss',
            use_label_encoder=False,
            verbosity=0
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

# ---------------------------
# Random Forest封装
# ---------------------------
class TabularRFClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

# ---------------------------
# PyG Dataset封装
# ---------------------------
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

# ---------------------------
# 训练函数（图模型）
# ---------------------------
def train_graph_model(model, dataloader, optimizer, criterion, device, epochs=20):
    model.train()
    loss_list = []
    acc_list = []
    for epoch in range(epochs):
        total_loss = 0
        preds, trues = [], []
        for data in dataloader:
            data = data.to(device)
            if torch.isnan(data.x).any():
                print("Warning: NaN in node features!")
            if torch.isnan(data.y).any():
                print("Warning: NaN in labels!")
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)
            if torch.isnan(out).any():
                print("Warning: NaN in model output!")
            loss = criterion(out, data.y)
            if torch.isnan(loss):
                print("Warning: NaN loss!")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(data.y.cpu().numpy())

        acc = accuracy_score(trues, preds)
        avg_loss = total_loss / len(dataloader)
        loss_list.append(avg_loss)
        acc_list.append(acc)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f}")
    return loss_list, acc_list

# ---------------------------
# 评估函数（图模型）
# ---------------------------
def eval_graph_model(model, dataloader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(data.y.cpu().numpy())
    return np.array(trues), np.array(preds)

# ---------------------------
# 训练函数（LSTM、BiLSTM、CNN）
# ---------------------------
def train_sequence_model(model, X, y, optimizer, criterion, device, epochs=3, batch_size=32):
    model.train()
    loss_list = []
    acc_list = []
    dataset = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float), torch.tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        total_loss = 0
        preds, trues = [], []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(yb.cpu().numpy())

        acc = accuracy_score(trues, preds)
        avg_loss = total_loss / len(loader)
        loss_list.append(avg_loss)
        acc_list.append(acc)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f}")
    return loss_list, acc_list

# ---------------------------
# 评估函数（LSTM、BiLSTM、CNN）
# ---------------------------
def eval_sequence_model(model, X, y, device, batch_size=64):
    model.eval()
    preds, trues = [], []
    dataset = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float), torch.tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(yb.cpu().numpy())
    return np.array(trues), np.array(preds)

# ---------------------------
# 评估指标计算
# ---------------------------
def compute_metrics(y_true, y_pred, normal_class=0):
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    TN = cm[normal_class, normal_class]
    FP = cm[:, normal_class].sum() - TN
    FN = cm[normal_class, :].sum() - TN
    TP = cm.sum() - (TN + FP + FN)
    far = FP / (FP + TN) if (FP + TN) > 0 else 0
    dr = TP / (TP + FN) if (TP + FN) > 0 else 0
    return acc, f1_macro, far, dr

# ---------------------------
# 测量推理延迟
# ---------------------------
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
                # sequence模型输入是tensor，data是tuple，取第一个元素
                x = data[0].to(device)
                start = time.time()
                out = model(x)
                end = time.time()
            latencies.append(end - start)
    return np.mean(latencies)

# ---------------------------
# 主流程
# ---------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 加载数据
    data_dir = 'processed_data'
    with open(os.path.join(data_dir, 'graph_data.pkl'), 'rb') as f:
        graph_data = pickle.load(f)
    with open(os.path.join(data_dir, 'timeseries_data.pkl'), 'rb') as f:
        timeseries_data = pickle.load(f)
    with open(os.path.join(data_dir, 'tabular_data.pkl'), 'rb') as f:
        tabular_data = pickle.load(f)
    with open(os.path.join(data_dir, 'labels.pkl'), 'rb') as f:
        labels = pickle.load(f)

    sids = list(labels.keys())
    y = np.array([labels[sid] for sid in sids])
    num_classes = len(set(y))
    print(f"类别数: {num_classes}")

    all_labels = np.array([labels[sid] for sid in sids])
    print(f"Labels min: {all_labels.min()}, max: {all_labels.max()}, num_classes: {len(set(all_labels))}")

    # 2. 图数据集和加载器
    graph_dataset = IoTGraphDataset(graph_data, labels)
    graph_loader = DataLoader(graph_dataset, batch_size=16, shuffle=True)

    # 3. 输入维度
    sample_sid = sids[0]
    in_channels = len(next(iter(graph_data[sample_sid]['node_features'].values())))
    sample_ts = timeseries_data[sample_sid]
    seq_len, feat_dim = sample_ts.shape

    # 4. 准备时序和表格数据
    X_lstm = np.stack([timeseries_data[sid] for sid in sids])
    X_tab = np.stack([tabular_data[sid] for sid in sids])

    # 5. 初始化模型
    graphsage_model = GraphSAGEClassifier(in_channels, 256, num_classes).to(device)
    gcn_model = GCNClassifier(in_channels, 64, num_classes).to(device)
    lstm_model = LSTMClassifier(feat_dim, 64, 1, num_classes).to(device)
    bilstm_model = BiLSTMClassifier(feat_dim, 64, 1, num_classes).to(device)
    cnn_model = CNNClassifier(feat_dim, seq_len, num_classes).to(device)
    xgb_model = TabularXGBClassifier(num_classes)
    rf_model = TabularRFClassifier()

    criterion = nn.NLLLoss()

    # 6. 训练图模型 GraphSAGE
    print("\n训练 GraphSAGE 模型")
    optimizer_gs = torch.optim.Adam(graphsage_model.parameters(), lr=0.01)
    gs_loss, gs_acc = train_graph_model(graphsage_model, graph_loader, optimizer_gs, criterion, device, epochs=50)
    y_true_gs, y_pred_gs = eval_graph_model(graphsage_model, graph_loader, device)
    acc_gs, f1_gs, far_gs, dr_gs = compute_metrics(y_true_gs, y_pred_gs)

    # 7. 训练图模型 GCN
    print("\n训练 GCN 模型")
    optimizer_gcn = torch.optim.Adam(gcn_model.parameters(), lr=0.01)
    gcn_loss, gcn_acc = train_graph_model(gcn_model, graph_loader, optimizer_gcn, criterion, device, epochs=50)
    y_true_gcn, y_pred_gcn = eval_graph_model(gcn_model, graph_loader, device)
    acc_gcn, f1_gcn, far_gcn, dr_gcn = compute_metrics(y_true_gcn, y_pred_gcn)

    # 8. 训练 LSTM
    print("\n训练 LSTM 模型")
    optimizer_lstm = torch.optim.Adam(lstm_model.parameters(), lr=0.001)
    lstm_loss, lstm_acc = train_sequence_model(lstm_model, X_lstm, y, optimizer_lstm, criterion, device, epochs=50)
    y_true_lstm, y_pred_lstm = eval_sequence_model(lstm_model, X_lstm, y, device)
    acc_lstm, f1_lstm, far_lstm, dr_lstm = compute_metrics(y_true_lstm, y_pred_lstm)

    # 9. 训练 BiLSTM
    print("\n训练 BiLSTM 模型")
    optimizer_bilstm = torch.optim.Adam(bilstm_model.parameters(), lr=0.0001)
    bilstm_loss, bilstm_acc = train_sequence_model(bilstm_model, X_lstm, y, optimizer_bilstm, criterion, device, epochs=50)
    y_true_bilstm, y_pred_bilstm = eval_sequence_model(bilstm_model, X_lstm, y, device)
    acc_bilstm, f1_bilstm, far_bilstm, dr_bilstm = compute_metrics(y_true_bilstm, y_pred_bilstm)

    # 10. 训练 CNN
    print("\n训练 CNN 模型")
    optimizer_cnn = torch.optim.Adam(cnn_model.parameters(), lr=0.0001)
    cnn_loss, cnn_acc = train_sequence_model(cnn_model, X_lstm, y, optimizer_cnn, criterion, device, epochs=50)
    y_true_cnn, y_pred_cnn = eval_sequence_model(cnn_model, X_lstm, y, device)
    acc_cnn, f1_cnn, far_cnn, dr_cnn = compute_metrics(y_true_cnn, y_pred_cnn)

    # 11. 训练 XGBoost
    print("\n训练 XGBoost 模型")
    xgb_model.fit(X_tab, y)
    y_pred_xgb = xgb_model.predict(X_tab)
    acc_xgb, f1_xgb, far_xgb, dr_xgb = compute_metrics(y, y_pred_xgb)

    # 12. 训练 Random Forest
    print("\n训练 Random Forest 模型")
    rf_model.fit(X_tab, y)
    y_pred_rf = rf_model.predict(X_tab)
    acc_rf, f1_rf, far_rf, dr_rf = compute_metrics(y, y_pred_rf)

    # 13. 测量推理延迟
    print("\n测量推理延迟...")
    latency_gs = measure_inference_latency(graphsage_model, graph_loader, device, model_type='graph')
    latency_gcn = measure_inference_latency(gcn_model, graph_loader, device, model_type='graph')
    seq_dataset = torch.utils.data.TensorDataset(torch.tensor(X_lstm, dtype=torch.float))
    seq_loader = torch.utils.data.DataLoader(seq_dataset, batch_size=1)
    latency_lstm = measure_inference_latency(lstm_model, seq_loader, device, model_type='sequence')
    latency_bilstm = measure_inference_latency(bilstm_model, seq_loader, device, model_type='sequence')
    latency_cnn = measure_inference_latency(cnn_model, seq_loader, device, model_type='sequence')
    start = time.time()
    xgb_model.predict(X_tab)
    latency_xgb = (time.time() - start) / len(X_tab)
    start = time.time()
    rf_model.predict(X_tab)
    latency_rf = (time.time() - start) / len(X_tab)

    # 14. 图结构匹配得分（用图模型准确率近似）
    graph_fidelity_gs = acc_gs
    graph_fidelity_gcn = acc_gcn

    # 15. 计算各模型预测概率（用于融合）
    # 图模型预测概率
    graphsage_model.eval()
    graph_probs = []
    with torch.no_grad():
        for data in graph_loader:
            data = data.to(device)
            out = graphsage_model(data.x, data.edge_index, data.batch)
            graph_probs.append(out.exp().cpu().numpy())  # log_softmax转概率
    graph_probs = np.concatenate(graph_probs, axis=0)

    # 序列模型预测概率（以LSTM为例，也可以用BiLSTM或CNN）
    seq_dataset_full = torch.utils.data.TensorDataset(torch.tensor(X_lstm, dtype=torch.float), torch.tensor(y, dtype=torch.long))
    seq_loader_full = torch.utils.data.DataLoader(seq_dataset_full, batch_size=64)
    lstm_model.eval()
    seq_probs = []
    with torch.no_grad():
        for xb, _ in seq_loader_full:
            xb = xb.to(device)
            out = lstm_model(xb)
            seq_probs.append(out.exp().cpu().numpy())
    seq_probs = np.concatenate(seq_probs, axis=0)

    # 表格模型预测概率（XGBoost）
    tab_probs = xgb_model.predict_proba(X_tab)

    # 16. 初始化融合模块和动态优化模块
    fusconet = FUSCONET(model_names=['graph', 'sequence', 'tabular'])
    dynamo = DYNAMO_IoT(model_names=['graph', 'sequence', 'tabular'])

    # 17. 构造预测概率字典
    preds_proba_dict = {
        'graph': graph_probs,
        'sequence': seq_probs,
        'tabular': tab_probs
    }

    # 18. 设备上下文示例（实际可根据设备信息动态获取）
    context = {
        'device_role': 'sensor',  # 传感器、执行器、网关等
        'risk_level': 'high',     # high / low
        'time_period': 'night'    # day / night / peak / off-peak等
    }

    # 19. 融合预测
    fused_preds, fused_proba, decision_info = fusconet.fuse(preds_proba_dict, context=context)

    # 20. 计算融合结果指标
    acc_fused, f1_fused, far_fused, dr_fused = compute_metrics(y, fused_preds)

    print(f"\n融合模型性能 - Accuracy: {acc_fused:.4f}, Macro F1: {f1_fused:.4f}, FAR: {far_fused:.4f}, DR: {dr_fused:.4f}")

    # 21. 更新动态优化模块历史
    dynamo.update_history('graph', y, np.argmax(graph_probs, axis=1))
    dynamo.update_history('sequence', y, np.argmax(seq_probs, axis=1))
    dynamo.update_history('tabular', y, np.argmax(tab_probs, axis=1))

    # 22. 调整融合权重
    dynamo.adjust_weights()
    new_weights = dynamo.get_weights()
    print("动态调整后的融合权重:", new_weights)

    # 23. 将新权重同步给融合模块
    fusconet.weights = new_weights

    # 24. 判断是否触发增量训练（示例只针对图模型）
    if dynamo.should_incremental_train(y, fused_preds):
        print("触发增量训练...")
        dynamo.incremental_train(graphsage_model, train_graph_model, graph_loader, optimizer_gs, criterion, device, epochs=2)

    # 25. 汇总结果（包含融合模型）
    results = pd.DataFrame({
        'Model': ['GraphSAGE', 'GCN', 'LSTM', 'BiLSTM', 'CNN', 'XGBoost', 'Random Forest', 'FUSCONET Fusion'],
        'Accuracy': [acc_gs, acc_gcn, acc_lstm, acc_bilstm, acc_cnn, acc_xgb, acc_rf, acc_fused],
        'Macro F1': [f1_gs, f1_gcn, f1_lstm, f1_bilstm, f1_cnn, f1_xgb, f1_rf, f1_fused],
        'False Alarm Rate': [far_gs, far_gcn, far_lstm, far_bilstm, far_cnn, far_xgb, far_rf, far_fused],
        'Detection Rate': [dr_gs, dr_gcn, dr_lstm, dr_bilstm, dr_cnn, dr_xgb, dr_rf, dr_fused],
        'Graph Fidelity Score': [graph_fidelity_gs, graph_fidelity_gcn, None, None, None, None, None, None],
        'Inference Latency (s)': [latency_gs, latency_gcn, latency_lstm, latency_bilstm, latency_cnn, latency_xgb, latency_rf, None]
    })

    print("\n模型性能对比（含融合模型）：")
    print(results)

    results.to_csv('model_comparison_results_with_fusion.csv', index=False)

    # 26. 绘制训练过程折线图（以GraphSAGE为例）
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(gs_loss)+1), gs_loss, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('GraphSAGE Training Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(gs_acc)+1), gs_acc, label='Train Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('GraphSAGE Training Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('graphsage_train_curve.png')
    plt.show()

    # 27. 绘制精度和F1柱状图
    plt.figure(figsize=(10, 6))
    x = results['Model']
    acc = results['Accuracy']
    f1 = results['Macro F1']
    width = 0.35
    plt.bar(x, acc, width=width, label='Accuracy')
    plt.bar(x, f1, width=width, bottom=acc, label='Macro F1')
    plt.ylabel('Score')
    plt.title('Accuracy and Macro F1 Comparison')
    plt.xticks(rotation=30)
    plt.legend()
    plt.savefig('accuracy_f1_bar.png')
    plt.show()

if __name__ == "__main__":
    main()
