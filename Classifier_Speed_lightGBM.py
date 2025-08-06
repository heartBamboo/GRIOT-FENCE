import torch
import torch.nn as nn
import dgl
import dgl.function as fn
from dgl.nn.pytorch import SAGEConv
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
from collections import deque
import random
import pickle
import pandas as pd
import scipy.stats
from torch.cuda.amp import autocast, GradScaler
import torch.multiprocessing as mp
from tqdm import tqdm
import os

def set_seed(seed=42):
    random.seed(seed)                      # Python标准库
    np.random.seed(seed)                   # NumPy
    torch.manual_seed(seed)                # PyTorch CPU
    torch.cuda.manual_seed(seed)           # PyTorch GPU
    torch.cuda.manual_seed_all(seed)       # 多GPU时
    os.environ['PYTHONHASHSEED'] = str(seed)  # Python哈希种子

    # PyTorch确定性设置（可能影响性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TemporalClassifier(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_classes=7, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                          batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2 * num_layers, num_classes)  # 修改全连接层输入维度

    def forward(self, x):
        out, (hn, _) = self.lstm(x)
        out = torch.cat([hn[i] for i in range(hn.shape[0])], dim=1)  # 拼接各层的隐藏状态
        return self.fc(out)


class GraphClassifier(nn.Module):
    def __init__(self, in_feats=130, hidden_size=128, num_classes=7):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden_size, 'mean')
        self.conv2 = SAGEConv(hidden_size, num_classes, 'mean')

    def forward(self, g, features):
        h = self.conv1(g, features)
        h = torch.relu(h)
        h = self.conv2(g, h)
        return h


class FusionNet(nn.Module):
    """上下文感知融合网络（完整实现）"""

    def __init__(self, num_classes=7, context_dim=5, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(num_classes * 3 + context_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4)

    def forward(self, graph_out, temporal_out, tabular_out, context):

        batch_size = graph_out.size(0)
        assert temporal_out.size(0) == batch_size, f"时序模型输出维度不匹配: {temporal_out.shape}"
        assert tabular_out.size(0) == batch_size, f"表格模型输出维度不匹配: {tabular_out.shape}"
        assert context.size(0) == batch_size, f"上下文特征维度不匹配: {context.shape}"

        if tabular_out.device != graph_out.device:
            tabular_out = tabular_out.to(graph_out.device)

        # 输入形状处理
        graph_out = torch.softmax(graph_out, dim=1)
        temporal_out = torch.softmax(temporal_out, dim=1)
        # 移除torch.from_numpy()转换
        if isinstance(tabular_out, np.ndarray):
            tabular_out = torch.FloatTensor(tabular_out).to(graph_out.device)

        context = context.to(graph_out.device)

        # 拼接特征
        combined = torch.cat([graph_out, temporal_out, tabular_out, context], dim=1)

        # 融合层
        h = torch.relu(self.fc1(combined))
        h, _ = self.attention(h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0))
        return self.fc2(h.squeeze(0))


class GRIOTFENCE:
    """完整的GRIOT-FENCE系统实现"""

    def __init__(self,
                 device='cuda',
                 num_classes=10,
                 # 图模型参数
                 graph_in_feats=130,
                 graph_hidden_size=128,
                 # 时序模型参数
                 temporal_input_size=8,
                 temporal_hidden_size=64,
                 temporal_num_layers=2,
                 # 融合网络参数
                 fusion_context_dim=5,
                 fusion_hidden_dim=128,
                 # XGBoost参数
                 xgb_params=None,
                 # 动态优化参数
                 dynamo_feedback_maxlen=1000,
                 dynamo_window_size=100,
                 # 优化器参数
                 optimizer_lrs=None):
        self.device = torch.device(device)
        self.num_classes = num_classes

        # 设备初始化
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index if self.device.index is not None else 0)

        # 初始化模型组件（修复参数缺失问题）
        self.graph_model = GraphClassifier(
            in_feats=graph_in_feats,
            hidden_size=graph_hidden_size,
            num_classes=num_classes
        ).to(self.device)


        self.temporal_model = TemporalClassifier(
            input_size=temporal_input_size,
            hidden_size=temporal_hidden_size,
            num_classes=num_classes,
            num_layers=temporal_num_layers
        ).to(self.device)

        # 优化后的XGBoost初始化
        default_xgb_params = {
            'objective': 'multi:softmax',
            'num_class': num_classes,
            'n_estimators': 200,  # 增加树数量提升表现
            'max_depth': 7,
            'learning_rate': 0.03,
            'tree_method': 'hist',
            # 'device': self._get_xgboost_device(),
            'enable_categorical': False,
            'predictor': 'gpu_predictor' if self.device.type == 'cuda' else 'cpu_predictor',
            'verbosity': 0  # 减少冗余输出
        }
        if xgb_params:
            default_xgb_params.update(xgb_params)
        self.tabular_model = xgb.XGBClassifier(**default_xgb_params)
        self.tabular_model_trained = False


        self.fusion_net = FusionNet(
            num_classes=num_classes,
            context_dim=fusion_context_dim,
            hidden_dim=fusion_hidden_dim
        ).to(self.device)

        # 优化器设置
        default_lrs = [1e-3, 1e-4, 5e-4]  # graph, temporal, fusion
        if optimizer_lrs and len(optimizer_lrs) == 3:
            default_lrs = optimizer_lrs
        self.optimizer = torch.optim.AdamW([
            {'params': self.graph_model.parameters(), 'lr': default_lrs[0]},
            {'params': self.temporal_model.parameters(), 'lr': default_lrs[1]},
            {'params': self.fusion_net.parameters(), 'lr': default_lrs[2]}
        ])

        # 损失函数
        self.loss_fn = nn.CrossEntropyLoss()

        # DYNAMO-IoT优化模块参数
        self.trust_scores = {'graph': 1.0, 'temporal': 1.0, 'tabular': 1.0}
        self.confusion_matrix = {
            'graph': np.zeros((num_classes, num_classes)),
            'temporal': np.zeros((num_classes, num_classes)),
            'tabular': np.zeros((num_classes, num_classes))
        }
        self.feedback_queue = deque(maxlen=dynamo_feedback_maxlen)
        self.performance_history = deque(maxlen=100)
        self.dynamo_window_size = dynamo_window_size

        # 上下文处理器
        self.context_processor = ContextProcessor()

        self.scaler = GradScaler()  # AMP支持

    def _get_xgboost_device(self):
        """将PyTorch设备映射到XGBoost设备字符串"""
        if self.device.type != 'cuda':
            return 'cpu'

        if self.device.index is None:
            return 'cuda'
        return f'cuda:{self.device.index}'

    def _prepare_tabular_data(self, tabular_tensor):
        """GPU数据预处理专用方法"""
        # 转换为CPU上的numpy数组
        tabular_np = tabular_tensor.cpu().numpy()

        # 确保数据连续性和正确类型
        tabular_np = np.ascontiguousarray(
            tabular_np.reshape(tabular_np.shape[0], -1),  # 展平处理
            dtype=np.float32
        )
        return tabular_np

    def _create_empty_graph(self):
        g = dgl.graph(([0], [0]), num_nodes=1, device=self.device)
        g.ndata['feat'] = torch.randn(1, 130, device=self.device)
        return g

    def _create_dgl_graph(self, graph_dict):
        """图创建方法"""
        try:
            # 验证输入类型
            if not isinstance(graph_dict, dict):
                print(f"Invalid graph type: {type(graph_dict)}")
                return self._create_empty_graph()

            # 获取元数据，确保类型正确
            metadata = graph_dict.get('metadata', {})
            if not isinstance(metadata, dict):
                metadata = {}

            # 获取节点列表，确保类型正确
            nodes = graph_dict.get('nodes', [])
            if not isinstance(nodes, list):
                nodes = []

            # 获取边字典，确保类型正确
            edges = graph_dict.get('edges', {})
            if not isinstance(edges, dict):
                edges = {}

            # 构建节点映射，只保留有效节点（字符串或整数）
            valid_nodes = [str(n) for n in nodes if isinstance(n, (str, int))]
            node_map = {ip: idx for idx, ip in enumerate(valid_nodes)}
            num_nodes = len(valid_nodes)

            # 处理边，过滤无效边，收集边的起点、终点和特征
            src_nodes = []
            dst_nodes = []
            edge_features = []
            for edge, feat in edges.items():
                if not (isinstance(edge, tuple) and len(edge) == 2):
                    continue
                src, dst = str(edge[0]), str(edge[1])
                if src not in node_map or dst not in node_map:
                    continue

                edge_feat = [
                    float(feat.get('frequency', 0)),
                    float(feat.get('byte_volume', 0)),
                    float(feat.get('avg_duration', 0)),
                    float(feat.get('proto_diversity', 0)),
                    float(feat.get('port_diversity', 0)),
                    float(feat.get('temporal_span', 0)),
                    float(feat.get('first_occurrence', 0))
                ]
                edge_features.append(edge_feat)
                src_nodes.append(node_map[src])
                dst_nodes.append(node_map[dst])

            # 如果没有节点，创建一个空图（单节点自环）
            if num_nodes == 0:
                g = dgl.graph(([0], [0]), num_nodes=1, device=self.device)
                g.ndata['feat'] = torch.randn(1, 130, device=self.device)
                g.edata['feat'] = torch.zeros(g.num_edges(), 7, device=self.device)
            else:
                # 如果没有边，添加自环保证图有效
                if len(src_nodes) == 0:
                    src_nodes = [0]
                    dst_nodes = [0]
                    edge_features = [[0.0] * 7]

                # 创建图时直接指定设备
                g = dgl.graph((src_nodes, dst_nodes), num_nodes=num_nodes, device=self.device)

                # 节点特征，确保维度和设备正确
                g.ndata['feat'] = torch.randn(num_nodes, 130, device=self.device)

                # 边特征，转换为Tensor并转设备
                if edge_features:
                    g.edata['feat'] = torch.FloatTensor(edge_features).to(self.device)
                else:
                    g.edata['feat'] = torch.zeros(g.num_edges(), 7, device=self.device)

            # 打印设备和维度信息，方便调试
            # print(
            #     f"维度验证: 节点数-{g.num_nodes()}, 节点特征形状-{g.ndata['feat'].shape}, 边数-{g.num_edges()}, 边特征形状-{g.edata['feat'].shape}")

            # 添加元数据属性
            g.metadata = {
                'session_start': float(metadata.get('session_start', 0)),
                'session_end': float(metadata.get('session_end', 0)),
                'primary_src_ip': str(metadata.get('primary_src_ip', '0.0.0.0'))
            }

            return g

        except Exception as e:
            print(f"Graph creation failed: {str(e)}")
            # 异常时返回单节点空图，确保设备和维度一致
            g = dgl.graph(([0], [0]), num_nodes=1, device=self.device)
            g.ndata['feat'] = torch.randn(1, 130, device=self.device)
            g.edata['feat'] = torch.zeros(1, 7, device=self.device)
            g.metadata = {
                'session_start': 0.0,
                'session_end': 0.0,
                'primary_src_ip': '0.0.0.0'
            }
            return g



    # 修改_extract_graph_features方法
    def _extract_graph_features(self, g):

        """兼容的图特征提取方法"""
        try:
            # 验证设备一致性
            assert g.device == self.device, f"图设备{g.device}与模型设备{self.device}不匹配"

            # 验证特征维度
            assert g.ndata['feat'].shape[1] == 130, f"特征维度错误，实际维度: {g.ndata['feat'].shape}"
            # 计算度中心性
            degrees = g.in_degrees().float().unsqueeze(1)

            # 手动实现简单PageRank
            num_nodes = g.num_nodes()
            if num_nodes == 0:
                return torch.zeros(1, 130)  # 返回默认特征

            # 初始化PageRank值
            pr_scores = torch.ones(num_nodes, device=g.device) / num_nodes

            # 简单迭代计算（3次迭代）
            for _ in range(3):
                g.ndata['pr'] = pr_scores
                g.update_all(fn.copy_u('pr', 'm'),
                             fn.sum('m', 'pr_sum'))
                pr_scores = g.ndata['pr_sum'] * 0.85 + 0.15 / num_nodes

            pagerank = pr_scores.unsqueeze(1)

            # 拼接特征（确保维度一致）
            base_feat = g.ndata['feat'][:, :128]  # 取前128维原始特征
            return torch.cat([
                degrees.to(g.device),
                pagerank.to(g.device),
                base_feat.to(g.device)
            ], dim=1)
        except Exception as e:
            print(f"Feature extraction error: {str(e)}")
            return torch.randn(g.num_nodes(), 130)  # 返回随机特征

    def train(self, train_loader, val_loader, epochs=10):
        for epoch in range(epochs):
            self._train_epoch(train_loader)
            metrics = self.evaluate(val_loader)
            self.dynamic_adaptation(val_loader)
            print(f"Epoch {epoch + 1}/{epochs} | "
                  f"Loss: {metrics['loss']:.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | "
                  f"F1: {metrics['f1_macro']:.4f}")

            if len(self.feedback_queue) > 100:
                self._retrain_from_feedback()

    # def _train_epoch(self, dataloader):
    #     self.graph_model.train()
    #     self.temporal_model.train()
    #     self.fusion_net.train()
    #
    #     running_loss = 0.0
    #     total_batches = len(dataloader)
    #
    #     # tqdm包装dataloader，显示进度条
    #     for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training", unit="batch")):
    #         graph_dicts, temporal_data, tabular_data, labels, context = batch
    #
    #         if not graph_dicts or temporal_data is None:
    #             continue
    #
    #         try:
    #             temporal_data = temporal_data.to(self.device)
    #             print(f"Temporal Data Shape: {temporal_data.shape}")
    #             tabular_data = tabular_data.to(self.device)
    #             labels = labels.to(self.device)
    #             context = context.to(self.device)
    #
    #             # 检查输入数据
    #             if torch.isnan(temporal_data).any() or torch.isinf(temporal_data).any():
    #                 print("Temporal data contains NaN or infinite values!")
    #                 continue
    #
    #             batch_graphs = [self._create_dgl_graph(g_dict) for g_dict in graph_dicts]
    #             batched_g = dgl.batch(batch_graphs)
    #             graph_feat = self._extract_graph_features(batched_g)
    #
    #             with autocast():
    #                 graph_out = self.graph_model(batched_g, graph_feat)
    #                 graphs = dgl.unbatch(batched_g)
    #                 node_counts = [g.num_nodes() for g in graphs]
    #                 graph_outputs = torch.split(graph_out, node_counts, dim=0)
    #
    #                 graph_representations = []
    #                 for g_out in graph_outputs:
    #                     if g_out.shape[0] == 0:
    #                         rep = torch.zeros(1, self.num_classes, device=g_out.device)
    #                     else:
    #                         rep = g_out.mean(dim=0, keepdim=True)
    #                     graph_representations.append(rep)
    #                 graph_representations = torch.cat(graph_representations, dim=0)
    #
    #                 temporal_out = self.temporal_model(temporal_data)
    #
    #                 tabular_np = self._prepare_tabular_data(tabular_data)
    #                 labels_np = labels.cpu().numpy().astype(np.int32)
    #
    #                 # with xgb.config_context(device=self.tabular_model.device):
    #                 #     if not self.tabular_model_trained:
    #                 #         self.tabular_model.fit(
    #                 #             tabular_np,
    #                 #             labels_np,
    #                 #             eval_set=[(tabular_np, labels_np)],
    #                 #             verbose=False
    #                 #         )
    #                 #         self.tabular_model_trained = True
    #                 #     else:
    #                 #         pass # 免这里分批fit，改为跳过或用完整数据重新训练
    #                 #         # # 增量训练时，确保传入完整类别信息，或者避免分批训练XGBoost
    #                 #         # self.tabular_model.fit(
    #                 #         #     tabular_np,
    #                 #         #     labels_np,
    #                 #         #     xgb_model=self.tabular_model.get_booster(),
    #                 #         #     eval_set=[(tabular_np, labels_np)],
    #                 #         #     verbose=False
    #                 #         # )
    #                 #
    #                 #     tabular_proba = self.tabular_model.predict_proba(tabular_np)
    #                 #
    #                 #     # 确保概率矩阵维度正确
    #                 #     # if tabular_proba.shape[1] < self.num_classes:
    #                 #     #     # 填充缺失类别概率为0
    #                 #     #     padded_proba = np.zeros((tabular_proba.shape[0], self.num_classes))
    #                 #     #     padded_proba[:, :tabular_proba.shape[1]] = tabular_proba
    #                 #     #     tabular_proba = padded_proba
    #
    #                 # 这里不再调用fit，只调用predict_proba
    #                 tabular_proba = self.tabular_model.predict_proba(tabular_np)
    #
    #                 tabular_out = torch.FloatTensor(tabular_proba).to(self.device)
    #
    #                 fusion_out = self.fusion_net(
    #                     graph_representations,
    #                     temporal_out,
    #                     tabular_out,
    #                     context
    #                 )
    #
    #                 # print(f"Graph Output: {graph_out}")
    #                 # print(f"Temporal Output: {temporal_out}")
    #                 # print(f"Tabular Output: {tabular_out}")
    #                 # print(f"Fusion Output: {fusion_out}")
    #
    #                 loss = self.loss_fn(fusion_out, labels)
    #
    #             self.optimizer.zero_grad()
    #             self.scaler.scale(loss).backward()
    #
    #             # 对每个模型的参数应用梯度裁剪
    #             torch.nn.utils.clip_grad_norm_(self.graph_model.parameters(), max_norm=1.0)
    #             torch.nn.utils.clip_grad_norm_(self.temporal_model.parameters(), max_norm=1.0)
    #             torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), max_norm=1.0)
    #
    #             self.scaler.step(self.optimizer)
    #             self.scaler.update()
    #
    #             running_loss += loss.item()
    #
    #             # 每10个batch打印一次平均loss
    #             if (batch_idx + 1) % 10 == 0:
    #                 avg_loss = running_loss / 10
    #                 tqdm.write(f" Batch {batch_idx + 1}/{total_batches}, Avg Loss: {avg_loss:.4f}")
    #                 running_loss = 0.0
    #
    #             # 记录反馈
    #             if random.random() < 0.3 and batch_idx % 10 == 0:
    #                 self.feedback_queue.append((
    #                     graph_dicts,
    #                     temporal_data.cpu(),
    #                     tabular_data.cpu(),
    #                     labels.cpu(),
    #                     context.cpu()
    #                 ))
    #
    #         except Exception as e:
    #             tqdm.write(f"Training error at batch {batch_idx}: {str(e)}")
    #             continue

    def _train_epoch(self, dataloader):
        self.graph_model.train()
        self.temporal_model.train()
        self.fusion_net.train()

        running_loss = 0.0
        total_batches = len(dataloader)

        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training", unit="batch")):
            graph_dicts, temporal_data, tabular_data, labels, context = batch

            if not graph_dicts or temporal_data is None:
                continue

            try:
                temporal_data = temporal_data.to(self.device)
                tabular_data = tabular_data.to(self.device)
                labels = labels.to(self.device)
                context = context.to(self.device)

                # 检查输入数据
                if torch.isnan(temporal_data).any() or torch.isinf(temporal_data).any():
                    print("Temporal data contains NaN or infinite values!")
                    continue
                if torch.isnan(tabular_data).any() or torch.isinf(tabular_data).any():
                    print("Tabular data contains NaN or infinite values!")
                    continue
                if torch.isnan(context).any() or torch.isinf(context).any():
                    print("Context data contains NaN or infinite values!")
                    continue

                batch_graphs = [self._create_dgl_graph(g_dict) for g_dict in graph_dicts]
                if any(g is None for g in batch_graphs):
                    print("One or more graphs are None!")
                    continue

                batched_g = dgl.batch(batch_graphs)
                graph_feat = self._extract_graph_features(batched_g)

                with autocast():
                    graph_out = self.graph_model(batched_g, graph_feat)
                    print(f"Graph Output: {graph_out}")

                    graphs = dgl.unbatch(batched_g)
                    node_counts = [g.num_nodes() for g in graphs]
                    graph_outputs = torch.split(graph_out, node_counts, dim=0)

                    graph_representations = []
                    for g_out in graph_outputs:
                        if g_out.shape[0] == 0:
                            rep = torch.zeros(1, self.num_classes, device=g_out.device)
                        else:
                            rep = g_out.mean(dim=0, keepdim=True)
                        graph_representations.append(rep)
                    graph_representations = torch.cat(graph_representations, dim=0)

                    print(f"Graph Representations: {graph_representations}")

                    temporal_out = self.temporal_model(temporal_data)
                    print(f"Temporal Output: {temporal_out}")

                    tabular_np = self._prepare_tabular_data(tabular_data)
                    labels_np = labels.cpu().numpy().astype(np.int32)

                    tabular_proba = self.tabular_model.predict_proba(tabular_np)
                    print(f"Tabular Probabilities: {tabular_proba}")

                    tabular_out = torch.FloatTensor(tabular_proba).to(self.device)
                    print(f"Tabular Output: {tabular_out}")

                    fusion_out = self.fusion_net(
                        graph_representations,
                        temporal_out,
                        tabular_out,
                        context
                    )
                    print(f"Fusion Output: {fusion_out}")

                    loss = self.loss_fn(fusion_out, labels)
                    if torch.isnan(loss).any() or torch.isinf(loss).any():
                        print("Loss contains NaN or infinite values!")

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()

                # 对每个模型的参数应用梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.graph_model.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(self.temporal_model.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), max_norm=1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                running_loss += loss.item()

                if (batch_idx + 1) % 10 == 0:
                    avg_loss = running_loss / 10
                    tqdm.write(f" Batch {batch_idx + 1}/{total_batches}, Avg Loss: {avg_loss:.4f}")
                    running_loss = 0.0

            except Exception as e:
                tqdm.write(f"Training error at batch {batch_idx}: {str(e)}")
                continue

    def validate(self, val_loader):
        self.graph_model.eval()
        self.temporal_model.eval()
        self.fusion_net.eval()

        total_loss = 0
        all_preds = []
        all_labels = []
        valid_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                graph_dicts, temporal_data, tabular_data, labels, context = batch

                if not graph_dicts or temporal_data is None:
                    continue

                try:
                    # 转移到设备
                    temporal_data = temporal_data.to(self.device)
                    tabular_data = tabular_data.to(self.device)
                    labels = labels.to(self.device)
                    context = context.to(self.device)

                    if not self.tabular_model_trained:
                        print("Tabular model not trained yet, skipping batch")
                        continue

                    batch_graphs = [self._create_dgl_graph(g_dict) for g_dict in graph_dicts]
                    batched_g = dgl.batch(batch_graphs)

                    graph_feat = self._extract_graph_features(batched_g)
                    if graph_feat.shape[0] == 0:
                        continue

                    graph_out = self.graph_model(batched_g, graph_feat)

                    graphs = dgl.unbatch(batched_g)
                    node_counts = [g.num_nodes() for g in graphs]
                    graph_outputs = torch.split(graph_out, node_counts, dim=0)

                    graph_representations = []
                    for g_out in graph_outputs:
                        if g_out.shape[0] > 0:
                            rep = g_out.mean(dim=0, keepdim=True)
                        else:
                            rep = torch.zeros(1, self.num_classes)
                        graph_representations.append(rep)

                    if not graph_representations:
                        continue

                    graph_representations = torch.cat(graph_representations, dim=0)

                    temporal_out = self.temporal_model(temporal_data.to(self.device))

                    tabular_np = self._prepare_tabular_data(tabular_data)
                    if tabular_np.ndim > 2:
                        tabular_np = tabular_np.reshape(tabular_np.shape[0], -1)

                    with xgb.config_context(device=self.tabular_model.device):
                        tabular_proba = self.tabular_model.predict_proba(tabular_np)

                        # 确保概率矩阵维度正确
                        # if tabular_proba.shape[1] < self.num_classes:
                        #     # 填充缺失类别概率为0
                        #     padded_proba = np.zeros((tabular_proba.shape[0], self.num_classes))
                        #     padded_proba[:, :tabular_proba.shape[1]] = tabular_proba
                        #     tabular_proba = padded_proba

                    tabular_out = torch.FloatTensor(tabular_proba).to(self.device)

                    context_tensor = context.to(self.device)

                    fusion_out = self.fusion_net(
                        graph_representations,
                        temporal_out,
                        tabular_out,
                        context_tensor
                    )

                    target = labels.to(self.device)
                    loss = self.loss_fn(fusion_out, target)
                    total_loss += loss.item()
                    valid_batches += 1

                    _, preds = torch.max(fusion_out, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

                except Exception as e:
                    print(f"Validation error at batch {batch_idx}: {str(e)}")
                    continue

        if valid_batches == 0:
            return {'loss': 0, 'accuracy': 0, 'f1_macro': 0}

        accuracy = accuracy_score(all_labels, all_preds) if all_preds else 0
        f1 = f1_score(all_labels, all_preds, average='macro') if all_preds else 0
        avg_loss = total_loss / valid_batches

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'f1_macro': f1
        }

    def evaluate(self, dataloader):
        self.graph_model.eval()
        self.temporal_model.eval()
        self.fusion_net.eval()

        total_loss = 0
        all_preds = []
        all_labels = []
        valid_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                graph_dicts, temporal_data, tabular_data, labels, context = batch
                if not graph_dicts or temporal_data is None:
                    continue

                try:
                    # 转移到设备
                    temporal_data = temporal_data.to(self.device)
                    tabular_data = tabular_data.to(self.device)
                    labels = labels.to(self.device)
                    context = context.to(self.device)

                    if not self.tabular_model_trained:
                        continue

                    batch_graphs = [self._create_dgl_graph(g_dict) for g_dict in graph_dicts]
                    batched_g = dgl.batch(batch_graphs)
                    graph_feat = self._extract_graph_features(batched_g)
                    if graph_feat.shape[0] == 0:
                        continue

                    graph_out = self.graph_model(batched_g, graph_feat)
                    graphs = dgl.unbatch(batched_g)
                    node_counts = [g.num_nodes() for g in graphs]
                    graph_outputs = torch.split(graph_out, node_counts, dim=0)

                    graph_representations = []
                    for g_out in graph_outputs:
                        if g_out.shape[0] > 0:
                            rep = g_out.mean(dim=0, keepdim=True)
                        else:
                            rep = torch.zeros(1, self.num_classes)
                        graph_representations.append(rep)

                    if not graph_representations:
                        continue

                    graph_representations = torch.cat(graph_representations, dim=0)
                    temporal_out = self.temporal_model(temporal_data.to(self.device))

                    tabular_np = self._prepare_tabular_data(tabular_data)
                    if tabular_np.ndim > 2:
                        tabular_np = tabular_np.reshape(tabular_np.shape[0], -1)

                    with xgb.config_context(device=self.tabular_model.device):
                        tabular_proba = self.tabular_model.predict_proba(tabular_np)

                        # 确保概率矩阵维度正确
                        # if tabular_proba.shape[1] < self.num_classes:
                        #     # 填充缺失类别概率为0
                        #     padded_proba = np.zeros((tabular_proba.shape[0], self.num_classes))
                        #     padded_proba[:, :tabular_proba.shape[1]] = tabular_proba
                        #     tabular_proba = padded_proba

                    tabular_out = torch.FloatTensor(tabular_proba).to(self.device)
                    context_tensor = context.to(self.device)

                    fusion_out = self.fusion_net(graph_representations, temporal_out, tabular_out, context_tensor)
                    target = labels.to(self.device)
                    loss = self.loss_fn(fusion_out, target)
                    total_loss += loss.item()
                    valid_batches += 1

                    _, preds = torch.max(fusion_out, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

                except Exception as e:
                    print(f"Evaluation error at batch {batch_idx}: {str(e)}")
                    continue

        if valid_batches == 0:
            return {'loss': 0, 'accuracy': 0, 'f1_macro': 0}

        accuracy = accuracy_score(all_labels, all_preds) if all_preds else 0
        f1 = f1_score(all_labels, all_preds, average='macro') if all_preds else 0
        avg_loss = total_loss / valid_batches

        return {'loss': avg_loss, 'accuracy': accuracy, 'f1_macro': f1}
    def dynamic_adaptation(self, val_loader, window_size=100):
        torch.cuda.synchronize()

        recent_perf = {'graph': [], 'temporal': [], 'tabular': []}

        with torch.no_grad():
            for batch in val_loader:
                graph_dicts, t_data, tab_data, labels, ctx = batch

                t_data = t_data.to(self.device)
                ctx = ctx.to(self.device)

                for i, g_data in enumerate(graph_dicts):
                    if not isinstance(g_data, dict):
                        print(f"Invalid graph data type: {type(g_data)}")
                        continue

                    g = self._create_dgl_graph(g_data)
                    g.ndata['feat'] = g.ndata['feat'].to(self.device)
                    g.edata['feat'] = g.edata['feat'].to(self.device)

                    graph_feat = self._extract_graph_features(g).to(self.device)
                    graph_pred = self.graph_model(g, graph_feat).argmax(1).cpu()

                    # 取众数作为图预测标签
                    graph_pred_np = graph_pred.numpy()
                    if len(graph_pred_np) > 1:
                        # 兼容不同版本scipy写法
                        mode_val = scipy.stats.mode(graph_pred_np).mode
                        graph_pred_label = mode_val.item() if np.ndim(mode_val) == 0 else mode_val[0]
                    else:
                        graph_pred_label = graph_pred_np[0]

                    temporal_pred = self.temporal_model(t_data[i].unsqueeze(0).to(self.device)).argmax(1).cpu().item()

                    if not self.tabular_model_trained:
                        tabular_pred_label = 0  # 默认类别
                    else:
                        tabular_pred_label = self.tabular_model.predict(tab_data[i].unsqueeze(0).cpu().numpy())[0]

                    label = labels[i].cpu().item()

                    recent_perf['graph'].append(f1_score([label], [graph_pred_label], average='macro'))
                    recent_perf['temporal'].append(f1_score([label], [temporal_pred], average='macro'))
                    recent_perf['tabular'].append(f1_score([label], [tabular_pred_label], average='macro'))

        for model in recent_perf:
            scores = recent_perf[model][-window_size:]
            self.trust_scores[model] = np.mean(scores) if scores else 1.0

        total = sum(self.trust_scores.values())
        self.fusion_weights = {k: v / total for k, v in self.trust_scores.items()}

        self._adjust_learning_rates()

    def _adjust_learning_rates(self):
        """根据信任分数调整学习率"""
        base_lrs = [1e-3, 1e-5, 5e-4]
        for i, (param_group, model_type) in enumerate(
                zip(self.optimizer.param_groups, ['graph', 'temporal', 'fusion'])):
            param_group['lr'] = base_lrs[i] * self.trust_scores.get(model_type, 1.0)

    def _retrain_from_feedback(self):
        """从反馈队列增量训练（完整实现）"""
        batch_size = 32
        samples = random.sample(self.feedback_queue, min(batch_size, len(self.feedback_queue)))

        # 重组批数据
        graph_data = [s[0] for s in samples]
        temporal_data = torch.stack([s[1] for s in samples])
        tabular_data = torch.stack([s[2] for s in samples])
        labels = torch.stack([s[3] for s in samples])
        context = torch.stack([s[4] for s in samples])

        # 训练步骤
        self.optimizer.zero_grad()

        # 前向传播
        g = dgl.batch([self._create_dgl_graph(g) for g in graph_data])
        graph_feat = self._extract_graph_features(g)
        graph_out = self.graph_model(g, graph_feat)

        temporal_out = self.temporal_model(temporal_data.to(self.device))
        tabular_out = torch.FloatTensor(
            self.tabular_model.predict_proba(tabular_data.cpu().numpy())
        ).to(self.device)

        fusion_out = self.fusion_net(
            graph_out,
            temporal_out,
            tabular_out,
            context.to(self.device))

        # 计算损失
        loss = self.loss_fn(fusion_out, labels.to(self.device))

        # 反向传播
        loss.backward()
        self.optimizer.step()




class ContextProcessor:
    """上下文特征处理器（修复版）"""

    def __init__(self):
        self.role_mapping = {'sensor': 0, 'actuator': 1, 'gateway': 2}
        self.time_bins = {
            'night': (0, 6),
            'morning': (6, 12),
            'afternoon': (12, 18),
            'evening': (18, 24)
        }

    def extract(self, graph_data):
        """从图数据提取上下文特征"""
        features = []
        for session_id, graph in graph_data.items():
            # 获取第一个节点作为源IP（根据实际需求调整）
            if graph['nodes']:
                src_ip = graph['nodes'][0]  # 假设第一个节点是源IP
            else:
                src_ip = "0.0.0.0"  # 默认值

            # 获取时间戳（需要原始数据中的时间信息）
            # 这里需要从原始数据获取时间，建议在预处理阶段保存时间信息
            # 示例逻辑：取第一个边的时间戳（需要调整实现）
            first_edge = next(iter(graph['edges'].values()), None)
            timestamp = first_edge.get('timestamp', 0) if first_edge else 0

            # 设备角色
            role = self._get_device_role(src_ip)

            # 时间段（假设timestamp为unix时间戳）
            hour = pd.to_datetime(timestamp, unit='s').hour if timestamp else 0
            time_slot = self._get_time_slot(hour)

            # 协议熵（从边特征计算）
            protocols = []
            for edge in graph['edges'].values():
                protocols.extend(edge.get('protocols', []))
            proto_counts = pd.Series(protocols).value_counts()
            proto_entropy = self._calculate_entropy(proto_counts)

            # 风险等级（示例逻辑）
            unique_ports = len({dst for (src, dst) in graph['edges'].keys()})
            risk_level = 1 if unique_ports > 3 else 0

            features.append([role, time_slot, proto_entropy, risk_level, hour])

        return torch.FloatTensor(features)

    def _get_device_role(self, ip):
        # 示例逻辑：根据IP最后一段判断
        last_octet = int(ip.split('.')[-1])
        if last_octet < 50:
            return self.role_mapping['sensor']
        elif last_octet < 100:
            return self.role_mapping['actuator']
        else:
            return self.role_mapping['gateway']

    def _get_time_slot(self, hour):
        for i, (name, (start, end)) in enumerate(self.time_bins.items()):
            if start <= hour < end:
                return i
        return 0

    def _calculate_entropy(self, counts):
        probs = counts / counts.sum()
        return -np.sum(probs * np.log2(probs + 1e-9))


class ResponseMapper:
    """入侵响应映射（完整实现）"""

    def __init__(self):
        self.policy = {
            'low_risk': {
                'alert_threshold': 0.7,
                'block_threshold': 0.9
            },
            'high_risk': {
                'alert_threshold': 0.5,
                'block_threshold': 0.7
            }
        }

    def map_action(self, pred_class, confidence, context):
        risk_level = 'high_risk' if context['risk_level'] > 0 else 'low_risk'
        thresholds = self.policy[risk_level]

        if confidence < thresholds['alert_threshold']:
            return 'log'
        elif confidence < thresholds['block_threshold']:
            return 'alert'
        else:
            return 'block' if risk_level == 'high_risk' else 'throttle'


    # 自定义collate_fn处理图数据
def collate_fn(batch):
    filtered = [item for item in batch if all([x is not None for x in item])]
    if not filtered:
        return [], torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([])

    graph_dicts = [item[0] for item in filtered]
    temporal = torch.stack([item[1] for item in filtered])
    tabular = torch.stack([item[2] for item in filtered])
    labels = torch.stack([item[3] for item in filtered])
    context = torch.stack([item[4] for item in filtered])

    # 确保返回的批次大小一致
    if len(graph_dicts) < config['batch_size']:
        padding_size = config['batch_size'] - len(graph_dicts)
        # 填充缺失的样本
        graph_dicts += [None] * padding_size
        temporal = torch.cat([temporal, torch.zeros(padding_size, temporal.size(1), temporal.size(2))])
        tabular = torch.cat([tabular, torch.zeros(padding_size, tabular.size(1))])
        labels = torch.cat([labels, torch.zeros(padding_size, dtype=torch.long)])
        context = torch.cat([context, torch.zeros(padding_size, context.size(1))])

    return graph_dicts, temporal, tabular, labels, context




if __name__ == "__main__":
    mp.set_start_method('forkserver', force=True)
    set_seed(30076)

    # 超参数配置 ==============================================================
    config = {
        # 设备设置
        'device': 'cuda:0' if torch.cuda.is_available() else 'cpu',
        'num_classes': 10,

        # 图模型参数
        'graph_in_feats': 130,
        'graph_hidden_size': 128,

        # 时序模型参数
        'temporal_input_size': 8,
        'temporal_hidden_size': 64,
        'temporal_num_layers': 6,

        # 融合网络参数
        'fusion_context_dim': 5,
        'fusion_hidden_dim': 256,

        # XGBoost参数
        'xgb_params': {
            'n_estimators': 500,  # 可以覆盖默认值
            'max_depth': 7,
            'learning_rate': 0.1
        },

        # 优化参数
        'optimizer_lrs': [1e-4, 1e-4, 3e-4],  # graph, temporal, fusion
        # 'optimizer_lrs': [1e-3, 1e-3, 3e-3],  # graph, temporal, fusion   测试精度96.79
        'dynamo_feedback_maxlen': 1500,
        'dynamo_window_size': 100,

        # 训练参数
        'batch_size': 64,
        'epochs': 2,
        'train_val_test_split': [0.8, 0.1, 0.1]

    }

    # 加载数据
    graph_data = pickle.load(open('processed_data_2000/graph_data.pkl', 'rb'))
    temporal_data = pickle.load(open('processed_data_2000/timeseries_data.pkl', 'rb'))
    tabular_data = pickle.load(open('processed_data_2000/tabular_data.pkl', 'rb'))
    labels = pickle.load(open('processed_data_2000/labels.pkl', 'rb'))

    graph_list = list(graph_data.values())
    temporal_tensor = torch.stack([torch.FloatTensor(x) for x in temporal_data.values()])
    tabular_tensor = torch.stack([torch.FloatTensor(x) for x in tabular_data.values()])
    labels_tensor = torch.LongTensor(list(labels.values()))

    context_processor = ContextProcessor()
    context_features = context_processor.extract(graph_data)

    dataset = []
    for g, t, tab, l, ctx in tqdm(zip(graph_list, temporal_tensor, tabular_tensor, labels_tensor, context_features),
                                  total=len(graph_list),
                                  desc="Constructing dataset"):
        dataset.append((g, t, tab, l, ctx))

    # 替换原来的随机划分代码
    from sklearn.model_selection import StratifiedShuffleSplit

    # 提取标签用于分层
    labels_list = [item[3].item() for item in dataset]

    # 首次划分：训练集+临时集（80%），测试集（20%）
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_temp_indices, test_indices = next(sss.split(np.zeros(len(labels_list)), labels_list))

    # 二次划分：训练集（80%），验证集（20%）
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)  # 0.25*0.8=0.2
    train_indices, val_indices = next(sss2.split(np.zeros(len(train_temp_indices)),
                                                 [labels_list[i] for i in train_temp_indices]))

    # 创建Subset
    train_dataset = torch.utils.data.Subset(dataset, train_temp_indices[train_indices])
    val_dataset = torch.utils.data.Subset(dataset, train_temp_indices[val_indices])
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers= 0,
        pin_memory=True

    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers = 0,
        pin_memory = True
    )
    test_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers = 0,
        pin_memory = True
    )


    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    num_classes = len(set(labels.values()))

    # 准备全部训练数据的tabular特征和标签（numpy格式）
    all_train_tabular = torch.stack([dataset[i][2] for i in train_temp_indices[train_indices]]).numpy()
    all_train_labels = np.array([dataset[i][3].item() for i in train_temp_indices[train_indices]])

    # 模型初始化
    griot = GRIOTFENCE(
        device=config['device'],
        num_classes=config['num_classes'],
        graph_in_feats=config['graph_in_feats'],
        graph_hidden_size=config['graph_hidden_size'],
        temporal_input_size=config['temporal_input_size'],
        temporal_hidden_size=config['temporal_hidden_size'],
        temporal_num_layers=config['temporal_num_layers'],
        fusion_context_dim=config['fusion_context_dim'],
        fusion_hidden_dim=config['fusion_hidden_dim'],
        xgb_params=config['xgb_params'],
        dynamo_feedback_maxlen=config['dynamo_feedback_maxlen'],
        dynamo_window_size=config['dynamo_window_size'],
        optimizer_lrs=config['optimizer_lrs']
    )


    # 用全部训练数据训练XGBoost模型（只调用一次）
    print("Training XGBoost model on full training data...")
    griot.tabular_model.fit(all_train_tabular, all_train_labels)
    griot.tabular_model_trained = True

    # 训练PyTorch模型
    print("Training model")
    griot.train(train_loader, val_loader, epochs=config['epochs'])

    # 测试评估
    test_metrics = griot.evaluate(test_loader)
    print(f"Test set results - Loss: {test_metrics['loss']:.4f}, Accuracy: {test_metrics['accuracy']:.4f}, F1 Macro: {test_metrics['f1_macro']:.4f}")

    # 保存模型
    torch.save({
        'graph_model': griot.graph_model.state_dict(),
        'temporal_model': griot.temporal_model.state_dict(),
        'fusion_net': griot.fusion_net.state_dict(),
        'tabular_model': griot.tabular_model
    }, 'griot_fence_model.pth')




