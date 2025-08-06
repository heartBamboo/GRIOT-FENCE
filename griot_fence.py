import torch
import torch.nn as nn
import dgl
import dgl.function as fn
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
from collections import deque
import random
import scipy.stats
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from models import GraphClassifierNoEmb, TemporalClassifierNoEmb, FusionNetNoEmb
from dataset_utils import ContextProcessor


class GRIOTFENCE:
    def __init__(self,
                 device='cuda',
                 num_classes=10,
                 graph_in_feats=153,
                 graph_hidden_size=128,
                 temporal_input_size=8,
                 temporal_hidden_size=64,
                 temporal_num_layers=2,
                 fusion_context_dim=5,
                 fusion_hidden_dim=128,
                 xgb_params=None,
                 dynamo_feedback_maxlen=1000,
                 dynamo_window_size=100,
                 optimizer_lrs=None):
        self.device = torch.device(device)
        self.num_classes = num_classes

        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index if self.device.index is not None else 0)

        self.graph_model = GraphClassifierNoEmb(
            in_feats=graph_in_feats,
            hidden_size=graph_hidden_size,
            num_classes=num_classes
        ).to(self.device)

        self.temporal_model = TemporalClassifierNoEmb(
            input_size=temporal_input_size,
            hidden_size=temporal_hidden_size,
            num_classes=num_classes,
            num_layers=temporal_num_layers
        ).to(self.device)

        self.fusion_net = FusionNetNoEmb(
            num_classes=num_classes,
            context_dim=fusion_context_dim,
            hidden_dim=fusion_hidden_dim
        ).to(self.device)

        default_xgb_params = {
            'objective': 'multi:softmax',
            'num_class': num_classes,
            'n_estimators': 200,
            'max_depth': 7,
            'learning_rate': 0.03,
            'tree_method': 'hist',
            'enable_categorical': False,
            'predictor': 'gpu_predictor' if self.device.type == 'cuda' else 'cpu_predictor',
            'verbosity': 0
        }
        if xgb_params:
            default_xgb_params.update(xgb_params)
        self.tabular_model = xgb.XGBClassifier(**default_xgb_params)
        self.tabular_model_trained = False

        default_lrs = [1e-3, 1e-4, 5e-4]
        if optimizer_lrs and len(optimizer_lrs) == 3:
            default_lrs = optimizer_lrs
        self.optimizer = torch.optim.AdamW([
            {'params': self.graph_model.parameters(), 'lr': default_lrs[0]},
            {'params': self.temporal_model.parameters(), 'lr': default_lrs[1]},
            {'params': self.fusion_net.parameters(), 'lr': default_lrs[2]}
        ])

        self.loss_fn = nn.CrossEntropyLoss()

        self.trust_scores = {'graph': 1.0, 'temporal': 1.0, 'tabular': 1.0}
        self.feedback_queue = deque(maxlen=dynamo_feedback_maxlen)
        self.dynamo_window_size = dynamo_window_size

        self.context_processor = ContextProcessor()

        self.scaler = GradScaler()

        self.val_losses = []
        self.val_accuracies = []

    def _get_xgboost_device(self):
        """将PyTorch设备映射到XGBoost设备字符串"""
        if self.device.type != 'cuda':
            return 'cpu'

        if self.device.index is None:
            return 'cuda'
        return f'cuda:{self.device.index}'

    def _prepare_tabular_data(self, tabular_tensor):
        tabular_np = tabular_tensor.cpu().numpy()
        tabular_np = np.ascontiguousarray(tabular_np.reshape(tabular_np.shape[0], -1), dtype=np.float32)
        return tabular_np

    def _create_empty_graph(self):
        g = dgl.graph(([0], [0]), num_nodes=1, device=self.device)
        g.ndata['feat'] = torch.randn(1, 153, device=self.device)
        g.edata['feat'] = torch.zeros(g.num_edges(), 7, device=self.device)
        return g

    def _create_dgl_graph(self, graph_dict, node_features=None):
        try:
            if not isinstance(graph_dict, dict):
                return self._create_empty_graph()

            metadata = graph_dict.get('metadata', {})
            nodes = graph_dict.get('nodes', [])
            edges = graph_dict.get('edges', {})

            valid_nodes = [str(n) for n in nodes if isinstance(n, (str, int))]
            node_map = {ip: idx for idx, ip in enumerate(valid_nodes)}
            num_nodes = len(valid_nodes)

            src_nodes, dst_nodes, edge_features = [], [], []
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

            if num_nodes == 0:
                return self._create_empty_graph()

            if len(src_nodes) == 0:
                src_nodes = [0]
                dst_nodes = [0]
                edge_features = [[0.0] * 7]

            g = dgl.graph((src_nodes, dst_nodes), num_nodes=num_nodes, device=self.device)

            if node_features is not None:
                feat_list = []
                for node in valid_nodes:
                    if node in node_features:
                        feat_list.append(node_features[node])
                    else:
                        feat_list.append(np.zeros(len(next(iter(node_features.values()))), dtype=np.float32))
                feat_tensor = torch.tensor(np.stack(feat_list), device=self.device)
                g.ndata['feat'] = feat_tensor
            else:
                g.ndata['feat'] = torch.randn(num_nodes, 153, device=self.device)

            if edge_features:
                g.edata['feat'] = torch.FloatTensor(edge_features).to(self.device)
            else:
                g.edata['feat'] = torch.zeros(g.num_edges(), 7, device=self.device)

            g.metadata = {
                'session_start': float(metadata.get('session_start', 0)),
                'session_end': float(metadata.get('session_end', 0)),
                'primary_src_ip': str(metadata.get('primary_src_ip', '0.0.0.0'))
            }
            return g
        except Exception as e:
            print(f"Graph creation failed: {str(e)}")
            return self._create_empty_graph()



    # 修改_extract_graph_features方法
    def _extract_graph_features(self, g):
        try:
            assert g.device == self.device
            assert g.ndata['feat'].shape[1] == 153
            degrees = g.in_degrees().float().unsqueeze(1)
            num_nodes = g.num_nodes()
            if num_nodes == 0:
                return torch.zeros(1, 153, device=self.device)

            pr_scores = torch.ones(num_nodes, device=g.device) / num_nodes
            for _ in range(3):
                g.ndata['pr'] = pr_scores
                g.update_all(fn.copy_u('pr', 'm'), fn.sum('m', 'pr_sum'))
                pr_scores = g.ndata['pr_sum'] * 0.85 + 0.15 / num_nodes
            pagerank = pr_scores.unsqueeze(1)

            base_feat = g.ndata['feat'][:, :151]

            features = torch.cat([degrees, pagerank, base_feat], dim=1)

            # 批内标准化，防止数值过大
            # mean = features.mean(dim=0, keepdim=True)
            # std = features.std(dim=0, keepdim=True) + 1e-6
            # features = (features - mean) / std

            return features

        except Exception as e:
            print(f"Feature extraction error: {str(e)}")
            return torch.randn(g.num_nodes(), 153, device=self.device)

    def _process_batch(self, batch_data, is_training=True):
        graph_dicts, temporal_data, tabular_data, labels, context = batch_data

        # 统一批处理图创建逻辑
        batch_graphs = []
        for g_dict in graph_dicts:
            g = self._create_dgl_graph(g_dict, g_dict.get('node_features'))
            g.set_batch_num_nodes(torch.tensor([g.num_nodes()], device=self.device))
            batch_graphs.append(g)
        batched_g = dgl.batch(batch_graphs)

        # 统一特征提取
        graph_feat = self._extract_graph_features(batched_g)
        graph_out = self.graph_model(batched_g, graph_feat)

        # 统一维度验证
        assert graph_out.shape[0] == batched_g.batch_size, \
            f"图输出维度不匹配: 预期{batched_g.batch_size}，得到{graph_out.shape[0]}"

        return graph_out, temporal_data, tabular_data, labels, context
    

    def train(self, train_loader, val_loader, epochs=10):
        for epoch in range(epochs):
            self._train_epoch(train_loader)
            metrics = self.evaluate(val_loader)
            self.dynamic_adaptation(val_loader)
            print(f"Epoch {epoch + 1}/{epochs} | "
                  f"Loss: {metrics['loss']:.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | "
                  f"F1: {metrics['f1_macro']:.4f}")

            # 记录loss和accuracy
            self.val_losses.append(metrics['loss'])
            self.val_accuracies.append(metrics['accuracy'])

            if len(self.feedback_queue) > 100:
                self._retrain_from_feedback()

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
                # 数据转移到设备
                temporal_data = temporal_data.to(self.device)
                tabular_data = tabular_data.to(self.device)
                labels = labels.to(self.device)
                context = context.to(self.device)

                # 时序数据标准化
                temporal_mean = temporal_data.mean(dim=(0, 1), keepdim=True)
                temporal_std = temporal_data.std(dim=(0, 1), keepdim=True) + 1e-6
                temporal_data = (temporal_data - temporal_mean) / temporal_std

                # 创建批处理图（关键修复点）
                batch_graphs = []
                for g_dict in graph_dicts:
                    g = self._create_dgl_graph(g_dict, g_dict.get('node_features'))
                    # 确保每个子图设置批处理属性
                    g.set_batch_num_nodes(torch.tensor([g.num_nodes()], device=self.device))
                    g.set_batch_num_edges(torch.tensor([g.num_edges()], device=self.device))
                    batch_graphs.append(g)

                batched_g = dgl.batch(batch_graphs)

                # 提取图特征
                graph_feat = self._extract_graph_features(batched_g)

                # 调试信息
                print(f"\n[Debug] Batch {batch_idx}")
                print(f"- Num graphs: {len(batch_graphs)} (应为64)")
                print(f"- Batched graph nodes: {batched_g.num_nodes()} (应为128)")
                print(f"- Batched graph edges: {batched_g.num_edges()}")
                print(f"- Batch size: {batched_g.batch_size} (应为64)")
                print(f"- Nodes per graph: {batched_g.batch_num_nodes()} (应为64个2)")

                # 图模型前向传播
                graph_out = self.graph_model(batched_g, graph_feat)
                print(f"- Graph out shape: {graph_out.shape} (应为[64, 10])")

                # 如果维度仍然不对，强制修正
                if graph_out.shape[0] != batched_g.batch_size:
                    print("! 维度不匹配，强制修正")
                    graph_out = graph_out.expand(batched_g.batch_size, -1)

                # 其他模型前向
                temporal_out = self.temporal_model(temporal_data)

                # 表格数据处理
                tabular_np = self._prepare_tabular_data(tabular_data)
                if tabular_np.ndim == 1:
                    tabular_np = tabular_np.reshape(1, -1)
                tabular_proba = self.tabular_model.predict_proba(tabular_np)
                tabular_out = torch.FloatTensor(tabular_proba).to(self.device)

                # 融合网络
                fusion_out = self.fusion_net(
                    graph_out,  # 使用修正后的输出
                    temporal_out,
                    tabular_out,
                    context
                )

                # 计算损失
                loss = self.loss_fn(fusion_out, labels)

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"Warning: loss is nan or inf at batch {batch_idx}, skipping backward")
                    continue

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.graph_model.parameters()) +
                    list(self.temporal_model.parameters()) +
                    list(self.fusion_net.parameters()),
                    max_norm=1.0
                )
                self.optimizer.step()

                running_loss += loss.item()

                if (batch_idx + 1) % 10 == 0:
                    avg_loss = running_loss / 10
                    tqdm.write(f"Batch {batch_idx + 1}/{total_batches}, Avg Loss: {avg_loss:.4f}")
                    running_loss = 0.0

                # 添加反馈样本
                if random.random() < 0.3 and batch_idx % 10 == 0:
                    self.feedback_queue.append((
                        graph_dicts,
                        temporal_data.cpu(),
                        tabular_data.cpu(),
                        labels.cpu(),
                        context.cpu()
                    ))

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
                    temporal_data = temporal_data.to(self.device)
                    tabular_data = tabular_data.to(self.device)
                    labels = labels.to(self.device)
                    context = context.to(self.device)

                    if not self.tabular_model_trained:
                        print("Tabular model not trained yet, skipping batch")
                        continue

                    batch_graphs = [
                        self._create_dgl_graph(g_dict, node_features=g_dict.get('node_features'))
                        for g_dict in graph_dicts
                    ]
                    batched_g = dgl.batch(batch_graphs)

                    graph_feat = self._extract_graph_features(batched_g)
                    if graph_feat.shape[0] == 0:
                        continue

                    graph_out = self.graph_model(batched_g, graph_feat)

                    graph_representations = graph_out

                    temporal_out = self.temporal_model(temporal_data)

                    tabular_np = self._prepare_tabular_data(tabular_data)
                    if tabular_np.ndim > 2:
                        tabular_np = tabular_np.reshape(tabular_np.shape[0], -1)

                    with xgb.config_context(device=self.tabular_model.device):
                        tabular_proba = self.tabular_model.predict_proba(tabular_np)

                    tabular_out = torch.FloatTensor(tabular_proba).to(self.device)

                    fusion_out = self.fusion_net(
                        graph_representations,
                        temporal_out,
                        tabular_out,
                        context
                    )

                    loss = self.loss_fn(fusion_out, labels)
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

        return {'loss': avg_loss, 'accuracy': accuracy, 'f1_macro': f1}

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
                    temporal_data = temporal_data.to(self.device)
                    tabular_data = tabular_data.to(self.device)
                    labels = labels.to(self.device)
                    context = context.to(self.device)

                    if not self.tabular_model_trained:
                        print("Tabular model not trained yet, skipping batch")
                        continue

                    batch_graphs = [
                        self._create_dgl_graph(g_dict, node_features=g_dict.get('node_features'))
                        for g_dict in graph_dicts
                    ]
                    batched_g = dgl.batch(batch_graphs)

                    graph_feat = self._extract_graph_features(batched_g)
                    if graph_feat.shape[0] == 0:
                        continue

                    graph_out = self.graph_model(batched_g, graph_feat)

                    graph_representations = graph_out

                    temporal_out = self.temporal_model(temporal_data)

                    tabular_np = self._prepare_tabular_data(tabular_data)
                    if tabular_np.ndim > 2:
                        tabular_np = tabular_np.reshape(tabular_np.shape[0], -1)

                    with xgb.config_context(device=self.tabular_model.device):
                        tabular_proba = self.tabular_model.predict_proba(tabular_np)

                    tabular_out = torch.FloatTensor(tabular_proba).to(self.device)

                    fusion_out = self.fusion_net(
                        graph_representations,
                        temporal_out,
                        tabular_out,
                        context
                    )

                    loss = self.loss_fn(fusion_out, labels)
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

                    g = self._create_dgl_graph(g_data, node_features=g_data.get('node_features'))
                    g.ndata['feat'] = g.ndata['feat'].to(self.device)
                    g.edata['feat'] = g.edata['feat'].to(self.device)

                    graph_feat = self._extract_graph_features(g)
                    graph_pred = self.graph_model(g, graph_feat).argmax(1).cpu()

                    graph_pred_np = graph_pred.numpy()
                    if len(graph_pred_np) > 1:
                        mode_val = scipy.stats.mode(graph_pred_np).mode
                        graph_pred_label = mode_val.item() if np.ndim(mode_val) == 0 else mode_val[0]
                    else:
                        graph_pred_label = graph_pred_np[0]

                    temporal_pred = self.temporal_model(t_data[i].unsqueeze(0)).argmax(1).cpu().item()

                    if not self.tabular_model_trained:
                        tabular_pred_label = 0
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
        base_lrs = [1e-3, 1e-4, 5e-4]
        for i, (param_group, model_type) in enumerate(
                zip(self.optimizer.param_groups, ['graph', 'temporal', 'fusion'])):
            param_group['lr'] = base_lrs[i] * self.trust_scores.get(model_type, 1.0)

    def _retrain_from_feedback(self):
        batch_size = 32
        samples = random.sample(self.feedback_queue, min(batch_size, len(self.feedback_queue)))

        graph_data = [s[0] for s in samples]
        temporal_data = torch.stack([s[1] for s in samples])
        tabular_data = torch.stack([s[2] for s in samples])
        labels = torch.stack([s[3] for s in samples])
        context = torch.stack([s[4] for s in samples])

        self.optimizer.zero_grad()

        g = dgl.batch([
            self._create_dgl_graph(g, node_features=g.get('node_features'))
            for g in graph_data
        ])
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

        loss = self.loss_fn(fusion_out, labels.to(self.device))

        loss.backward()
        self.optimizer.step()