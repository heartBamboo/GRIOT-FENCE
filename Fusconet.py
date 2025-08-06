import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import config
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader # 新增导入
from torch.optim.lr_scheduler import ReduceLROnPlateau


class FUSCONET(nn.Module):
    def __init__(self, model_names, init_weights=None):
        """
        model_names: list of model branch names, e.g. ['graph', 'sequence', 'tabular']
        init_weights: dict of initial weights per model, e.g. {'graph':0.4, 'sequence':0.3, 'tabular':0.3}
        """
        super(FUSCONET, self).__init__()
        self.model_names = model_names
        if init_weights is None:
            w = 1.0 / len(model_names)
            self.weights = {m: w for m in model_names}
        else:
            self.weights = init_weights

    def adjust_weights_by_context(self, context):
        """
        context: dict with keys like 'device_role', 'risk_level', 'time_period'
        根据上下文调整权重示例：        - 高风险设备加大图模型权重
        - 低风险设备时序模型权重降低
        """
        # 复制当前权重
        w = self.weights.copy()

        role = context.get('device_role', 'unknown')
        risk = context.get('risk_level', 'low')
        time_period = context.get('time_period', 'normal')

        # 简单示例调整
        if risk == 'high':
            w['graph'] += 0.1
            w['sequence'] -= 0.05
            w['tabular'] -= 0.05
        elif risk == 'low':
            w['sequence'] += 0.05
            w['graph'] -= 0.05

        # 保证权重非负
        for k in w:
            w[k] = max(w[k], 0.0)

        # 归一化
        s = sum(w.values())
        for k in w:
            w[k] /= s

        self.weights = w

    def fuse(self, preds_proba, context=None, performance_weights=None):
        """
        preds_proba: dict of model_name -> np.array shape (num_samples, num_classes)
        context: dict or None, 用于调整权重
        返回：
            fused_preds: np.array shape (num_samples,), 最终预测标签
            fused_proba: np.array shape (num_samples, num_classes), 融合概率
            decision_info: list of dict，包含每条样本的决策路径信息
        """
        if context is not None:
            self.adjust_weights_by_context(context)
        if performance_weights is not None:
            # 结合性能权重和上下文权重，简单乘积归一化
            combined_weights = {}
            for m in self.model_names:
                combined_weights[m] = self.weights[m] * performance_weights.get(m, 1.0)
            s = sum(combined_weights.values())
            for m in combined_weights:
                combined_weights[m] /= s
            weights = combined_weights
        else:
            weights = self.weights

        model_names = self.model_names

        # 计算加权概率
        proba_sum = None
        for m in model_names:
            p = preds_proba[m]
            w = weights[m]
            if proba_sum is None:
                proba_sum = w * p
            else:
                proba_sum += w * p

        fused_proba = proba_sum
        fused_preds = np.argmax(fused_proba, axis=1)

        # 异常升级机制示例：检测不同模型预测不一致时，标记为“可疑未知行为”类别（假设最后一类）
        suspicious_class = fused_proba.shape[1] - 1
        decision_info = []
        for i in range(fused_preds.shape[0]):
            preds_i = [np.argmax(preds_proba[m][i]) for m in model_names]
            unique_preds = set(preds_i)
            info = {
                'model_preds': {m: preds_i[j] for j, m in enumerate(model_names)},
                'fused_pred': fused_preds[i],
                'fused_proba': fused_proba[i],
                'upgraded_to_suspicious': False
            }
            if len(unique_preds) > 1:
                # 多模型预测不一致，升级为可疑未知行为
                info['fused_pred'] = suspicious_class
                info['upgraded_to_suspicious'] = True
            decision_info.append(info)

        return fused_preds, fused_proba, decision_info

class MultiHeadModelAttentionFusion(nn.Module):
    def __init__(self, num_models, num_classes, input_dim, embed_dim=64, num_heads=4, dropout=0.1, context_dim=0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.num_models = num_models
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 输入投影
        self.input_proj = nn.Linear(num_classes, embed_dim)

        # 上下文投影（可选）
        if context_dim > 0:
            self.context_proj = nn.Linear(context_dim, embed_dim)
        else:
            self.context_proj = None

        # 多头自注意力层
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout,
                                               batch_first=True)

        # LayerNorm和残差连接
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # MLP层
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

        # 门控权重计算层（新增）
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )
        self.temperature = 2.0  # 可调节，越大越平滑

        # 融合后分类层
        self.fusion_to_output = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.BatchNorm1d(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, preds_proba, context=None):
        """
        preds_proba: (batch_size, num_models, num_classes)
        context: (batch_size, context_dim) or None
        """
        batch_size = preds_proba.size(0)

        # 输入投影
        x = self.input_proj(preds_proba)  # (batch_size, num_models, embed_dim)

        # 上下文加权
        if self.context_proj is not None and context is not None:
            context_emb = self.context_proj(context).unsqueeze(1)  # (batch_size, 1, embed_dim)
            x = x + context_emb

        # 多头自注意力
        attn_output, attn_weights = self.attention(x, x, x)  # attn_weights: (batch_size, num_heads, num_models, num_models)

        # 残差连接 + LayerNorm
        x_attn = self.norm1(x + attn_output)

        # MLP + 残差 + LayerNorm
        x_processed = self.norm2(x_attn + self.mlp(x_attn))  # (batch_size, num_models, embed_dim)

        # 门控权重计算
        weights_logits = self.output_proj(x_processed)  # (batch_size, num_models, 1)

        weights = torch.softmax(weights_logits / self.temperature, dim=1)

        # 加权融合
        fused_features = (weights * x_processed).sum(dim=1)  # (batch_size, embed_dim)
        # fused_features = x_processed.sum(dim=1)  # (batch_size, embed_dim)

        # 分类输出
        fused_pred = self.fusion_to_output(fused_features)  # (batch_size, num_classes)

        return fused_pred, attn_weights, weights.squeeze(-1)  # 返回融合预测、多头注意力权重、门控权重


def prepare_preds_tensor(graph_probs, seq_probs, tab_probs):
    if not isinstance(graph_probs, torch.Tensor):
        graph_probs = torch.tensor(graph_probs, dtype=torch.float)
    if not isinstance(seq_probs, torch.Tensor):
        seq_probs = torch.tensor(seq_probs, dtype=torch.float)
    if not isinstance(tab_probs, torch.Tensor):
        tab_probs = torch.tensor(tab_probs, dtype=torch.float)
    preds_proba = torch.stack([graph_probs, seq_probs, tab_probs], dim=1)
    return preds_proba


class FusionInputMapper(nn.Module):
    def __init__(self, xgb_input_dim, target_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(xgb_input_dim, target_dim),
            nn.LayerNorm(target_dim),
            nn.GELU(),
            nn.Linear(target_dim, target_dim),
            nn.LayerNorm(target_dim),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


# 增量训练
def train_fusion_layer(fusion_model, train_preds, train_labels, val_preds=None, val_labels=None,
                       epochs=20, batch_size=64, lr=1e-3, device='cpu'):
    fusion_model.to(device)
    fusion_model.train()
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=config.LR_GRIOT_FENCE, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=config.SCHEDULER_PATIENCE,
                                     factor=config.SCHEDULER_FACTOR)

    error_class_weights = calculate_class_weights(train_labels, device)
    # inc_criterion = torch.nn.CrossEntropyLoss(weight=error_class_weights)
    inc_criterion = torch.nn.CrossEntropyLoss()
    criterion = torch.nn.CrossEntropyLoss()

    dataset = TensorDataset(train_preds, train_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"增量训练融合层，共 {epochs} 轮...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_preds, batch_labels in loader:
            batch_preds = batch_preds.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            # MultiHeadModelAttentionFusion 的 forward 方法应该接收 (N, num_models, num_classes) 的输入
            fused_out, _, _ = fusion_model(batch_preds)
            loss = inc_criterion(fused_out, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), 1.0)  # 梯度裁剪
            optimizer.step()
            total_loss += loss.item() * batch_preds.size(0)
        avg_loss = total_loss / len(dataset)

        if val_preds is not None and val_labels is not None:
            fusion_model.eval()
            with torch.no_grad():
                val_preds = val_preds.to(device)
                val_labels = val_labels.to(device)
                fused_val_out, _, _ = fusion_model(val_preds)
                val_loss = inc_criterion(fused_val_out, val_labels).item()
                val_pred_labels = fused_val_out.argmax(dim=1).cpu().numpy()
                val_acc = (val_pred_labels == val_labels.cpu().numpy()).mean()

            # 更新学习率
            if scheduler:
                scheduler.step(val_acc)  # 根据验证精确度调整学习率

            fusion_model.train()
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")
        else:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.4f}")

# 新增：用于测试融合层的函数
def test_fusion_layer(fusion_model, test_preds, test_labels, device='cpu'):
    fusion_model.to(device)
    fusion_model.eval()
    with torch.no_grad():
        test_preds = test_preds.to(device)
        start_time = time.time()
        fused_out, attention_weights, GRU_weights = fusion_model(test_preds)
        end_time = time.time()
        pred_labels = fused_out.argmax(dim=1).cpu().numpy()
        # test_labels 是 numpy 数组，直接比较
        acc = (pred_labels == test_labels).mean()
        latency = (end_time - start_time) / len(test_preds)
    print(f"融合模型测试集准确率: {acc:.4f}")
    return pred_labels, attention_weights.cpu().numpy(), GRU_weights.cpu().numpy(), latency


def train_fusion_with_dynamo(fusion_model, dynamo, train_preds, train_labels, val_preds, val_labels,
                             epochs, batch_size, lr, device, config):
    """
    逐epoch训练融合层，集成DYNAMO_IoT动态增量训练触发
    参数：
        fusion_model: 融合模型实例
        dynamo: DYNAMO_IoT实例，监控融合模型性能
        train_preds, val_preds: 融合层输入张量 (N, num_models, feat_dim)
        train_labels, val_labels: 标签张量 (N,)
        epochs: 总训练轮数
        batch_size: 批大小
        lr: 学习率
        device: 设备
        config: 配置对象，包含权重衰减等
    返回：
        train_losses: list，每个epoch的训练损失
        train_f1s: list，每个epoch的训练F1分数
        val_losses: list，每个epoch的验证损失
        val_f1s: list，每个epoch的验证F1分数
    """
    fusion_model.to(device)
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min',
                                  patience=config.SCHEDULER_PATIENCE, factor=config.SCHEDULER_FACTOR)

    class_weights = calculate_class_weights(train_labels.cpu().numpy(), device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)  # 加权损失

    train_dataset = TensorDataset(train_preds, train_labels)
    val_dataset = TensorDataset(val_preds, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


    fusion_f1_window = deque(maxlen=2)

    train_losses = []
    train_f1s = []
    val_losses = []
    val_f1s = []

    for epoch in range(epochs):
        fusion_model.train()
        total_train_loss = 0
        all_train_preds = []
        all_train_labels = []

        for batch_preds, batch_labels in train_loader:
            batch_preds = batch_preds.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            fused_out, _, _ = fusion_model(batch_preds)
            loss = criterion(fused_out, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item() * batch_preds.size(0)

            pred_labels = fused_out.argmax(dim=1).cpu().numpy()
            all_train_preds.extend(pred_labels)
            all_train_labels.extend(batch_labels.cpu().numpy())

        avg_train_loss = total_train_loss / len(train_dataset)
        train_losses.append(avg_train_loss)
        train_f1 = f1_score(all_train_labels, all_train_preds, average='macro')
        train_f1s.append(train_f1)

        # 验证集评估
        fusion_model.eval()
        total_val_loss = 0
        all_val_preds = []
        all_val_labels = []
        with torch.no_grad():
            for val_preds_batch, val_labels_batch in val_loader:
                val_preds_batch = val_preds_batch.to(device)
                val_labels_batch = val_labels_batch.to(device)
                fused_val_out, _, _ = fusion_model(val_preds_batch)
                loss = criterion(fused_val_out, val_labels_batch)
                total_val_loss += loss.item() * val_preds_batch.size(0)

                pred_labels = fused_val_out.argmax(dim=1).cpu().numpy()
                all_val_preds.extend(pred_labels)
                all_val_labels.extend(val_labels_batch.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_dataset)
        val_losses.append(avg_val_loss)
        val_f1 = f1_score(all_val_labels, all_val_preds, average='macro')
        val_f1s.append(val_f1)

        error_rate = np.mean(np.array(all_val_labels) != np.array(all_val_preds))

        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {avg_train_loss:.4f} - Train F1: {train_f1:.4f} - "
              f"Val Loss: {avg_val_loss:.4f} - Val F1: {val_f1:.4f} - Val Error Rate: {error_rate:.4f}")

        # 更新DYNAMO_IoT历史
        dynamo.update_history('fusion', all_val_labels, all_val_preds)

        # 更新F1窗口
        fusion_f1_window.append(val_f1)

        # 调整学习率
        scheduler.step(avg_val_loss)

        # 判断是否触发增量训练
        if len(fusion_f1_window) == 2:
            f1_drop = fusion_f1_window[0] - fusion_f1_window[1]
            if f1_drop > 0.01 or error_rate > 0.03:
                print(f"性能下降触发增量训练，Epoch {epoch + 1}，F1下降: {f1_drop:.4f}，误报率: {error_rate:.4f}")

                # 找出验证集错误预测样本索引
                all_labels_np = np.array(all_val_labels)
                all_preds_np = np.array(all_val_preds)
                error_indices = np.where(all_labels_np != all_preds_np)[0]

                if len(error_indices) == 0:
                    print("无错误样本，跳过增量训练。")
                else:
                    # 构造错误样本的增量训练集
                    incr_train_preds = val_preds[error_indices]
                    incr_train_labels = val_labels[error_indices]

                    print(f"增量训练样本数: {len(error_indices)}")

                    # 调用增量训练，epochs=1，增量训练不保存loss和f1
                    train_fusion_layer(fusion_model, incr_train_preds, incr_train_labels,
                                       val_preds, val_labels,
                                       epochs=config.EPOCHS_Incremental , batch_size=batch_size, lr=lr, device=device)

                fusion_f1_window.clear()

    print("融合层训练完成。")
    return train_losses, train_f1s, val_losses, val_f1s


def calculate_class_weights(labels, device='cpu'):
    """计算类别权重（逆频率加权）"""
    class_counts = np.bincount(labels)
    num_samples = len(labels)
    num_classes = len(class_counts)
    weights = num_samples / (num_classes * class_counts + 1e-6)  # 防止除零
    return torch.FloatTensor(weights).to(device)