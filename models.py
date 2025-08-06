import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from torch.nn.init import trunc_normal_
from torch_geometric.nn import SAGEConv, GCNConv
from torch_geometric.nn import BatchNorm, PairNorm
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.nn import Sequential as GNNSequential


def init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm1d, BatchNorm)):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


def get_activation(activation: str):
    if activation == 'relu':
        return nn.ReLU(inplace=True)
    elif activation == 'leaky_relu':
        return nn.LeakyReLU(inplace=True)
    elif activation == 'gelu':
        return nn.GELU()
    elif activation == 'silu':
        return nn.SiLU(inplace=True)
    elif activation == 'prelu':
        return nn.PReLU()
    else:
        raise ValueError('Invalid activation function')


class GNNConv(nn.Module):
    def __init__(self, gnn_module, in_channels, hidden_channels, activation='gelu', norm=None, dropout=0.5, residual=False):
        super(GNNConv, self).__init__()
        self.activation = get_activation(activation)

        if residual and in_channels != hidden_channels:
            self.residual_projection = nn.Linear(in_channels, hidden_channels, bias=False)
        else:
            self.residual_projection = nn.Identity()

        if dropout > 0.:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = nn.Identity()

        if norm == 'bn':
            self.norm = BatchNorm(hidden_channels)
        elif norm == 'pairnorm':
            self.norm = PairNorm()
        else:
            self.norm = nn.Identity()

        self.conv = GNNSequential(
            'x, edge_index', [
                (gnn_module(in_channels, hidden_channels), 'x, edge_index -> x'),
                (self.norm, 'x -> x'),
                (self.activation, 'x -> x'),
                (self.dropout, 'x -> x'),
            ]
        )
        self.residual = residual

    def forward(self, node_feat, edge_index):
        if self.residual:
            x_residual = self.residual_projection(node_feat)
        x = self.conv(node_feat, edge_index)
        if self.residual:
            x = x + x_residual
        return x


class GraphSAGEClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, dropout=0.5):
        super(GraphSAGEClassifier, self).__init__()

        # 第一层卷积
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)  # 批标准化

        # 第二层卷积（添加残差连接的可能性）
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        # 第三层卷积
        self.conv3 = SAGEConv(hidden_channels, hidden_channels * 2)  # 增加输出通道以丰富特征
        self.bn3 = nn.BatchNorm1d(hidden_channels * 2)

        # 输出层
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2 * 2, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes)
        )
        self.dropout = dropout
        self.apply(init_weights)


    def forward(self, x, edge_index, batch):
        # 第一层
        x = self.conv1(x, edge_index)
        x = self.bn1(x)  # 应用批标准化
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # 第二层（添加残差连接）
        residual = x  # 保存输入作为残差
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)  # ReLU 后添加残差
        x = x + residual  # 残差连接
        x = F.dropout(x, p=self.dropout, training=self.training)  # 额外 Dropout

        # 第三层
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x_conv = F.relu(x)

        # x_pooled =
        # 改进的池化：全局均值池化和全局最大池化，然后拼接
        x_mean = global_mean_pool(x_conv, batch)  # 均值池化
        x_max = global_max_pool(x, batch)  # 最大池化
        x_pooled = torch.cat([x_mean, x_max], dim=1)  # 拼接（dim=1 表示特征维度）

        # 输出层
        x = self.classifier(x_pooled)
        return F.log_softmax(x, dim=1), x_pooled  # 输出 log softmax


class GCNClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, dropout=0.5):
        super(GCNClassifier, self).__init__()

        # 第一层卷积
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)  # 批标准化

        # 第二层卷积（添加残差连接的可能性）
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        # 第三层卷积
        self.conv3 = GCNConv(hidden_channels, hidden_channels * 2)  # 增加输出通道
        self.bn3 = nn.BatchNorm1d(hidden_channels * 2)

        # 输出层
        self.lin1 = nn.Linear(hidden_channels * 2, hidden_channels)  # 乘以2是因为池化拼接
        self.lin2 = nn.Linear(hidden_channels, num_classes)  # 额外的线性层
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        # 第一层
        x = self.conv1(x, edge_index)
        x = self.bn1(x)  # 应用批标准化
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # 第二层（添加残差连接）
        residual = x  # 保存输入作为残差
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)  # ReLU 后添加残差

        # 改进的池化：全局均值池化和全局最大池化，然后拼接
        x_mean = global_mean_pool(x, batch)  # 均值池化
        x_max = global_max_pool(x, batch)  # 最大池化
        x_pooled = torch.cat([x_mean, x_max], dim=1)  # 拼接（dim=1 表示特征维度）

        # 输出层
        x = self.lin1(x_pooled)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        out = self.lin2(x)

        return F.log_softmax(out, dim=1), x_pooled  # 输出 log softmax


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return F.log_softmax(out, dim=1), _

class BiLSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_dim, num_classes, dropout=0.5, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        lstm_out_dim = hidden_size * 2 if bidirectional else hidden_size
        self.fc_feat = nn.Linear(lstm_out_dim, output_dim)  # 映射到融合特征维度
        self.bn = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(dropout)

        # 分类层，输入是融合特征维度
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x, lengths=None):
        # x: (batch, seq_len, input_size)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, (hn, cn) = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, (hn, cn) = self.lstm(x)

        # 取最后一层双向隐藏状态拼接
        if self.bidirectional:
            hn = hn.view(self.num_layers, 2, x.size(0), self.hidden_size)
            last_hidden = torch.cat((hn[-1,0], hn[-1,1]), dim=1)  # (batch, hidden_size*2)
        else:
            last_hidden = hn[-1]  # (batch, hidden_size)

        feat = self.fc_feat(last_hidden)  # (batch, output_dim)
        feat = self.bn(feat)
        feat = self.dropout(feat)
        feat = F.relu(feat)

        logits = self.classifier(feat)  # (batch, num_classes)
        log_probs = F.log_softmax(logits, dim=1)

        return log_probs, feat

    def get_features(self, x, lengths=None):
        # 返回融合层需要的中间特征，比如最后隐藏状态拼接
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, (hn, cn) = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, (hn, cn) = self.lstm(x)

        if self.bidirectional:
            hn = hn.view(self.num_layers, 2, x.size(0), self.hidden_size)
            last_hidden = torch.cat((hn[-1, 0], hn[-1, 1]), dim=1)
        else:
            last_hidden = hn[-1]

        return last_hidden  # (batch, hidden_size*2)


class CNNClassifier(nn.Module):
    def __init__(self, input_dim, seq_len, num_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, 3, padding=1)
        self.seq_len = seq_len
        self.fc = nn.Linear(128 * (seq_len // 2), num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        out = self.fc(x)
        return F.log_softmax(out, dim=1), 1


class TabularXGBClassifier:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=num_classes,
            eval_metric='mlogloss',
            use_label_encoder=False,
            verbosity=0,
            booster='gbtree',  # 使用基于树的模型
            n_estimators=500,  # 树的数量，适当增加以提升拟合能力
            max_depth=10,  # 树的最大深度，防止过拟合，6-10是常用范围
            learning_rate=0.05,  # 学习率，较小的学习率配合更多树
            subsample=0.8,  # 训练样本采样比例，防止过拟合
            colsample_bytree=0.8,  # 构建树时列采样比例，防止过拟合
            gamma=0,  # 节点分裂所需的最小损失减少，调节模型复杂度
            min_child_weight=1,  # 叶子节点最小样本权重和，防止过拟合
            reg_alpha=0.01,  # L1 正则化项，增加稀疏性
            reg_lambda=1,  # L2 正则化项，防止过拟合
            scale_pos_weight=1,  # 类别不平衡时调整权重，默认1
            random_state=42,  # 固定随机种子，保证结果可复现
            n_jobs=-1  # 使用所有CPU核心加速训练
        )

    def fit(self, X, y, eval_set=None, early_stopping_rounds=50):
        # 支持早停，防止过拟合
        if eval_set is None:
            self.model.fit(X, y)
        else:
            self.model.fit(
                X, y,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                verbose=True
            )

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class TabularRFClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


