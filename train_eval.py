import torch
from sklearn.metrics import accuracy_score
import numpy as np
from torch_geometric.loader import DataLoader
import torch.nn as nn
def train_graph_model(model, train_loader, optimizer, criterion, device, epochs, scheduler=None, val_loader=None):
    model.train()
    train_losses = []
    train_accs = []

    #best_val_loss = float['inf']

    for epoch in range(epochs):
        total_loss = 0
        total_val_loss = 0
        correct = 0
        total = 0
        total_val_num = 0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            out, _ = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)  # 梯度裁剪
            optimizer.step()

            total_loss += loss.item() * data.num_graphs
            pred = out.argmax(dim=1)
            correct += (pred == data.y).sum().item()
            total += data.num_graphs

        avg_loss = total_loss / total
        acc = correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs} - Train loss: {avg_loss:.4f}, Train acc: {acc:.4f}")

        # 验证集评估
        if val_loader is not None:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for val_data in val_loader:
                    val_data = val_data.to(device)
                    out, _ = model(val_data.x, val_data.edge_index, val_data.batch)
                    val_loss = criterion(out, val_data.y)
                    pred = out.argmax(dim=1)
                    val_correct += (pred == val_data.y).sum().item()
                    val_total += val_data.num_graphs
                    total_val_loss += val_loss.item() * val_data.num_graphs
                    total_val_num += val_data.num_graphs
            val_acc = val_correct / val_total
            val_avg_loss = total_val_loss / total_val_num

            # 更新学习率
            if scheduler:
                scheduler.step(val_acc)  # 根据验证精确度调整学习率

            # 早停机制（可选）
            # if val_loss < best_val_loss:
            #     best_val_loss = val_loss
            #     torch.save(model.state_dict(), 'best_model.pth')


            print(f"Epoch {epoch+1}/{epochs} - Validation acc: {val_acc:.4f} - Validation loss: {val_avg_loss: .4f}")
            model.train()

    return train_losses, train_accs

def eval_graph_model(model, dataloader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            out, _ = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(data.y.cpu().numpy())
    return np.array(trues), np.array(preds)

def train_sequence_model(model, X_train, y_train, optimizer,  criterion, device, epochs=10, batch_size=32, val_data=None, scheduler=None):
    model.train()
    train_losses = []
    train_accs = []

    # 构造训练数据加载器
    train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float),
                                                   torch.tensor(y_train, dtype=torch.long))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 如果有验证集，构造验证数据加载器
    if val_data is not None:
        X_val, y_val = val_data
        val_dataset = torch.utils.data.TensorDataset(torch.tensor(X_val, dtype=torch.float),
                                                     torch.tensor(y_val, dtype=torch.long))
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    else:
        val_loader = None

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out, _ = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)  # 梯度裁剪
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            pred = out.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)

        avg_loss = total_loss / total
        acc = correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs} - Train loss: {avg_loss:.4f}, Train acc: {acc:.4f}")

        # 验证集评估
        if val_loader is not None:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for xb_val, yb_val in val_loader:
                    xb_val, yb_val = xb_val.to(device), yb_val.to(device)
                    out_val, _ = model(xb_val)
                    val_loss = criterion(out_val, yb_val)
                    pred_val = out_val.argmax(dim=1)
                    val_correct += (pred_val == yb_val).sum().item()
                    val_total += xb_val.size(0)
            val_acc = val_correct / val_total

            # 更新学习率
            if scheduler:
                scheduler.step(val_acc)  # 根据验证精确度调整学习率

            # 早停机制（可选）
            # if val_loss < best_val_loss:
            #     best_val_loss = val_loss
            #     torch.save(model.state_dict(), '_best_model.pth')

            print(f"Epoch {epoch+1}/{epochs} - Validation acc: {val_acc:.4f}")
            model.train()

    return train_losses, train_accs


def eval_sequence_model(model, X, y, device, batch_size=64):
    model.eval()
    preds, trues = [], []
    dataset = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float), torch.tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out, _ = model(xb)
            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(yb.cpu().numpy())
    return np.array(trues), np.array(preds)


# 修正：get_graph_model_probs 函数，接收 DataLoader
def get_graph_model_probs(model, dataloader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            out, _ = model(data.x, data.edge_index, data.batch)
            # 假设模型输出log_softmax，用.exp()转成概率
            probs.append(out.exp().cpu())
    return torch.cat(probs, dim=0)

# 修正：get_seq_model_probs 函数，接收 DataLoader
def get_seq_model_probs(model, dataloader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for (xb,) in dataloader: # DataLoader for TensorDataset yields tuples
            xb = xb.to(device)
            out, _ = model(xb)
            # 假设模型输出log_softmax，用.exp()转成概率
            probs.append(out.exp().cpu())
    return torch.cat(probs, dim=0)

def get_graph_model_features(model, dataloader, device):
    model.eval()
    features_list = []
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            _, features = model(data.x, data.edge_index, data.batch)  # 返回中间特征
            features_list.append(features)
    return torch.cat(features_list, dim=0)  # (N, feat_dim)

def get_seq_model_features(model, dataloader, device):
    model.eval()
    features = []
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)  # 假设batch只有输入，没有标签
            log_probs, feat = model(x)
            features.append(feat)
    return torch.cat(features, dim=0)


class XGBFeatureMapper(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)