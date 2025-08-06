import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from models import GraphSAGEClassifier, GCNClassifier, LSTMClassifier, BiLSTMClassifier, CNNClassifier, TabularXGBClassifier, TabularRFClassifier
from dataset_utils import IoTGraphDataset
from train_eval import train_graph_model, eval_graph_model, train_sequence_model, eval_sequence_model,get_graph_model_probs, get_seq_model_probs, get_graph_model_features, XGBFeatureMapper, get_seq_model_features
from metrics import compute_metrics
from utils import measure_inference_latency
from Fusconet import FUSCONET
from DYNAMO_IoT import DYNAMO_IoT
import config
from picture import plot_accuracy_f1_comparison, plot_attention_heatmap, plot_GRU_attention_heatmap, plot_confusion_matrix, plot_training_curves, plot_latency_comparison, plot_accuracy_loss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from Fusconet import MultiHeadModelAttentionFusion, train_fusion_layer, test_fusion_layer, train_fusion_with_dynamo, calculate_class_weights

def subset_data(data_dict, keys):
    """根据keys从字典中提取子集"""
    return {k: data_dict[k] for k in keys}


def stack_data(data_dict, keys):
    """根据keys从字典中提取数据并堆叠成numpy数组"""
    return np.stack([data_dict[k] for k in keys])


def remap_labels(labels):
    existing_classes = sorted(set(labels.values()))
    class_mapping = {old_label: new_label for new_label, old_label in enumerate(existing_classes)}
    mapped_labels = {sid: class_mapping[label] for sid, label in labels.items() if label in class_mapping}
    num_classes = len(existing_classes)
    return mapped_labels, class_mapping, num_classes



def main():
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")

    # 1. 加载数据
    with open(os.path.join(config.DATA_DIR, config.GRAPH_DATA_FILE), 'rb') as f:
        graph_data = pickle.load(f)
    with open(os.path.join(config.DATA_DIR, config.TIMESERIES_DATA_FILE), 'rb') as f:
        timeseries_data = pickle.load(f)
    with open(os.path.join(config.DATA_DIR, config.TABULAR_DATA_FILE), 'rb') as f:
        tabular_data = pickle.load(f)
    with open(os.path.join(config.DATA_DIR, config.LABELS_FILE), 'rb') as f:
        original_labels = pickle.load(f)

    mapped_labels, class_mapping, num_classes = remap_labels(original_labels)
    print(f"映射后类别数: {num_classes}")

    sids = list(mapped_labels.keys())
    y = np.array([mapped_labels[sid] for sid in sids])
    num_classes = len(set(y))
    print(f"类别数: {num_classes}")

    # 先划分训练集和临时集（验证+测试）
    sids_train, sids_temp, y_train, y_temp = train_test_split(
        sids, y, test_size=0.2, random_state=42, stratify=y)

    # 再将临时集等分为验证集和测试集
    sids_val, sids_test, y_val, y_test = train_test_split(
        sids_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"训练集大小: {len(sids_train)}, 验证集大小: {len(sids_val)}, 测试集大小: {len(sids_test)}")

    # 4. 构建图数据集和加载器
    graph_data_train = subset_data(graph_data, sids_train)
    graph_data_val = subset_data(graph_data, sids_val)
    graph_data_test = subset_data(graph_data, sids_test)

    labels_train = {k: mapped_labels[k] for k in sids_train}
    labels_val = {k: mapped_labels[k] for k in sids_val}
    labels_test = {k: mapped_labels[k] for k in sids_test}

    graph_dataset_train = IoTGraphDataset(graph_data_train, labels_train)
    graph_dataset_val = IoTGraphDataset(graph_data_val, labels_val)
    graph_dataset_test = IoTGraphDataset(graph_data_test, labels_test)

    graph_loader_train = DataLoader(graph_dataset_train, batch_size=config.BATCH_SIZE, shuffle=True)
    graph_loader_val = DataLoader(graph_dataset_val, batch_size=config.BATCH_SIZE, shuffle=False)
    graph_loader_test = DataLoader(graph_dataset_test, batch_size=config.BATCH_SIZE, shuffle=False)

    # 5. 准备时序和表格数据
    timeseries_data_train = subset_data(timeseries_data, sids_train)
    timeseries_data_val = subset_data(timeseries_data, sids_val)
    timeseries_data_test = subset_data(timeseries_data, sids_test)

    tabular_data_train = subset_data(tabular_data, sids_train)
    tabular_data_val = subset_data(tabular_data, sids_val)
    tabular_data_test = subset_data(tabular_data, sids_test)

    X_lstm_train = stack_data(timeseries_data_train, sids_train)
    X_lstm_val = stack_data(timeseries_data_val, sids_val)
    X_lstm_test = stack_data(timeseries_data_test, sids_test)

    X_tab_train = stack_data(tabular_data_train, sids_train)
    X_tab_val = stack_data(tabular_data_val, sids_val)
    X_tab_test = stack_data(tabular_data_test, sids_test)

    y_train_arr = np.array([labels_train[sid] for sid in sids_train])
    y_val_arr = np.array([labels_val[sid] for sid in sids_val])
    y_test_arr = np.array([labels_test[sid] for sid in sids_test])

    # 6. 输入维度
    sample_sid = sids_train[0]
    in_channels = len(next(iter(graph_data_train[sample_sid]['node_features'].values())))
    sample_ts = timeseries_data_train[sample_sid]
    seq_len, feat_dim = sample_ts.shape

    # 动态赋值CNN输入维度和序列长度
    config.CNN_INPUT_DIM = feat_dim
    config.CNN_SEQ_LEN = seq_len

    # 7. 初始化模型
    graphsage_model = GraphSAGEClassifier(in_channels, config.GRAPH_SAGE_HIDDEN, num_classes, dropout=config.DROPOUT).to(device)
    gcn_model = GCNClassifier(in_channels, config.GCN_HIDDEN, num_classes, dropout=config.DROPOUT).to(device)
    lstm_model = LSTMClassifier(feat_dim, config.LSTM_HIDDEN, config.LSTM_LAYERS, num_classes, dropout=config.DROPOUT).to(device)
    bilstm_model = BiLSTMClassifier(feat_dim, config.LSTM_HIDDEN, config.LSTM_LAYERS, config.LSTM_HIDDEN * 2 * 2, num_classes, dropout=config.DROPOUT).to(device)


    cnn_model = CNNClassifier(config.CNN_INPUT_DIM, config.CNN_SEQ_LEN, num_classes).to(device)
    xgb_model = TabularXGBClassifier(num_classes)
    rf_model = TabularRFClassifier()

    class_weights = calculate_class_weights(y_train_arr, device)
    criterion = nn.NLLLoss(weight=class_weights)
    criterion_baseline = nn.NLLLoss()

    # 8. 训练图模型 GraphSAGE
    print("\n训练 GraphSAGE 模型")
    # optimizer_gs = torch.optim.Adam(graphsage_model.parameters(), lr=config.LR_GRAPH)
    optimizer_gs = torch.optim.AdamW(graphsage_model.parameters(), lr=config.LR_GRAPHSAGE, weight_decay=config.WEIGHT_DECAY)
    scheduler_gs = ReduceLROnPlateau(optimizer_gs, mode='max', patience=config.SCHEDULER_PATIENCE, factor=config.SCHEDULER_FACTOR)
    gs_loss, gs_acc = train_graph_model(graphsage_model, graph_loader_train, optimizer_gs,  criterion, device,
                                        epochs=config.EPOCHS_GRIOT_FENCE, scheduler=scheduler_gs, val_loader=graph_loader_val)
    y_true_gs, y_pred_gs = eval_graph_model(graphsage_model, graph_loader_test, device)
    acc_gs, precision_gs, recall_gs, f1_gs, far_gs = compute_metrics(y_true_gs, y_pred_gs)

    # 9. 训练图模型 GCN
    print("\n训练 GCN 模型")
    optimizer_gcn = torch.optim.Adam(gcn_model.parameters(), lr=config.LR_GCN)
    gcn_loss, gcn_acc = train_graph_model(gcn_model, graph_loader_train, optimizer_gcn, criterion_baseline, device,
                                          epochs=config.EPOCHS_Baseline, val_loader=graph_loader_val)
    y_true_gcn, y_pred_gcn = eval_graph_model(gcn_model, graph_loader_test, device)
    acc_gcn, precision_gcn, recall_gcn, f1_gcn, far_gcn = compute_metrics(y_true_gcn, y_pred_gcn)

    # 10. 训练 LSTM
    print("\n训练 LSTM 模型")
    optimizer_lstm = torch.optim.Adam(lstm_model.parameters(), lr=config.LR_LSTM)
    lstm_loss, lstm_acc = train_sequence_model(lstm_model, X_lstm_train, y_train_arr, optimizer_lstm, criterion_baseline, device,
                                              epochs=config.EPOCHS_Baseline, batch_size=config.BATCH_SIZE,
                                              val_data=(X_lstm_val, y_val_arr))
    y_true_lstm, y_pred_lstm = eval_sequence_model(lstm_model, X_lstm_test, y_test_arr, device, batch_size=config.BATCH_SIZE)
    acc_lstm, precision_lstm, recall_lstm, f1_lstm, far_lstm = compute_metrics(y_true_lstm, y_pred_lstm)

    # 11. 训练 BiLSTM
    print("\n训练 BiLSTM 模型")
    optimizer_bilstm = torch.optim.AdamW(bilstm_model.parameters(), lr=config.LR_BILSTM, weight_decay=config.WEIGHT_DECAY)
    scheduler_bilstm = ReduceLROnPlateau(optimizer_gcn, mode='max', patience=config.SCHEDULER_PATIENCE, factor=config.SCHEDULER_FACTOR)
    bilstm_loss, bilstm_acc = train_sequence_model(bilstm_model, X_lstm_train, y_train_arr, optimizer_bilstm, criterion, device,
                                                  scheduler=scheduler_bilstm, epochs=config.EPOCHS_GRIOT_FENCE,
                                                   batch_size=config.BATCH_SIZE,  val_data=(X_lstm_val, y_val_arr))
    y_true_bilstm, y_pred_bilstm = eval_sequence_model(bilstm_model, X_lstm_test, y_test_arr, device, batch_size=config.BATCH_SIZE)
    acc_bilstm, precision_bilstm, recall_bilstm, f1_bilstm, far_bilstm = compute_metrics(y_true_bilstm, y_pred_bilstm)

    # 12. 训练 CNN
    print("\n训练 CNN 模型")
    optimizer_cnn = torch.optim.Adam(cnn_model.parameters(), lr=config.LR_CNN)
    cnn_loss, cnn_acc = train_sequence_model(cnn_model, X_lstm_train, y_train_arr, optimizer_cnn, criterion_baseline, device,
                                            epochs=config.EPOCHS_Baseline, batch_size=config.BATCH_SIZE,
                                            val_data=(X_lstm_val, y_val_arr))
    y_true_cnn, y_pred_cnn = eval_sequence_model(cnn_model, X_lstm_test, y_test_arr, device, batch_size=config.BATCH_SIZE)
    acc_cnn, precision_cnn, recall_cnn, f1_cnn, far_cnn = compute_metrics(y_true_cnn, y_pred_cnn)

    # 13. 训练 XGBoost
    print("\n训练 XGBoost 模型")
    xgb_model.fit(X_tab_train, y_train_arr)
    y_pred_xgb = xgb_model.predict(X_tab_test)
    acc_xgb, precision_xgb, recall_xgb, f1_xgb, far_xgb = compute_metrics(y_test_arr, y_pred_xgb)

    # 14. 训练 Random Forest
    print("\n训练 Random Forest 模型")
    rf_model.fit(X_tab_train, y_train_arr)
    y_pred_rf = rf_model.predict(X_tab_test)
    acc_rf, precision_rf, recall_rf, f1_rf, far_rf = compute_metrics(y_test_arr, y_pred_rf)

    # 15. 测量推理延迟
    print("\n测量推理延迟...")
    latency_gs = measure_inference_latency(graphsage_model, graph_loader_test, device, model_type='graph')
    latency_gcn = measure_inference_latency(gcn_model, graph_loader_test, device, model_type='graph')

    # 为时序模型创建 DataLoader
    seq_dataset_test = torch.utils.data.TensorDataset(torch.tensor(X_lstm_test, dtype=torch.float))
    seq_loader_test = torch.utils.data.DataLoader(seq_dataset_test, batch_size=1)
    latency_lstm = measure_inference_latency(lstm_model, seq_loader_test, device, model_type='sequence')
    latency_bilstm = measure_inference_latency(bilstm_model, seq_loader_test, device, model_type='sequence')
    latency_cnn = measure_inference_latency(cnn_model, seq_loader_test, device, model_type='sequence')

    start = time.time()
    xgb_model.predict(X_tab_test)
    latency_xgb = (time.time() - start) / len(X_tab_test)
    start = time.time()
    rf_model.predict(X_tab_test)
    latency_rf = (time.time() - start) / len(X_tab_test)

    # 16. 图结构匹配得分（用图模型准确率近似）
    graph_fidelity_gs = acc_gs
    graph_fidelity_gcn = acc_gcn

    # 17. 计算各模型在训练集、验证集、测试集上的预测概率（用于融合）
    print("\n计算各模型预测概率...")

    #graphSAGE预测概率
    graphsage_probs_train = get_graph_model_probs(graphsage_model, graph_loader_train, device)
    graphsage_probs_val = get_graph_model_probs(graphsage_model, graph_loader_val, device)
    graphsage_probs_test = get_graph_model_probs(graphsage_model, graph_loader_test, device)


    # 计算图模型中间特征
    graphsage_feats_train = get_graph_model_features(graphsage_model, graph_loader_train, device)
    graphsage_feats_val = get_graph_model_features(graphsage_model, graph_loader_val, device)
    graphsage_feats_test = get_graph_model_features(graphsage_model, graph_loader_test, device)

    # LSTM 概率
    # 为时序模型创建训练集和验证集 DataLoader
    seq_dataset_train = torch.utils.data.TensorDataset(torch.tensor(X_lstm_train, dtype=torch.float))
    seq_loader_train = torch.utils.data.DataLoader(seq_dataset_train, batch_size=config.BATCH_SIZE,
                                                   shuffle=False)  # 融合时不需要shuffle
    seq_dataset_val = torch.utils.data.TensorDataset(torch.tensor(X_lstm_val, dtype=torch.float))
    seq_loader_val = torch.utils.data.DataLoader(seq_dataset_val, batch_size=config.BATCH_SIZE, shuffle=False)

    # BiLSTM 概率
    # 修改：调用修正后的 get_seq_model_probs，传入 DataLoader
    bilstm_probs_train = get_seq_model_probs(bilstm_model, seq_loader_train, device)
    bilstm_probs_val = get_seq_model_probs(bilstm_model, seq_loader_val, device)
    bilstm_probs_test = get_seq_model_probs(bilstm_model, seq_loader_test, device)

    # BiLSTM中间特征
    bilstm_feats_train = get_seq_model_features(bilstm_model, seq_loader_train, device)
    bilstm_feats_val = get_seq_model_features(bilstm_model, seq_loader_val, device)
    bilstm_feats_test = get_seq_model_features(bilstm_model, seq_loader_test, device)

    # XGBoost概率特征
    xgb_feats_train = torch.tensor(xgb_model.predict_proba(X_tab_train), dtype=torch.float)
    xgb_feats_val = torch.tensor(xgb_model.predict_proba(X_tab_val), dtype=torch.float)
    xgb_feats_test = torch.tensor(xgb_model.predict_proba(X_tab_test), dtype=torch.float)

    # # 初始化XGB特征映射器
    # xgb_mapper = XGBFeatureMapper(num_classes, graphsage_feats_train.shape[1]).to(device)
    #
    # # 映射XGB特征
    # xgb_feats_train_mapped = xgb_mapper(xgb_feats_train)
    # xgb_feats_val_mapped = xgb_mapper(xgb_feats_val)
    # xgb_feats_test_mapped = xgb_mapper(xgb_feats_test)


    # 18. 构造融合层输入张量 (N, num_models, num_classes)
    # 选择要融合的模型，这里是 GraphSAGE, BiLSTM, XGBoost
    print("\n构造融合层输入...")
    # 堆叠成融合输入 (N, 3, feat_dim)

    # train_preds = torch.stack([graphsage_feats_train, bilstm_feats_train, xgb_feats_train_mapped], dim=1)
    # val_preds = torch.stack([graphsage_feats_val, bilstm_feats_val, xgb_feats_val_mapped], dim=1)
    # test_preds = torch.stack([graphsage_feats_test, bilstm_feats_test, xgb_feats_test_mapped], dim=1)

    train_preds = torch.stack([graphsage_probs_train, bilstm_probs_train, xgb_feats_train], dim=1)
    val_preds = torch.stack([graphsage_probs_val, bilstm_probs_val, xgb_feats_val], dim=1)
    test_preds = torch.stack([graphsage_probs_test, bilstm_probs_test, xgb_feats_test], dim=1)

    # 确保标签是LongTensor
    y_train_tensor = torch.tensor(y_train_arr, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val_arr, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test_arr, dtype=torch.long)

    # 19. 初始化融合模型 MultiHeadModelAttentionFusion
    num_models_to_fuse = train_preds.size(1)  # 根据堆叠的概率张量确定模型数量
    print(f"融合模型数量: {num_models_to_fuse}")
    fusion_model = MultiHeadModelAttentionFusion(num_models=num_models_to_fuse,num_classes=num_classes,
                                                 input_dim=graphsage_feats_train.shape[1],
                                                 embed_dim=config.FUSION_EMBED_DIM,  # 假设你在config里定义了融合层的嵌入维度
                                                 num_heads=config.FUSION_NUM_HEADS,  # 假设你在config里定义了融合层的头数
                                                 dropout=config.Fusion_DROPOUT).to(device)

    # 20. 训练融合层
    print("\n开始训练融合层（集成DYNAMO_IoT动态增量训练触发）...")
    train_preds_detached = train_preds.detach()
    val_preds_detached = val_preds.detach()
    test_preds_detached = test_preds.detach()

    dynamo = DYNAMO_IoT(model_names=['fusion'], window_size=config.DYNAMO_IOT_WINDOW)  # 只监控融合模型
    train_losses, train_f1s, val_losses, val_f1s = train_fusion_with_dynamo(fusion_model, dynamo,
                                                         train_preds_detached, y_train_tensor,
                                                         val_preds_detached, y_val_tensor,
                                                         epochs=config.EPOCHS_GRIOT_FUSION,
                                                         batch_size=config.BATCH_SIZE,
                                                         lr=config.LR_GRIOT_FENCE,
                                                         device=device,
                                                         config=config)
    # 21. 测试融合层
    print("\n融合层测试集推理...")
    fused_preds_labels, attention_weights, GRU_weights, latency_fusion  = test_fusion_layer(fusion_model, test_preds_detached, y_test_arr, device=device)

    # 22. 计算融合性能指标
    acc_fused, precision_fused, recall_fused, f1_fused, far_fused = compute_metrics(y_test_arr, fused_preds_labels)

    print(
        f"\n融合模型性能 - Accuracy: {acc_fused:.4f}, Precision: {precision_fused:.4f}, Recall: {recall_fused:.4f}  Macro F1: {f1_fused:.4f}, FAR: {far_fused:.4f}")

    # 23. 结果汇总 (更新融合模型的结果)
    # results = pd.DataFrame({
    #     'Model': ['GraphSAGE', 'GCN', 'LSTM', 'BiLSTM', 'CNN', 'XGBoost', 'Random Forest', 'Attention Fusion'], # 修改模型名称
    #     'Accuracy': [acc_gs, acc_gcn, acc_lstm, acc_bilstm, acc_cnn, acc_xgb, acc_rf, acc_fused],
    #     'Macro F1': [f1_gs, f1_gcn, f1_lstm, f1_bilstm, f1_cnn, f1_xgb, f1_rf, f1_fused],
    #     'False Alarm Rate': [far_gs, far_gcn, far_lstm, far_bilstm, far_cnn, far_xgb, far_rf, far_fused],
    #     'Detection Rate': [dr_gs, dr_gcn, dr_lstm, dr_bilstm, dr_cnn, dr_xgb, dr_rf, dr_fused],
    #     'Graph Fidelity Score': [graph_fidelity_gs, graph_fidelity_gcn, None, None, None, None, None, None],
    #     'Inference Latency (s)': [latency_gs, latency_gcn, latency_lstm, latency_bilstm, latency_cnn, latency_xgb, latency_rf, latency_fusion] # 融合层延迟需要单独测量
    # })

    results = pd.DataFrame({
        'Model': ['GCN', 'LSTM', 'BiLSTM', 'CNN', 'Random Forest', 'Attention Fusion'], # 修改模型名称
        'Accuracy': [acc_gcn, acc_lstm, acc_bilstm, acc_cnn, acc_rf, acc_fused],
        'Precision': [precision_gcn, precision_lstm, precision_bilstm, precision_cnn, precision_rf, precision_fused],
        'Recall': [recall_gcn, recall_lstm, recall_bilstm, recall_cnn, recall_rf, recall_fused],
        'Macro F1': [f1_gcn, f1_lstm, f1_bilstm, f1_cnn, f1_rf, f1_fused],
        'False Alarm Rate': [far_gcn, far_lstm, far_bilstm, far_cnn, far_rf, far_fused],
        'Inference Latency (s)': [latency_gcn, latency_lstm, latency_bilstm, latency_cnn, latency_rf, latency_fusion] # 融合层延迟需要单独测量
    })


    print("\n模型性能对比（含融合模型）：")
    print(results)

    results.to_csv(config.RESULTS_CSV, index=False)

    label_encoder = LabelEncoder()
    if config.DATASET == 'NF_ToN_IoT':
        label_encoder.fit(['Backdoor', 'ddos', 'dos', 'injection', 'mitm', 'password', 'ransomware', 'scanning', 'xss', 'Benign']) # ToN_IoT
    elif config.DATASET == 'NF_Bot_IoT':
        # label_encoder.fit(['Reconnaissance', 'DDoS', 'DoS', 'Theft','Benign']) # Bot_IoT
        label_encoder.fit(['Reconnaissance', 'DDoS', 'DoS', 'Benign'])  # Bot_IoT
    elif config.DATASET == 'NF_CIC_IDS_2018':
        label_encoder.fit(['Benign', 'Bot', 'Brute Force -Web',
                        'DDoS attacks-LOIC-HTTP', 'DoS attacks-GoldenEye','DoS attacks-Hulk', 'DoS attacks-SlowHTTPTest',
                        'DoS attacks-Slowloris', 'FTP-BruteForce',  'SSH-Bruteforce']) # CIC_IDS_2018
    elif config.DATASET == 'NF_UNSW_NB15':
        label_encoder.fit(['Benign', 'Analysis', 'Backdoor', 'DoS', 'Exploits',
                            'Fuzzers', 'Generic', 'Reconnaissance', 'Shellcode']) # UNSW_NB15
        # label_encoder.fit(['Benign', 'Analysis', 'Backdoor', 'DoS', 'Exploits',
        #                     'Fuzzers', 'Generic', 'Reconnaissance']) # UNSW_NB15
            


    class_names = label_encoder.classes_.tolist()

    from collections import Counter
    all_labels = list(mapped_labels.values())
    counter = Counter(all_labels)

    print("\n整个数据集类别分布：")
    for class_idx, class_name in enumerate(class_names):
        count = counter.get(class_idx, 0)
        print(f"类别 {class_name}: {count} 个样本")


    plot_confusion_matrix(y_test_arr, fused_preds_labels, class_names, save_dir=config.PICTURE_DIR)    # 热力图

    plot_accuracy_f1_comparison(results, save_dir=config.PICTURE_DIR)   # 精度和F1图
    plot_training_curves(train_losses, train_f1s, val_losses, val_f1s, model_name='FusionModel', save_dir=config.PICTURE_DIR)# 训练曲线
    plot_accuracy_loss(gs_acc, gs_loss, save_dir=config.PICTURE_DIR)

    model_names = ['GraphSAGE', 'BiLSTM', 'XGBoost']
    plot_attention_heatmap(attention_weights, model_names=model_names, save_dir=config.PICTURE_DIR) # 注意力权重
    plot_GRU_attention_heatmap(GRU_weights, model_names=model_names, save_dir=config.PICTURE_DIR)  # GRU权重

    all_model_names = ['GCN', 'LSTM', 'BiLSTM', 'CNN', 'Attention Fusion']
    max_latency = max(latency_gs, latency_bilstm, latency_xgb)
    plot_latency_comparison([latency_gcn, latency_lstm, latency_bilstm, latency_cnn, latency_fusion+max_latency], model_names=all_model_names, save_dir=config.PICTURE_DIR)


    # 打印融合权重 (可选)
    print("\n融合层注意力权重 (测试集):")
    print('attention', attention_weights)
    print('GRU_weights', GRU_weights)

if __name__ == "__main__":
    main()