import torch

# DATASET = "NF_ToN_IoT"
# DATASET = "NF_Bot_IoT"
# DATASET = "NF_CIC_IDS_2018"
DATASET = "NF_UNSW_NB15"
SESSION_WINDOW = 40

# 设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 数据文件路径
DATA_DIR = f'{DATASET}_processed_data_TimeWindow_{SESSION_WINDOW}'

GRAPH_DATA_FILE = 'graph_data.pkl'
TIMESERIES_DATA_FILE = 'timeseries_data.pkl'
TABULAR_DATA_FILE = 'tabular_data.pkl'
LABELS_FILE = 'labels.pkl'

# 结果保存路径
RESULTS_CSV = f'./output/{DATASET}/model_comparison_results_with_fusion.csv'
PICTURE_DIR = f'./output/{DATASET}/picture'




# 数据加载相关
BATCH_SIZE =  128

# 模型超参数
GRAPH_SAGE_HIDDEN = 128
GCN_HIDDEN = 64
LSTM_HIDDEN = 512
LSTM_LAYERS = 8

# CNN输入维度和序列长度，主程序中动态赋值
CNN_INPUT_DIM = None
CNN_SEQ_LEN = None

# 训练超参数
EPOCHS_GRIOT_FENCE = 50
EPOCHS_Baseline = 3
EPOCHS_Incremental = 3
EPOCHS_GRIOT_FUSION = 5

LR_GRAPHSAGE = 5e-5
LR_GCN = 3e-5
LR_LSTM = 3e-5
LR_BILSTM = 1e-4
LR_CNN = 3e-5
LR_GRIOT_FENCE = 1e-4

DROPOUT = 0
WEIGHT_DECAY=  3e-5

############scheduler##############
SCHEDULER_MODE = "max"
SCHEDULER_PATIENCE = 2
SCHEDULER_FACTOR = 0.6


############FUSION##############
FUSION_EMBED_DIM = 64
FUSION_NUM_HEADS = 16
Fusion_DROPOUT = 0
Fusion_WEIGHT_DECAY=  2e-3

############DYNAMO_IOT##############
DYNAMO_IOT_WINDOW = 2