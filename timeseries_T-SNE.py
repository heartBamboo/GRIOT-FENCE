import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import os

# -------------------------------
# 通用的 pkl 加载函数
# -------------------------------
def load_pkl(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

# -------------------------------
# 路径配置（请根据实际情况修改）
# -------------------------------
dataset = 'NF_ToN_IoT'  # 示例数据集名
session_window = 40          # 示例时间窗口
features_path = f'./{dataset}_processed_data_TimeWindow_{session_window}/'
graph_data_path = '/data3/lph/Projects/GRIOT_FENCE/NF_ToN_IoT_processed_data_TimeWindow_40/timeseries_data.pkl'
labels_path = '/data3/lph/Projects/GRIOT_FENCE/NF_ToN_IoT_processed_data_TimeWindow_40/labels.pkl'
save_dir = f'./output/{dataset}'

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# -------------------------------
# 加载特征数据
print(f"加载特征数据: {graph_data_path}")
X_raw = load_pkl(graph_data_path)
print(f"特征数据类型: {type(X_raw)}")



if isinstance(X_raw, dict):
    print("字典的键示例:", list(X_raw.keys())[:3])
    X_list = []
    for key in X_raw:
        feat = np.array(X_raw[key])
        # print(f"样本 {key} 的特征形状: {feat.shape}")
        if feat.ndim == 2:
            feat = feat.flatten()  # 将 (20, 8) 展平为 (160,)
        elif feat.ndim != 1:
            raise ValueError(f"样本 {key} 的特征维度不支持，维度为 {feat.ndim}")
        X_list.append(feat)

# 检查所有样本展平后特征长度是否一致
lengths = [f.shape[0] for f in X_list]
if len(set(lengths)) != 1:
    raise ValueError(f"展平后特征长度不一致: {set(lengths)}")

X = np.stack(X_list, axis=0)
print(f"特征数据转换后形状: {X.shape}")

if X.ndim != 2:
    raise ValueError(f"特征数据应为二维数组，当前维度为 {X.ndim}")

# -------------------------------
# 加载标签数据（如果有）
# -------------------------------
y = None
try:
    print(f"加载标签数据: {labels_path}")
    y_raw = load_pkl(labels_path)
    print(f"标签数据类型: {type(y_raw)}")
    if isinstance(y_raw, dict):
        y_list = list(y_raw.values())
        y = np.array(y_list).flatten()
        print("从字典中提取标签值")
    elif isinstance(y_raw, list) or isinstance(y_raw, np.ndarray):
        y = np.array(y_raw).flatten()
    else:
        raise ValueError("标签数据格式不支持")
    print(f"标签数据转换后形状: {y.shape}")
    print(f"标签唯一值: {np.unique(y)}")
except Exception as e:
    print(f"未找到标签文件或加载失败: {e}")
    y = None

# -------------------------------
# 困惑度列表，遍历运行 t-SNE
# -------------------------------
perplexities = [5, 10, 20, 30, 40, 50] # 5 CIC_IDS | ton 15 |
learning_rates = [50, 100, 150, 200, 250, 300] # 5 CIC_IDS | ton 100 |
for lr in learning_rates:
    print(f"\n开始运行 t-SNE 降维，learning_rate={lr} ...")
    tsne = TSNE(n_components=2, perplexity=6, learning_rate=lr, max_iter=500, random_state=3407)
    X_2d = tsne.fit_transform(X)
    print("t-SNE 降维完成")

    # -------------------------------
    # 可视化
    # -------------------------------
    plt.figure(figsize=(10, 8))
    if y is not None and len(np.unique(y)) > 1:
        unique_labels = np.unique(y)
        # cmap = plt.get_cmap('nipy_spectral', len(unique_labels))
        # palette = [cmap(i) for i in range(len(unique_labels))]  
        palette = sns.color_palette("husl", len(unique_labels))
        sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=y, palette=palette, s=60, legend='full', alpha=0.8)
        plt.legend(title='Labels', loc='best')
    else:
        print("标签为空或只有一个类别，使用单色绘制")
        plt.scatter(X_2d[:, 0], X_2d[:, 1], c='blue', s=40, alpha=0.6)

    # plt.title(f't-SNE Visualization of Embeddings (perplexity={perp})')
    plt.axis('off')
    plt.tight_layout()

    # 保存图片，文件名带上困惑度
    save_path = os.path.join(save_dir, f'timeseries-T-SNE-learning_rate-{lr}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"图片已保存到: {save_path}")

    plt.close()  # 关闭当前图，避免内存占用过大

print("所有困惑度的 t-SNE 运行和保存完成。")