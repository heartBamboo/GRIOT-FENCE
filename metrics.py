from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def compute_metrics(y_true, y_pred, normal_class=0):
    # 计算基本的评估指标，使用 zero_division 避免 UndefinedMetricWarning
    acc = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    num_classes = cm.shape[0]

    # 如果是二分类问题或特定正常类别的多分类问题，计算 FAR
    if num_classes == 2 or (normal_class >= 0 and normal_class < num_classes):
        TN = cm[normal_class, normal_class]
        FP = cm[:, normal_class].sum() - TN
        FN = cm[normal_class, :].sum() - TN
        TP = cm.sum() - (TN + FP + FN)
        far = FP / (FP + TN) if (FP + TN) > 0 else 0
    else:
        # 对于非二分类且没有指定正常类别的场景，FAR可能不适用或者需要重新定义
        far = None

    return acc, precision_macro, recall_macro, f1_macro, far