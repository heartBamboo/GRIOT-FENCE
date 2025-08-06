from collections import deque
from sklearn.metrics import f1_score
import numpy as np

import config


class DYNAMO_IoT:
    def __init__(self, model_names, window_size=2):
        """
        model_names: list of model branch names, e.g. ['graph', 'seq', 'tab', 'fusion']
        window_size: 触发增量训练的时间窗口大小（epoch数）
        """
        self.model_names = model_names
        self.window_size = window_size

        # 每个模型维护预测和真实标签历史（用于计算指标）
        self.history = {m: {'y_true': deque(maxlen=1000), 'y_pred': deque(maxlen=1000)} for m in model_names}

        # 融合层单独维护时间窗口内的性能指标，用于触发判断
        self.fusion_metrics_window = deque(maxlen=window_size)  # 存储每个epoch的指标（如f1）

        # 记录当前epoch计数
        self.current_epoch = 0

        # 触发阈值（误差率或f1下降等）
        self.error_rate_threshold = 0.03

        # 是否正在训练中，避免重复触发
        self.is_training = False

    def update_history(self, model_name, y_true_batch, y_pred_batch):
        """
        更新指定模型的预测历史
        """
        self.history[model_name]['y_true'].extend(y_true_batch)
        self.history[model_name]['y_pred'].extend(y_pred_batch)

    def compute_f1(self, y_true, y_pred):
        if len(y_true) == 0:
            return 0.0
        return f1_score(y_true, y_pred, average='macro')

    def compute_error_rate(self, y_true, y_pred):
        if len(y_true) == 0:
            return 0.0
        errors = np.sum(np.array(y_true) != np.array(y_pred))
        return errors / len(y_true)

    def record_fusion_metric(self):
        """
        计算当前融合模型的F1，加入时间窗口
        """
        y_true = list(self.history['fusion']['y_true'])
        y_pred = list(self.history['fusion']['y_pred'])
        f1 = self.compute_f1(y_true, y_pred)
        self.fusion_metrics_window.append(f1)

    def should_incremental_train(self):
        """
        判断是否触发增量训练：
        - 时间窗口满
        - 最近两个epoch的F1下降超过阈值 或 误差率超过阈值
        """
        if len(self.fusion_metrics_window) < self.window_size:
            return False

        # 简单示例：比较最近两个epoch的F1差值
        f1_diff = self.fusion_metrics_window[-2] - self.fusion_metrics_window[-1]

        # 误差率也可以作为触发条件
        y_true = list(self.history['fusion']['y_true'])
        y_pred = list(self.history['fusion']['y_pred'])
        error_rate = self.compute_error_rate(y_true, y_pred)

        # 触发条件示例：F1下降超过0.05 或 误差率超过阈值
        if f1_diff > 0.05 or error_rate > self.error_rate_threshold:
            return True
        return False

    def incremental_train(self, fusion_model, train_func, train_data, optimizer, scheduler, criterion, device, epochs=config.EPOCHS_Incremental):
        """
        触发融合模型的增量训练
        """
        if self.is_training:
            print("增量训练正在进行，跳过本次触发")
            return

        self.is_training = True
        print(f"Trigger incremental training for fusion model at epoch {self.current_epoch}")

        # train_func 是你定义的 train_fusion_layer 函数
        train_func(fusion_model, *train_data, epochs=epochs, device=device)

        self.is_training = False

    def step(self, fusion_model, train_func, train_data, optimizer, scheduler, criterion, device, epochs=config.EPOCHS_Incremental):
        """
        每个epoch结束后调用，更新状态，判断是否触发增量训练
        fusion_model: 融合模型实例
        train_func: 融合层训练函数
        train_data: 训练数据元组 (train_preds, train_labels)
        其他参数同训练函数
        """
        self.current_epoch += 1

        # 先记录当前融合模型的性能指标
        self.record_fusion_metric()

        # 判断是否触发增量训练
        if self.should_incremental_train():
            self.incremental_train(fusion_model, train_func, train_data, optimizer, scheduler, criterion, device, epochs=epochs)
        else:
            print(f"Epoch {self.current_epoch}: No incremental training triggered.")

    def get_weights(self):
        """
        如果需要，可以扩展为根据历史表现动态调整融合权重
        """
        # 这里简单返回均等权重
        w = 1.0 / len(self.model_names)
        return {m: w for m in self.model_names}


