import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
import random
from collections import defaultdict

import config
from utils import set_seed
from collections import Counter


class IoTDataProcessor:
    def __init__(self, data_dir, session_window=5, output_dir='processed_data', max_sequence_length=20, pad_value=0.0):
        self.data_dir = data_dir
        self.session_window = session_window  # 单位：毫秒
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.all_data = pd.DataFrame()
        self.label_encoder = LabelEncoder()
        self.max_sequence_length = max_sequence_length
        self.pad_value = pad_value
        self.scaler = StandardScaler()
        self.feature_mask = None
        self.sessions = {}

    def load_and_clean_data(self, max_per_class=2000, chunksize=10000):
        files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        if not files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        # ToN_IoT
        if config.DATASET == "NF_ToN_IoT":
            known_classes = [
                'Benign', 'backdoor', 'ddos', 'dos', 'injection', 'mitm',
                'password', 'ransomware', 'scanning', 'xss',
            ]
        elif config.DATASET == "NF_Bot_IoT":
            # Bot_IoT
            known_classes = [
                'Benign', 'Reconnaissance', 'DDoS', 'DoS', 'Theft',
            ]
        elif config.DATASET == "NF_CIC_IDS_2018":
            # CIC_IDS_2018
            known_classes = [
                'Benign', 'Bot', 'Brute Force -Web', 'Brute Force -XSS',
                'DDoS attack-HOIC', 'DDoS attack-LOIC-UDP',
                'DDoS attacks-LOIC-HTTP', 'DoS attacks-GoldenEye',
                'DoS attacks-Hulk', 'DoS attacks-SlowHTTPTest',
                'DoS attacks-Slowloris', 'FTP-BruteForce', 'Infiltration',
                'SQL Injection', 'SSH-Bruteforce'
            ]
        elif config.DATASET == "NF_UNSW_NB15":
            # UNSW_NB15
            known_classes = [
                'Benign', 'Analysis', 'Backdoor', 'DoS', 'Exploits',
                'Fuzzers', 'Generic', 'Reconnaissance', 'Shellcode', 'Worms'
            ]
        else:
            print("haven't the dataset")
            exit()



        known_classes_set = set(known_classes)
        class_counts = {cls: 0 for cls in known_classes}

        temp_file = os.path.join(self.data_dir, 'temp_sampled_data.csv')
        if os.path.exists(temp_file):
            os.remove(temp_file)

        for f in files:
            path = os.path.join(self.data_dir, f)
            print(f"Processing file: {f}")

            # 分块读取
            for chunk in pd.read_csv(path,
                                     # dtype=str, low_memory=False,
                                     on_bad_lines='skip', encoding='utf-8',
                                     chunksize=chunksize):
                # 过滤类别
                chunk = chunk.dropna(axis=0).drop_duplicates()
                chunk = chunk[chunk['Attack'].isin(known_classes_set)]

                sampled_chunks = []
                for cls in known_classes:
                    if class_counts[cls] >= max_per_class:
                        continue
                    cls_chunk = chunk[chunk['Attack'] == cls]
                    remain = max_per_class - class_counts[cls]
                    if len(cls_chunk) > 0:
                        s = cls_chunk.sample(n=min(len(cls_chunk), remain), random_state=42)
                        sampled_chunks.append(s)
                        class_counts[cls] += len(s)

                if sampled_chunks:
                    sampled_df = pd.concat(sampled_chunks, ignore_index=True)
                    # 追加写入临时文件，避免内存累积
                    if not os.path.exists(temp_file):
                        sampled_df.to_csv(temp_file, index=False, mode='w', encoding='utf-8')
                    else:
                        sampled_df.to_csv(temp_file, index=False, mode='a', header=False, encoding='utf-8')

                if all(count >= max_per_class for count in class_counts.values()):
                    print("所有类别达到采样上限，停止读取更多文件。")
                    break

            if all(count >= max_per_class for count in class_counts.values()):
                break

        if os.path.exists(temp_file):
            self.all_data = pd.read_csv(temp_file, dtype=str, encoding='utf-8')
            print(f"数据加载完成，样本数: {len(self.all_data)}")
            os.remove(temp_file)  # 读取后删除临时文件
        else:
            print("未加载到有效数据。")

    def preprocess_data(self):
        numeric_cols = [
            'FLOW_DURATION_MILLISECONDS', 'IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS',
            'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
            'DURATION_IN', 'DURATION_OUT',
            'MIN_TTL', 'MAX_TTL',
            'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT',
            'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN',
            'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES',
            'RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS',
            'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS',
            'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT',
            'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES',
            'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES',
            'NUM_PKTS_1024_TO_1514_BYTES',
            'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT',
            'ICMP_TYPE', 'ICMP_IPV4_TYPE',
            'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER'
        ]
        port_cols = ['L4_SRC_PORT', 'L4_DST_PORT']
        proto_cols = ['PROTOCOL', 'L7_PROTO', 'TCP_FLAGS']

        # self.all_data = self.all_data.drop(port_cols, axis=1)
        self.all_data = self.all_data.dropna(axis=0).drop_duplicates()

        # 转换为数值
        numeric_cols = list(set(self.all_data.columns) - {'IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'Label', 'Attack'})
        # self.all_data[numeric_cols] = self.all_data[numeric_cols].clip(0, 1e6)
        max_float32 = np.finfo(np.float32).max
        min_float32 = np.finfo(np.float32).min
        self.all_data[numeric_cols] = self.all_data[numeric_cols].replace([np.inf], max_float32)
        self.all_data[numeric_cols] = self.all_data[numeric_cols].replace([-np.inf], min_float32)
        self.all_data[numeric_cols] = self.all_data[numeric_cols].apply(pd.to_numeric, errors='coerce').clip(lower=min_float32, upper=max_float32).astype(np.float32)


        from sklearn.preprocessing import StandardScaler
        self.all_data[numeric_cols] = StandardScaler(copy=False).fit_transform(self.all_data[numeric_cols])
        # self.all_data[port_cols] = self.all_data[port_cols].apply(pd.to_numeric, errors='coerce').astype(np.int32)
        # self.all_data[proto_cols] = self.all_data[proto_cols].apply(pd.to_numeric, errors='coerce').astype(np.float32)

        # for col in ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'Attack']:
        #     self.all_data[col] = self.all_data[col].fillna('unknown').astype('category')

        self.all_data['Attack'] = self.label_encoder.fit_transform(self.all_data['Attack'])
        self.benign_index = self.label_encoder.transform(['Benign'])[0]
        print("数据预处理完成。")

    def create_sessions(self):

        def assign_ts(group):
            group = group.reset_index(drop=True)
            group['pseudo_ts'] = pd.to_datetime('2023-01-01') + pd.to_timedelta(group.index * 1.0, unit='s')
            return group

        self.all_data = self.all_data.groupby('IPV4_SRC_ADDR', observed=False, group_keys=False).apply(
            assign_ts).reset_index(drop=True)

        # 生成伪时间戳
        self.all_data = self.generate_pseudo_timestamps(self.all_data, delta_seconds=1.0)

        # 按伪时间戳划分窗口
        self.all_data['window_id'] = (self.all_data.groupby('IPV4_SRC_ADDR', observed=False)['pseudo_ts']
        .transform(
            lambda x: ((x - x.min()).dt.total_seconds() // self.session_window).astype(int)))

        grouped = self.all_data.groupby(['IPV4_SRC_ADDR', 'window_id'], observed=False)

        # 多进程方案，调用类的静态方法，避免pickle错误
        with ProcessPoolExecutor(max_workers=16) as executor:
            sessions = list(executor.map(IoTDataProcessor._process_group_with_pseudo_ts, list(grouped)))

        sessions = {k: v for k, v in sessions if not v.empty}
        print(f"创建会话完成，有效会话数: {len(sessions)}")
        self.sessions = sessions
        return sessions

        # 多线程方案（注释）
        # with ThreadPoolExecutor(max_workers=32) as executor:
        #     sessions = list(executor.map(IoTDataProcessor._process_group_with_pseudo_ts, list(grouped)))
        #
        # sessions = {k: v for k, v in sessions if not v.empty}
        # print(f"创建会话完成，有效会话数: {len(sessions)}")
        # self.sessions = sessions
        # return sessions

    def sample_sessions_by_class(self, max_sessions_per_class=1000):
        # 统计每个会话的标签
        session_labels = {}
        for sid, df in self.sessions.items():
            if 'Attack' in df.columns:
                session_labels[sid] = df['Attack'].mode()[0]
            else:
                session_labels[sid] = -1  # 无标签或异常

        # 按类别收集会话ID
        class_sessions = defaultdict(list)
        for sid, label in session_labels.items():
            class_sessions[label].append(sid)

        # 对每个类别采样会话
        sampled_sessions = []
        for label, sids in class_sessions.items():
            if len(sids) > max_sessions_per_class:
                sampled = random.sample(sids, max_sessions_per_class)
            else:
                sampled = sids
            sampled_sessions.extend(sampled)

        print(f"采样后总会话数: {len(sampled_sessions)}")
        sampled_labels = [session_labels[sid] for sid in sampled_sessions]
        label_counts = Counter(sampled_labels)

        # 映射数字标签到类别名
        named_label_counts = {}
        for label, count in label_counts.items():
            if label == -1:
                class_name = "未知类别"
            else:
                class_name = self.label_encoder.classes_[label]
            named_label_counts[class_name] = count

        print("采样后类别分布:", named_label_counts)

        # 构建采样后的sessions字典
        sampled_sessions_dict = {sid: self.sessions[sid] for sid in sampled_sessions}

        return sampled_sessions_dict


    @staticmethod
    def safe_timestamp(x):
        if pd.isna(x):
            return 0.0
        else:
            return x.timestamp()

    @staticmethod
    def generate_pseudo_timestamps(df, delta_seconds=1.0):
        # 按IP分组，给每条流分配伪时间戳，假设每条流间隔delta_seconds秒
        def assign_ts(group):
            group = group.reset_index(drop=True)
            group['pseudo_ts'] = pd.to_datetime('2023-01-01') + pd.to_timedelta(group.index * delta_seconds, unit='s')
            return group

        df = df.groupby('IPV4_SRC_ADDR', observed=False).apply(assign_ts).reset_index(drop=True)
        return df

    @staticmethod
    def _process_group_with_pseudo_ts(group):
        (src_ip, window_id), df = group
        df = df.reset_index(drop=True)
        # 使用伪时间戳作为ts
        if 'pseudo_ts' in df.columns:
            df['ts'] = df['pseudo_ts']
        else:
            df['ts'] = pd.to_datetime(df.index, unit='s')

        ts_min = df['ts'].min()
        ts_max = df['ts'].max()
        start = ts_min.strftime('%Y%m%d%H%M%S') if pd.notna(ts_min) else '00000000000000'
        end = ts_max.strftime('%Y%m%d%H%M%S') if pd.notna(ts_max) else '00000000000000'
        session_id = f"{src_ip}_{window_id}_{start}_{end}"
        return session_id, df.drop(columns=['group_time', 'window_id', 'pseudo_ts'], errors='ignore')


    @staticmethod
    def _process_single_sequence(sequence, max_sequence_length=20, pad_value=0.0):
        seq_len = len(sequence)
        if seq_len > max_sequence_length:
            start = (seq_len - max_sequence_length) // 2
            processed = sequence[start:start + max_sequence_length]
            mask = np.ones(max_sequence_length, dtype=np.float32)
        else:
            pad_before = (max_sequence_length - seq_len) // 2
            pad_after = max_sequence_length - seq_len - pad_before
            processed = np.pad(sequence,
                               ((pad_before, pad_after), (0, 0)),
                               mode='constant',
                               constant_values=pad_value)
            mask = np.concatenate([np.zeros(pad_before), np.ones(seq_len), np.zeros(pad_after)]).astype(np.float32)
        return processed, mask



    @staticmethod
    def _construct_node_features(session_df, nodes):
        # 1. 数值特征一次groupby聚合多种统计量
        num_fields = [
            'FLOW_DURATION_MILLISECONDS', 'IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS',
            'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
            'DURATION_IN', 'DURATION_OUT',
            'MIN_TTL', 'MAX_TTL',
            'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT',
            'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN',
            'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES',
            'RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS',
            'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS',
            'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT',
            'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES',
            'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES',
            'NUM_PKTS_1024_TO_1514_BYTES',
            'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT',
            'ICMP_TYPE', 'ICMP_IPV4_TYPE',
            'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER'
        ]
        num_fields = [f for f in num_fields if f in session_df.columns and pd.api.types.is_numeric_dtype(session_df[f])]

        # 一次groupby计算sum, mean, max, min
        agg_funcs = ['sum', 'mean', 'max', 'min']
        agg_num = session_df.groupby('IPV4_SRC_ADDR', observed=False)[num_fields].agg(agg_funcs)
        # flatten multiindex columns
        agg_num.columns = ['_'.join(col) for col in agg_num.columns]
        agg_num = agg_num.dropna(axis=0)

        # 2. 类别特征处理，改为Label Encoding数值
        if 'PROTOCOL' in session_df.columns:
            protocol_map = {k: v for v, k in enumerate(sorted(session_df['PROTOCOL'].unique()))}
            protocol_series = session_df['PROTOCOL'].map(protocol_map).fillna(0).astype(int)
            protocol_df = pd.DataFrame({'IPV4_SRC_ADDR': session_df['IPV4_SRC_ADDR'], 'PROTOCOL_ENC': protocol_series})
            cat_feats_df = protocol_df.groupby('IPV4_SRC_ADDR', observed=False)['PROTOCOL_ENC'].mean().to_frame()
        else:
            cat_feats_df = pd.DataFrame()

        # 3. 时间特征批量计算
        session_df['ts'] = pd.to_datetime(session_df['ts'])
        min_ts = session_df['ts'].min()
        session_df['ts'] = session_df['ts'].fillna(min_ts)

        first_seen = session_df.groupby('IPV4_SRC_ADDR', observed=False)['ts'].min().apply(
            IoTDataProcessor.safe_timestamp)
        last_seen = session_df.groupby('IPV4_SRC_ADDR', observed=False)['ts'].max().apply(
            IoTDataProcessor.safe_timestamp)
        active_duration = last_seen - first_seen
        first_seen_norm = first_seen - first_seen.min()
        last_seen_norm = last_seen - first_seen.min()

        time_df = pd.DataFrame({
            'first_seen_norm': first_seen_norm,
            'last_seen_norm': last_seen_norm,
            'active_duration': active_duration
        })

        # 4. 度数计算，避免重复groupby
        out_degree = session_df.groupby('IPV4_SRC_ADDR', observed=False).size()
        in_degree = session_df.groupby('IPV4_DST_ADDR', observed=False).size()
        in_degree = in_degree.reindex(nodes, fill_value=0)
        out_degree = out_degree.reindex(nodes, fill_value=0)
        total_degree = in_degree + out_degree

        degree_df = pd.DataFrame({
            'out_degree': out_degree,
            'in_degree': in_degree,
            'total_degree': total_degree
        })

        # 5. 合并所有特征
        feat_df = agg_num
        if not cat_feats_df.empty:
            feat_df = feat_df.join(cat_feats_df, how='outer')
        feat_df = feat_df.join(time_df, how='outer')
        feat_df = feat_df.join(degree_df, how='outer')
        feat_df = feat_df.fillna(0)

        # 6. 构造节点特征字典
        node_feats = {}
        for node in nodes:
            if node in feat_df.index:
                node_feats[node] = feat_df.loc[node].values.astype(np.float32)
            else:
                node_feats[node] = np.zeros(feat_df.shape[1], dtype=np.float32)

        return node_feats

    @staticmethod
    def _process_single_session(args):
        sid, df = args

        TS_FEATURES = [
            'IN_BYTES', 'OUT_BYTES', 'FLOW_DURATION_MILLISECONDS',
            'IN_PKTS', 'OUT_PKTS', 'RETRANSMITTED_IN_BYTES',
            'TCP_FLAGS', 'PROTOCOL'
        ]
        STATS_FEATURES = [
            'IN_BYTES', 'OUT_BYTES', 'FLOW_DURATION_MILLISECONDS',
            'IN_PKTS', 'OUT_PKTS', 'RETRANSMITTED_IN_BYTES'
        ]

        df['ts'] = pd.to_datetime(df['ts'])
        df = df.sort_values('ts')
        min_ts = df['ts'].min()
        df['ts'] = df['ts'].fillna(min_ts)

        session_start = min_ts
        session_end = df['ts'].max()

        nodes = pd.unique(np.concatenate([df['IPV4_SRC_ADDR'], df['IPV4_DST_ADDR']])).tolist()

        # 使用优化后的节点特征构造函数
        node_feats = IoTDataProcessor._construct_node_features(df, nodes)

        # 合并边的统计信息，避免多次groupby
        edges_agg = df.groupby(['IPV4_SRC_ADDR', 'IPV4_DST_ADDR'], observed=False).agg(
            frequency=('IPV4_SRC_ADDR', 'size'),
            byte_volume=('IN_BYTES', 'sum'),
            avg_duration=('FLOW_DURATION_MILLISECONDS', 'mean'),
            proto_diversity=('PROTOCOL', 'nunique'),
            port_diversity=('L4_DST_PORT', 'nunique'),
            first_seen=('ts', 'min'),
            last_seen=('ts', 'max')
        ).reset_index()

        edges_agg['temporal_span'] = (edges_agg['last_seen'] - edges_agg['first_seen']).dt.total_seconds()
        edges_agg['first_occurrence'] = edges_agg['first_seen'].apply(IoTDataProcessor.safe_timestamp)
        edges_agg['last_occurrence'] = edges_agg['last_seen'].apply(IoTDataProcessor.safe_timestamp)

        processed_edges = {
            (src, dst): {
                'frequency': freq,
                'byte_volume': byte_vol,
                'avg_duration': avg_dur,
                'proto_diversity': proto_div,
                'port_diversity': port_div,
                'temporal_span': temp_span,
                'first_occurrence': first_occ,
                'last_occurrence': last_occ
            }
            for src, dst, freq, byte_vol, avg_dur, proto_div, port_div, temp_span, first_occ, last_occ in zip(
                edges_agg['IPV4_SRC_ADDR'], edges_agg['IPV4_DST_ADDR'], edges_agg['frequency'],
                edges_agg['byte_volume'],
                edges_agg['avg_duration'], edges_agg['proto_diversity'], edges_agg['port_diversity'],
                edges_agg['temporal_span'],
                edges_agg['first_occurrence'], edges_agg['last_occurrence']
            )
        }

        graph_data = {
            'metadata': {
                'session_start': session_start.timestamp(),
                'session_end': session_end.timestamp(),
                'primary_src_ip': df['IPV4_SRC_ADDR'].mode()[0]
            },
            'nodes': nodes,
            'edges': processed_edges,
            'node_features': node_feats
        }

        ts_values = df[TS_FEATURES].values
        processed_ts, ts_mask = IoTDataProcessor._process_single_sequence(ts_values, max_sequence_length=20,
                                                                          pad_value=0.0)

        stats_features = []
        for col in STATS_FEATURES:
            stats = df[col].agg(['mean', 'std', 'min', 'max', 'sum'])
            stats_features.extend([
                stats['mean'], stats['std'],
                stats['max'] - stats['min'],
                stats['sum']
            ])
        stats_features.append(df['PROTOCOL'].mode()[0])
        stats_features.append(df['TCP_FLAGS'].nunique())

        tabular_data = np.nan_to_num(np.array(stats_features, dtype=np.float32))

        # 转换类别字段为整数类型（时序数据）
        processed_ts[:, 6] = processed_ts[:, 6].astype(np.int64)  # TCP_FLAGS
        processed_ts[:, 7] = processed_ts[:, 7].astype(np.int64)  # PROTOCOL

        return sid, graph_data, processed_ts, ts_mask, tabular_data

    def collect_all_node_features(self, sessions):
        """
        遍历所有会话，收集所有节点特征矩阵，返回合并后的矩阵和对应的节点列表及会话ID列表
        """
        all_feats = []
        all_nodes = []
        all_session_ids = []
        for sid, df in sessions.items():
            nodes = pd.unique(np.concatenate([df['IPV4_SRC_ADDR'], df['IPV4_DST_ADDR']])).tolist()
            node_feats = IoTDataProcessor._construct_node_features(df, nodes)
            feats_matrix = np.stack([node_feats[n] for n in nodes])
            all_feats.append(feats_matrix)
            all_nodes.append(nodes)
            all_session_ids.append(sid)
        all_feats_concat = np.vstack(all_feats)
        return all_feats_concat, all_nodes, all_session_ids

    def apply_global_node_feature_processing(self, all_feats_concat):
        """
        计算全局均值、标准差，剔除零方差列，返回处理后的矩阵和保留的列索引
        """
        mean = np.mean(all_feats_concat, axis=0)
        std = np.std(all_feats_concat, axis=0)

        # 过滤NaN和inf
        mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
        std = np.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0)

        zero_std_cols = np.where(std < 1e-8)[0]  # 用阈值判断零方差

        feats_processed = np.delete(all_feats_concat, zero_std_cols, axis=1)
        mean = np.delete(mean, zero_std_cols)
        std = np.delete(std, zero_std_cols)

        feats_processed = (feats_processed - mean) / (std + 1e-6)
        return feats_processed, mean, std, zero_std_cols

    def reconstruct_node_features(self, all_feats_processed, all_nodes, all_session_ids, zero_std_cols):
        """
        根据处理后的矩阵和节点列表，重建每个会话的node_feats字典，剔除零方差列后特征维度一致
        """
        node_feats_dict = {}
        start_idx = 0
        for nodes, sid in zip(all_nodes, all_session_ids):
            length = len(nodes)
            feats = all_feats_processed[start_idx:start_idx + length]
            start_idx += length
            node_feats = {}
            for i, node in enumerate(nodes):
                node_feats[node] = feats[i]
            node_feats_dict[sid] = node_feats
        return node_feats_dict

    def extract_features_in_batches(self, sessions, batch_size=200):
        session_items = list(sessions.items())
        n = len(session_items)

        graph_data_files = []
        timeseries_data_files = []
        temporal_masks_files = []
        tabular_data_files = []
        node_feats_files = []

        all_feats_list = []
        all_nodes_list = []
        all_session_ids = []

        for batch_idx in range(0, n, batch_size):
            batch = dict(session_items[batch_idx:batch_idx + batch_size])
            print(f"Processing batch {batch_idx // batch_size + 1} / {(n + batch_size - 1) // batch_size}")

            # 多线程方案
            # with ThreadPoolExecutor(max_workers=8) as executor:
            #     results = list(executor.map(IoTDataProcessor._process_single_session, batch.items()))

            # 多进程方案
            with ProcessPoolExecutor(max_workers=16) as executor:
                results = list(executor.map(IoTDataProcessor._process_single_session, batch.items()))

            graph_data = {}
            timeseries_data = {}
            temporal_masks = {}
            tabular_data = {}

            batch_feats_list = []
            batch_nodes_list = []
            batch_session_ids = []

            for sid, g, ts, mask, tab in results:
                graph_data[sid] = g
                timeseries_data[sid] = ts
                temporal_masks[sid] = mask
                tabular_data[sid] = tab

                nodes = g['nodes']
                node_feats = g['node_features']
                feats_matrix = np.stack([node_feats[n] for n in nodes])
                batch_feats_list.append(feats_matrix)
                batch_nodes_list.append(nodes)
                batch_session_ids.append(sid)

            # 保存该批节点特征，稍后用于全局标准化
            batch_feats_concat = np.vstack(batch_feats_list)
            node_feats_file = os.path.join(self.output_dir, f'node_feats_batch_{batch_idx // batch_size}.npy')
            np.save(node_feats_file, batch_feats_concat)
            node_feats_files.append(node_feats_file)

            # 保存该批的 graph_data 等
            graph_file = os.path.join(self.output_dir, f'graph_data_batch_{batch_idx // batch_size}.pkl')
            timeseries_file = os.path.join(self.output_dir, f'timeseries_data_batch_{batch_idx // batch_size}.pkl')
            temporal_mask_file = os.path.join(self.output_dir, f'temporal_masks_batch_{batch_idx // batch_size}.pkl')
            tabular_file = os.path.join(self.output_dir, f'tabular_data_batch_{batch_idx // batch_size}.pkl')

            with open(graph_file, 'wb') as f:
                pickle.dump(graph_data, f)
            with open(timeseries_file, 'wb') as f:
                pickle.dump(timeseries_data, f)
            with open(temporal_mask_file, 'wb') as f:
                pickle.dump(temporal_masks, f)
            with open(tabular_file, 'wb') as f:
                pickle.dump(tabular_data, f)

            graph_data_files.append(graph_file)
            timeseries_data_files.append(timeseries_file)
            temporal_masks_files.append(temporal_mask_file)
            tabular_data_files.append(tabular_file)

            all_feats_list.append(batch_feats_concat)
            all_nodes_list.append(batch_nodes_list)
            all_session_ids.append(batch_session_ids)

        # 合并所有节点特征，计算全局均值、标准差，剔除零方差列
        all_feats_concat = np.vstack(all_feats_list)
        all_feats_processed, mean, std, zero_std_cols = self.apply_global_node_feature_processing(all_feats_concat)

        # 分批重建节点特征并更新 graph_data 文件
        start_idx = 0
        for batch_idx, graph_file in enumerate(graph_data_files):
            batch_nodes = all_nodes_list[batch_idx]
            batch_session_ids = all_session_ids[batch_idx]
            batch_length = sum(len(nodes) for nodes in batch_nodes)

            batch_feats = all_feats_processed[start_idx:start_idx + batch_length]
            start_idx += batch_length

            # 重建节点特征字典
            node_feats_dict = {}
            pos = 0
            for nodes, sid in zip(batch_nodes, batch_session_ids):
                length = len(nodes)
                feats = batch_feats[pos:pos + length]
                pos += length
                node_feats = {}
                for i, node in enumerate(nodes):
                    node_feats[node] = feats[i]
                node_feats_dict[sid] = node_feats

            # 读取原 graph_data，替换节点特征，重新保存
            with open(graph_file, 'rb') as f:
                graph_data = pickle.load(f)
            for sid in graph_data.keys():
                graph_data[sid]['node_features'] = node_feats_dict[sid]
            with open(graph_file, 'wb') as f:
                pickle.dump(graph_data, f)

        # 合并所有批次数据，返回完整字典
        graph_data = {}
        timeseries_data = {}
        temporal_masks = {}
        tabular_data = {}

        for graph_file, ts_file, mask_file, tab_file in zip(graph_data_files, timeseries_data_files,
                                                            temporal_masks_files, tabular_data_files):
            with open(graph_file, 'rb') as f:
                graph_data.update(pickle.load(f))
            with open(ts_file, 'rb') as f:
                timeseries_data.update(pickle.load(f))
            with open(mask_file, 'rb') as f:
                temporal_masks.update(pickle.load(f))
            with open(tab_file, 'rb') as f:
                tabular_data.update(pickle.load(f))

        return graph_data, timeseries_data, temporal_masks, tabular_data

    # 你原来的 extract_features 函数可以改成调用这个新函数
    def extract_features(self, sessions):
        return self.extract_features_in_batches(sessions, batch_size=500)

    def align_data(self, graph_data, timeseries_data, temporal_masks, tabular_data):
        common_ids = set(graph_data) & set(timeseries_data) & set(tabular_data)
        print(f"对齐后的会话数: {len(common_ids)}")
        return (
            {k: graph_data[k] for k in common_ids},
            {k: timeseries_data[k] for k in common_ids},
            {k: temporal_masks[k] for k in common_ids},
            {k: tabular_data[k] for k in common_ids}
        )

    def extract_labels(self, session_ids):
        labels = {}
        for sid in session_ids:
            df = self.sessions.get(sid)
            if df is None or 'Attack' not in df.columns:
                labels[sid] = -1
                continue
            mode_nums = df['Attack'].mode()
            if len(mode_nums) > 1 and mode_nums[0] == self.benign_index:
                labels[sid] = mode_nums[1]
            else:
                labels[sid] = mode_nums[0]
            # labels[sid] = df['Attack'].mode()[0]
        return labels

    def save_data(self, graph_data, timeseries_data, temporal_masks, tabular_data, labels, prefix=''):
        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, f'{prefix}temporal_masks.pkl'), 'wb') as f:
            pickle.dump(temporal_masks, f)
        with open(os.path.join(self.output_dir, f'{prefix}graph_data.pkl'), 'wb') as f:
            pickle.dump(graph_data, f)
        with open(os.path.join(self.output_dir, f'{prefix}timeseries_data.pkl'), 'wb') as f:
            pickle.dump(timeseries_data, f)
        with open(os.path.join(self.output_dir, f'{prefix}tabular_data.pkl'), 'wb') as f:
            pickle.dump(tabular_data, f)
        with open(os.path.join(self.output_dir, f'{prefix}labels.pkl'), 'wb') as f:
            pickle.dump(labels, f)
        print(f"数据已保存到 {self.output_dir}")

    def run(self):
        self.load_and_clean_data(max_per_class=200000, chunksize=25000)
        if self.all_data.empty:
            print("无有效数据，退出。")
            return None, None, None, None, None, None

        self.preprocess_data()
        self.sessions = self.create_sessions()
        if not self.sessions:
            print("无有效会话，退出。")
            return None, None, None, None, None, None

        # 按会话采样，保证类别均衡且样本充足
        self.sessions = self.sample_sessions_by_class(max_sessions_per_class=5000) # 5000

        graph_data, timeseries_data, temporal_masks, tabular_data = self.extract_features(self.sessions)
        graph_data, timeseries_data, temporal_masks, tabular_data = self.align_data(
            graph_data, timeseries_data, temporal_masks, tabular_data)

        labels = self.extract_labels(list(graph_data.keys()))

        # 标准化表格数据
        all_tabular = np.vstack([tabular_data[k] for k in graph_data.keys()])
        self.feature_mask = ~np.all(all_tabular == all_tabular[0, :], axis=0)
        valid_tabular = all_tabular[:, self.feature_mask]
        self.scaler.fit(valid_tabular)
        for i, k in enumerate(graph_data.keys()):
            tabular_data[k] = self.scaler.transform(valid_tabular[i:i + 1, :]).flatten()

        self.save_data(graph_data, timeseries_data, temporal_masks, tabular_data, labels)
        return graph_data, timeseries_data, temporal_masks, tabular_data, labels, self.sessions


if __name__ == "__main__":
    set_seed(33067)
    dataset = config.DATASET
    session_window = config.SESSION_WINDOW
    data_dir = f'./dataset/{dataset}/data/'
    output_dir = f'{dataset}_processed_data_TimeWindow_{session_window}'
    processor = IoTDataProcessor(data_dir=data_dir, session_window=session_window, output_dir=output_dir)
    results = processor.run()

    if results[0] is None:
        print("处理失败，未生成有效数据。")
    else:
        graph_data, timeseries_data, temporal_masks, tabular_data, labels, raw_sessions = results
        # print("图数据示例:", list(graph_data.items())[:1])
        # print("时序数据示例:", list(timeseries_data.items())[:1])
        # print("时序掩码示例:", list(temporal_masks.items())[:1])
        # print("表格数据示例:", list(tabular_data.items())[:1])
        # print("标签数据示例:", list(labels.items())[:1])