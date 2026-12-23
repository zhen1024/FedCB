import torch
import os

from utils import *
from metrics import MetronAtK
import random
import copy
from data import UserItemRatingDataset
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
import torch.nn.functional as F
import numpy as np

class Engine(object):
    """Meta Engine for training & evaluating NCF model

    Note: Subclass should implement self.model !
    """

    def __init__(self, config):
        self.config = config  # model configuration
        self._metron = MetronAtK(top_k=10)
        self.server_model_param = {}
        self.client_model_params = {}
        self.cluster_model_param = {}
        self.identity = {}
        self.num_client_clusters = self.config['user_cluster']
        self.num_item_clusters = self.config['item_cluster']
        self.item_clusters = []
        self.temperature = self.config['cl_t']
        self.base_temperature = self.config['base_t']
        self.reg = self.config['reg']
        # implicit feedback
        self.crit = torch.nn.BCELoss()
        self.supcon_loss = 0
        self.mae = torch.nn.L1Loss()
        self.labels = torch.tensor([1,2])
        self.count = {}
        for i in range(self.config["num_users"]):
            self.count[i] = 0
        # ── NMI/聚类时序诊断: 逐轮记录 item 簇标签 ──
        self.item_clusters_history = []  # 每轮的 item_clusters (np.ndarray)
        # ── 相似度分布诊断: 逐 dump 轮记录相似度降序序列 ──
        self.sim_dist_history = []   # list of np.ndarray (降序相似度序列)
        self.sim_dist_rounds = []    # 对应轮次
        # ── 冷门 item 评估: 冷门 item 集合 (由 train.py 按 item 协同度 bottom 20% 设置) ──
        self.cold_item_set = set()
        # ── 语义社区边界: user_id -> community_id (服务器端由本地画像划分) ──
        self.user_community = None

    def _cal_cold_hit_ratio(self, top_k=10):
        """冷门 item 的 HR@K: 只统计 test item 为冷门的用户."""
        if not self.cold_item_set:
            return 0.0
        full = self._metron.subjects
        topk = full[full['rank'] <= top_k]
        hit = topk[topk['test_item'] == topk['item']]
        cold_users = full[full['test_item'].isin(self.cold_item_set)]['user'].unique()
        if len(cold_users) == 0:
            return 0.0
        cold_hit = hit[hit['test_item'].isin(self.cold_item_set)]
        return len(cold_hit) * 1.0 / len(cold_users)

    def set_user_community(self, user_community):
        """注入服务器根据客户端本地画像划分的社区映射 (冻结, 训练期只读).

        语义只限定"谁有资格交换", 不改变相似度公式与离群识别统计量.
        画像由客户端基于训练交互本地构建后上传；该流程减少原始交互暴露，
        但画像仍可能泄露兴趣信息，因此不将其表述为完整隐私保护机制。
        """
        self.user_community = user_community
        if user_community is not None:
            from collections import Counter
            sizes = Counter(user_community.values())
            logging.info(f'[SemCommunity] 注入用户社区: n_users={len(user_community)}, '
                         f'n_communities={len(sizes)}, sizes={sorted(sizes.values(), reverse=True)}')

    def _community_pool(self, anchor_user, candidates):
        """语义社区边界: 返回锚点所属社区内的候选用户 (未启用时返回全部候选).

        use_sem_community (MAD 边界) 与 use_comm_graph (社区内图) 都会消费社区映射,
        两者任一开启都应返回社区内候选 (否则 use_comm_graph 会退化成全局 KNN 全员聚合).
        """
        use_boundary = self.config.get('use_sem_community', 0) or self.config.get('use_comm_graph', 0)
        if not use_boundary or self.user_community is None:
            return list(candidates)
        comm = self.user_community.get(int(anchor_user))
        if comm is None:
            return list(candidates)
        return [u for u in candidates if self.user_community.get(int(u)) == comm]

    def diagnose_sim_distribution(self, round_user_params, participants, item_clusters, round_id):
        """诊断: 随机锚点 + 随机 item 簇, 计算"锚点 vs 所有用户"的相似度降序序列,
        并统计分布形状 (是否有断崖 / 多峰 / 平滑).

        复用 cab_cluster 的相似度计算 (逐 item cosine 求和), 但不做聚合.
        统计量:
          - n, min, max, mean, std
          - 最大相邻差位置 (断崖候选) 及其相对中位数相邻差的倍数
          - 谱二分 eigengap / rel_gap
          - HDBSCAN 簇数 + 噪声比 + 最大簇占比
        """
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        sims = {}
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices], dim=1)
            sims[u] = torch.sum(similarity).item()
        vals = np.array(sorted(sims.values(), reverse=True), dtype=np.float64)
        n = len(vals)
        diffs = np.abs(np.diff(vals))
        med_diff = float(np.median(diffs)) if len(diffs) > 0 else 0.0
        max_diff_idx = int(np.argmax(diffs)) if len(diffs) > 0 else -1
        max_diff = float(diffs[max_diff_idx]) if len(diffs) > 0 else 0.0
        # 谱二分 (复用 _spectral_cut 的 eigengap 计算, 但只取统计量)
        _, eigengap, rel_gap = self._spectral_cut(list(sims.keys()), vals)
        # HDBSCAN 统计
        n_clusters = 0
        n_noise = 0
        max_frac = 0.0
        try:
            import hdbscan as hdbscan_mod
            if hdbscan_mod is not None and n >= 2:
                cl = hdbscan_mod.HDBSCAN(min_cluster_size=min(30, n), min_samples=1)
                lab = cl.fit_predict(vals.reshape(-1, 1))
                n_noise = int((lab == -1).sum())
                counts = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([])
                n_clusters = len(counts)
                max_frac = float(counts.max() / n) if len(counts) > 0 else 0.0
        except Exception:
            pass
        self.sim_dist_history.append(vals)
        self.sim_dist_rounds.append(round_id)
        logging.info(f'  [SIM-DIST] R{round_id:3d} | n={n} mean={vals.mean():.3f} std={vals.std():.3f} '
                     f'min={vals.min():.3f} max={vals.max():.3f}')
        logging.info(f'  [SIM-DIST] R{round_id:3d} | max_gap@{max_diff_idx}({max_diff_idx}/{n}) '
                     f'gap={max_diff:.3f} gap/med={max_diff/(med_diff+1e-12):.1f}x')
        logging.info(f'  [SIM-DIST] R{round_id:3d} | spectral eigengap={eigengap:.4f} rel_gap={rel_gap:.4f}')
        logging.info(f'  [SIM-DIST] R{round_id:3d} | hdbscan n_clusters={n_clusters} noise={n_noise} '
                     f'max_frac={max_frac:.3f}')

    def instance_user_train_loader(self, user_train_data):
        """instance a user's train loader."""
        dataset = UserItemRatingDataset(user_tensor=torch.LongTensor(user_train_data[0]),
                                        item_tensor=torch.LongTensor(user_train_data[1]),
                                        target_tensor=torch.FloatTensor(user_train_data[2]))
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)

    def fed_train_single_batch(self, model_client, batch_data, optimizers, labels):
        """train a batch and return an updated model."""
        _, items, ratings = batch_data[0], batch_data[1], batch_data[2]
        ratings = ratings.float()

        if self.config['use_cuda'] is True:
            items, ratings = items.cuda(), ratings.cuda()
            labels = labels.cuda()

        optimizer, optimizer_i = optimizers
        # update score function.
        optimizer.zero_grad()
        ratings_pred,supcon = model_client(items,labels)
       
        loss = self.crit(ratings_pred.view(-1), ratings)
        loss = loss + self.reg * supcon
        loss.backward()
        optimizer.step()
       
        # update item embedding.
        optimizer_i.zero_grad()
        ratings_pred, supcon= model_client(items,labels)
    
        
        loss_i = self.crit(ratings_pred.view(-1), ratings)
        loss_i = loss_i + self.reg * supcon
        loss_i.backward()
        optimizer_i.step()
    
        return model_client, loss_i.item()
    
    def aggregate_clients_params(self, round_user_params):
        """receive client models' parameters in a round, aggregate them and store the aggregated result for server."""
        # aggregate item embedding and score function via averaged aggregation.
        t = 0
        for user in round_user_params.keys():
            user_params = round_user_params[user]
            if t == 0:
                self.server_model_param = copy.deepcopy(user_params)
            else:
                for key in user_params.keys():
                    self.server_model_param[key].data += user_params[key].data
            t += 1
        for key in self.server_model_param.keys():
            self.server_model_param[key].data = self.server_model_param[key].data / len(round_user_params)

    def compute_cluster(self,  neighborhood_users,round_user_params):
        len_cluster = 0
        center_cluster = copy.deepcopy(round_user_params[neighborhood_users[0]]['embedding_item.weight'])
        for user_id in neighborhood_users:
            if len_cluster == 0:
                center_cluster.data = round_user_params[user_id]['embedding_item.weight'].data
                len_cluster += 1
            else:
                center_cluster.data += round_user_params[user_id]['embedding_item.weight'].data
                len_cluster += 1
        center_cluster.data = center_cluster.data/len_cluster
        return center_cluster
    
    def find_elbow(self, data,round_id):
        """Find the elbow point in a dataset."""
        # Compute coordinates of the line connecting the first and last point
        n_points = len(data)
        all_coords = np.vstack((range(n_points), data)).T
        first_point = all_coords[0]
        line_vec = all_coords[-1] - all_coords[0]
        line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))
        vec_from_first = all_coords - first_point
        scalar_prod = np.sum(vec_from_first * np.tile(line_vec_norm, (n_points, 1)), axis=1)
        vec_line = np.outer(scalar_prod, line_vec_norm)
        vec_to_line = vec_from_first - vec_line
        
        # Compute distance to line (L2 norm)
        dist_to_line = np.sqrt(np.sum(vec_to_line ** 2, axis=1))
        elbow_index = np.argmax(dist_to_line)
        return elbow_index

    def cab_cluster(self, round_user_params,participants,item_clusters,round_id):
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}
      
        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices],dim=1)
            user_similarity[u] = torch.sum(similarity).item()
        sorted_similarities = dict(sorted(user_similarity.items(), key=lambda item: item[1], reverse=True))
        # Find the elbow point based on the sorted values
        elbow_index = self.find_elbow(list(sorted_similarities.values()),round_id)
        big_values = list(sorted_similarities.keys())[:elbow_index+1]
        
        if len(big_values) > 0:
            center_cluster1 = self.compute_cluster(big_values,round_user_params)
            for user_id in big_values: 
                self.count[user_id] += 1 
                self.client_model_params[user_id]['embedding_item.weight'].data= copy.deepcopy(center_cluster1.data).cuda()

    def cab_topk_cluster(self, round_user_params, participants, item_clusters, round_id):
        """CAB 骨架 + top-k 切分: 逐字复制 cab_cluster, 只把 elbow 切分换成 top-k.

        保留: item 聚类第一层 (co-clustering) + 逐 item 对齐的局部相似度 +
              组内整表平均 + 整表覆写.
        替换: elbow 切分 → 取相似度 top-k 个用户进组 (降覆盖、可复现).

        Args:
            round_user_params: dict user -> params (含 embedding_item.weight [N, D])
            participants: 本轮参与用户
            item_clusters: item KMeans 簇标签 (co-clustering 第一层)
            round_id: 当前轮次
        """
        topk_k = self.config.get('cab_topk_k', 20)
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}

        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices],dim=1)
            user_similarity[u] = torch.sum(similarity).item()
        sorted_similarities = dict(sorted(user_similarity.items(), key=lambda item: item[1], reverse=True))
        # top-k 切分 (替换 elbow): 只取相似度最高的 top-k 个用户进组
        k = min(topk_k, len(sorted_similarities))
        big_values = list(sorted_similarities.keys())[:k]

        if len(big_values) > 0:
            center_cluster1 = self.compute_cluster(big_values,round_user_params)
            for user_id in big_values:
                self.count[user_id] += 1
                self.client_model_params[user_id]['embedding_item.weight'].data= copy.deepcopy(center_cluster1.data).cuda()

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [CAB-topk] R{round_id:3d} | k={topk_k} | group_size={len(big_values)} | cluster={selected_item_cluster}')

    def cab_spectral_cluster(self, round_user_params, participants, item_clusters, round_id):
        """CAB 骨架 + 谱聚类切分 (路径图谱二分).

        保留: item 聚类第一层 (co-clustering) + 逐 item 对齐局部相似度 +
              组内整表平均 + 整表覆写.
        替换: elbow 切分 → 将一维相似度序列建模为路径图, 用拉普拉斯矩阵的
              Fiedler 向量 (第二特征向量) 做谱二分, 保留相似度均值更高的主体簇.

        谱二分性质: 对一维路径图, Fiedler 向量符号单调, 二分等价于"找最小割",
              即切在主体与离群尾巴之间的最大相似度落差处. 同时记录谱间隙
              (eigengap = λ3 - λ2) 供离线诊断"二分是否显著".
        """
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}

        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices],dim=1)
            user_similarity[u] = torch.sum(similarity).item()

        sorted_items = sorted(user_similarity.items(), key=lambda item: -item[1])
        users = [u for u, s in sorted_items]
        sims = np.array([s for u, s in sorted_items], dtype=np.float64)  # 降序
        n = len(sims)
        big_values, eigengap, rel_gap = self._spectral_cut(users, sims)

        if len(big_values) > 0:
            center_cluster1 = self.compute_cluster(big_values,round_user_params)
            for user_id in big_values:
                self.count[user_id] += 1
                self.client_model_params[user_id]['embedding_item.weight'].data= copy.deepcopy(center_cluster1.data).cuda()

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [CAB-spectral] R{round_id:3d} | group_size={len(big_values)}/{n} '
                         f'| eigengap={eigengap:.4f} rel_gap={rel_gap:.3f} | cluster={selected_item_cluster}')

    def _spectral_cut(self, users, sims):
        """一维相似度序列的路径图谱二分.

        边权 w_i = exp(-(sim_i - sim_{i+1})^2 / (2σ^2)), σ 取相邻差的中位数 (数据自适应).
        返回 (big_values, eigengap, rel_gap):
          - big_values: 保留的"主体"用户 (相似度均值更高的一侧)
          - eigengap:   λ3 - λ2 (二分 vs 三分的显著性)
          - rel_gap:    eigengap / λ2 (相对谱间隙, 用于离线判断二分是否显著)
        """
        n = len(sims)
        if n < 2:
            return list(users), 0.0, 0.0
        diffs = np.abs(np.diff(sims))
        sigma = float(np.median(diffs)) if np.median(diffs) > 1e-8 else 1.0
        # 路径图拉普拉斯 (三对角)
        W = np.zeros((n, n), dtype=np.float64)
        for i in range(n - 1):
            w = np.exp(-(diffs[i] ** 2) / (2.0 * sigma ** 2))
            W[i, i + 1] = w
            W[i + 1, i] = w
        D = np.diag(W.sum(axis=1))
        L = D - W
        eigvals, eigvecs = np.linalg.eigh(L)
        lam2 = eigvals[1]
        lam3 = eigvals[2] if n > 2 else lam2
        fiedler = eigvecs[:, 1]
        eigengap = float(lam3 - lam2)
        rel_gap = eigengap / (lam2 + 1e-12)

        mask = fiedler >= 0.0
        if mask.all() or (~mask).all():
            # 退化: 符号全同 (数值上全在一侧), 全保留
            return list(users), eigengap, rel_gap
        g0 = sims[mask].mean()
        g1 = sims[~mask].mean()
        keep = mask if g0 >= g1 else ~mask
        big_idx = np.where(keep)[0]
        big_values = [users[i] for i in big_idx]
        return big_values, eigengap, rel_gap

    def cab_hdbscan_cluster(self, round_user_params, participants, item_clusters, round_id):
        """CAB 骨架 + HDBSCAN 密度切分.

        保留: item 聚类第一层 (co-clustering) + 逐 item 对齐局部相似度 +
              组内整表平均 + 整表覆写.
        替换: elbow 切分 → 用 HDBSCAN 对一维相似度做密度聚类, 低密度离群尾巴
              被判为噪声, 保留相似度均值最高的高密度主体簇.
              min_cluster_size 是 HDBSCAN 的固有参数 (小于该大小的簇视为噪声),
              天然防止"极端小簇"或"拦腰砍".
        """
        min_cs = self.config.get('hdbscan_min_cluster_size', 30)
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}

        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices],dim=1)
            user_similarity[u] = torch.sum(similarity).item()

        sorted_items = sorted(user_similarity.items(), key=lambda item: -item[1])
        users = [u for u, s in sorted_items]
        sims = np.array([s for u, s in sorted_items], dtype=np.float64)
        n = len(sims)

        try:
            import hdbscan as hdbscan_mod
        except ImportError:
            hdbscan_mod = None

        n_clusters_found = 0
        n_noise = 0
        if hdbscan_mod is not None and n >= 2:
            clusterer = hdbscan_mod.HDBSCAN(min_cluster_size=min(min_cs, n), min_samples=1)
            labels = clusterer.fit_predict(sims.reshape(-1, 1))
            valid = set(labels.tolist()) - {-1}
            n_clusters_found = len(valid)
            n_noise = int((labels == -1).sum())
            if not valid:
                # 全部被判为噪声 → 全保留 (无结构不切)
                big_values = list(users)
            else:
                best_c = max(valid, key=lambda c: sims[labels == c].mean())
                big_idx = np.where(labels == best_c)[0]
                big_values = [users[i] for i in big_idx]
        else:
            big_values = list(users)

        if len(big_values) > 0:
            center_cluster1 = self.compute_cluster(big_values,round_user_params)
            for user_id in big_values:
                self.count[user_id] += 1
                self.client_model_params[user_id]['embedding_item.weight'].data= copy.deepcopy(center_cluster1.data).cuda()

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [CAB-hdbscan] R{round_id:3d} | min_cs={min_cs} | group_size={len(big_values)}/{n} '
                         f'| n_clusters={n_clusters_found} n_noise={n_noise} | cluster={selected_item_cluster}')

    def cab_quantile_cluster(self, round_user_params, participants, item_clusters, round_id):
        """CAB 骨架 + 固定分位切分 (替换 elbow).

        保留: item 聚类第一层 + 逐 item 对齐局部相似度 + 组内整表平均 + 整表覆写.
        替换: elbow 切分 → 保留相似度前 keep_ratio 的用户进组 (确定性、稳定、尺度无关).

        keep_ratio 的因果含义: 每轮进组比例 = keep_ratio, 因此每用户 100 轮被纳入
        的平均次数 count ≈ keep_ratio × num_round. 默认 0.92 锚定 CAB 实测 count≈92,
        用于在大 lr 下保持"大面积平均"的正则化, 消除本地过拟合.
        """
        keep_ratio = self.config.get('keep_ratio', 0.92)
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}

        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in round_user_params.keys():
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices],dim=1)
            user_similarity[u] = torch.sum(similarity).item()

        sorted_items = sorted(user_similarity.items(), key=lambda item: -item[1])
        n = len(sorted_items)
        keep = max(1, int(round(keep_ratio * n)))
        big_values = [u for u, s in sorted_items[:keep]]

        if len(big_values) > 0:
            center_cluster1 = self.compute_cluster(big_values,round_user_params)
            for user_id in big_values:
                self.count[user_id] += 1
                self.client_model_params[user_id]['embedding_item.weight'].data= copy.deepcopy(center_cluster1.data).cuda()

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [CAB-quantile] R{round_id:3d} | keep_ratio={keep_ratio} | group_size={len(big_values)}/{n} '
                         f'| cluster={selected_item_cluster}')

    def cab_trimmed_cluster(self, round_user_params, participants, item_clusters, round_id):
        """CAB 骨架 + 鲁棒离群识别 (trimmed mean) + 可选软语义社区边界.

        保留: item 聚类第一层 + 单簇逐 item 对齐局部相似度 + 组内整表平均 + 整表覆写.
        替换: elbow 切分 → 用稳健统计离群准则自动识别"与锚点不相似的离群用户"并剔除,
              只对主体(非离群用户)做平均.

        离群准则 (cut_method):
          - tukey: 阈值 = Q1 - 1.5*IQR  (Tukey 1977 箱线图法, 1.5 为标准常数)
          - mad:   阈值 = median - k*MAD (Hampel 1974, k 默认 2.5)
        离群比例由数据自适应确定, 无预设超参. 离群准则自带崩溃点性质, 构成
        trimmed mean 的理论依据.

        语义社区边界 (use_sem_community):
          - 硬边界 (sem_community_lambda=1.0, 默认): 锚点只与同社区用户交换 (原逻辑).
          - 软边界 (sem_community_lambda<1.0): 交换范围仍是"同社区主体用户"(保持边界语义),
            但交换值 = (1-λ)·全局trimmed中心 + λ·社区trimmed中心. 用于小数据集 (如
            lastfm-2k) 上社区人数不足、硬边界"过度选择/信息流收窄"时, 向全局共识回退.
        """
        cut_method = self.config.get('cut_method', 'tukey')
        mad_k = self.config.get('mad_k', 2.5)
        selected_user = random.choice(participants)
        selected_item_cluster = random.choice(range(self.num_item_clusters))
        indices = [i for i, x in enumerate(item_clusters) if x == selected_item_cluster]
        self.cluster_model_param = {}
        user_similarity = {}

        # ── 相似度在"全体候选"上一次性算清: 硬边界只取社区子集, 软边界额外复用全局口径 ──
        full_pool = list(participants)
        selected_user_item = copy.deepcopy(round_user_params[selected_user]['embedding_item.weight'].data)
        for u in full_pool:
            other_user = copy.deepcopy(round_user_params[u]['embedding_item.weight'].data)
            similarity = F.cosine_similarity(selected_user_item[indices], other_user[indices], dim=1)
            user_similarity[u] = torch.sum(similarity).item()

        def trimmed_group(pool):
            """给定候选集, 返回 (主体用户列表, 候选数, 离群数, 阈值)."""
            pairs = sorted(((u, user_similarity[u]) for u in pool), key=lambda x: -x[1])
            n = len(pairs)
            vals = np.array([s for u, s in pairs], dtype=np.float64)  # 降序
            if self.config.get('disable_mad', 0):
                # 减法消融: 保留语义社区边界，但只停用 MAD 剔除。
                thresh = -np.inf
                keep_mask = np.ones(n, dtype=bool)
                n_outliers = 0
            elif cut_method == 'tukey':
                q1 = np.percentile(vals, 25)
                q3 = np.percentile(vals, 75)
                iqr = q3 - q1
                thresh = q1 - 1.5 * iqr
                keep_mask = vals >= thresh
                n_outliers = int((~keep_mask).sum())
            elif cut_method == 'mad':
                med = np.median(vals)
                mad = np.median(np.abs(vals - med))
                thresh = med - mad_k * mad
                keep_mask = vals >= thresh
                n_outliers = int((~keep_mask).sum())
            else:
                thresh = -np.inf  # 兜底: 不剔除
                keep_mask = vals >= thresh
                n_outliers = int((~keep_mask).sum())
            if not keep_mask.any():  # 安全兜底: 全剔除 → 全保留
                keep_mask = np.ones(n, dtype=bool)
                n_outliers = 0
            group = [u for i, (u, s) in enumerate(pairs) if keep_mask[i]]
            return group, n, n_outliers, thresh

        # ── 语义社区边界: 锚点只与同社区用户比较/交换 (相似度公式与 MAD 统计量不变, 只收窄范围) ──
        pool = self._community_pool(selected_user, full_pool)
        if len(pool) < self.config.get('sem_community_min_pool', 3):
            if round_id % 10 == 0 or round_id <= 5:
                logging.info(f'  [CAB-trimmed] R{round_id:3d} | comm pool too small ({len(pool)}), skip aggregate')
            return

        use_boundary = self.config.get('use_sem_community', 0) or self.config.get('use_comm_graph', 0)
        if use_boundary:
            lam = float(self.config.get('sem_community_lambda', 1.0))
            big_values, n, n_outliers, thresh = trimmed_group(pool)
            if not big_values:
                return
            if lam < 1.0:
                # ── 软边界 (修复版): 覆写范围 = 全局主体用户 (与纯 MAD 一致, 不砍 count),
                #    每个用户按所在社区用"全局中心 + 该社区中心的温和混合"作为交换值.
                #    语义社区信息以 λ 强度温和注入, 不再收窄信息流 (避免小数据集本地过拟合). ──
                global_values, n_g, n_out_g, thresh_g = trimmed_group(full_pool)
                if not global_values:
                    return
                center_global = self.compute_cluster(global_values, round_user_params)
                # 按社区分组全局主体用户
                by_comm = {}
                for u in global_values:
                    c = self.user_community.get(int(u), -1)
                    by_comm.setdefault(c, []).append(u)
                n_written = 0
                for comm_id, members in by_comm.items():
                    center_comm = self.compute_cluster(members, round_user_params)
                    center_blend = copy.deepcopy(center_global)
                    center_blend.data = (1.0 - lam) * center_global.data + lam * center_comm.data
                    for user_id in members:
                        self.count[user_id] += 1
                        self.client_model_params[user_id]['embedding_item.weight'].data = copy.deepcopy(center_blend.data).cuda()
                    n_written += len(members)
                if round_id % 10 == 0 or round_id <= 5:
                    logging.info(f'  [CAB-trimmed] R{round_id:3d} | method={cut_method} | soft λ={lam:.2f} '
                                 f'global_group={len(global_values)}/{n_g} written={n_written} '
                                 f'n_comm={len(by_comm)} | cluster={selected_item_cluster}')
            else:
                # ── 硬边界 (原逻辑): 社区主体用户整表覆写社区 trimmed 中心 ──
                center_cluster1 = self.compute_cluster(big_values, round_user_params)
                for user_id in big_values:
                    self.count[user_id] += 1
                    self.client_model_params[user_id]['embedding_item.weight'].data = copy.deepcopy(center_cluster1.data).cuda()
                if round_id % 10 == 0 or round_id <= 5:
                    logging.info(f'  [CAB-trimmed] R{round_id:3d} | method={cut_method} | pool={len(pool)} '
                                 f'group_size={len(big_values)}/{n} | n_outliers={n_outliers} thresh={thresh:.3f} '
                                 f'| cluster={selected_item_cluster}')
        else:
            # ── 纯 MAD (无边界) ──
            big_values, n, n_outliers, thresh = trimmed_group(full_pool)
            if not big_values:
                return
            center_cluster1 = self.compute_cluster(big_values, round_user_params)
            for user_id in big_values:
                self.count[user_id] += 1
                self.client_model_params[user_id]['embedding_item.weight'].data = copy.deepcopy(center_cluster1.data).cuda()
            if round_id % 10 == 0 or round_id <= 5:
                logging.info(f'  [CAB-trimmed] R{round_id:3d} | method={cut_method} | pool={len(full_pool)} '
                             f'group_size={len(big_values)}/{n} | n_outliers={n_outliers} thresh={thresh:.3f} '
                             f'| cluster={selected_item_cluster}')

    def knn_cluster(self, round_user_params, participants, all_train_data, round_id):
        """KNN 用户聚合: 替换 CAB 的"随机核心用户 + elbow 硬切分".

        用户表示 c_u = mean(E_global[用户 u 的正样本 item]), 在全局统一坐标系下.
        对每个用户找 top-K 近邻, 软加权(cosine) 或 硬平均 共享 item embedding.

        Args:
            round_user_params: dict user -> params (含 embedding_item.weight [N, D])
            participants: 本轮参与用户
            all_train_data: [users, items, ratings], 用于取正样本 item
            round_id: 当前轮次
        """
        knn_k = self.config.get('knn_k', 10)
        knn_soft = self.config.get('knn_soft', 1)
        num_users = self.config['num_users']
        latent_dim = self.config['latent_dim']
        device = self.server_model_param['embedding_item.weight'].data.device

        # 1. 全局参考 item embedding (统一坐标系)
        E_global = self.server_model_param['embedding_item.weight'].data  # [N, D]

        # 2. 用户正样本 item (rating > 0)
        user_pos_items = {}
        for u in participants:
            its = all_train_data[1][u]
            rs = all_train_data[2][u]
            pos = [it for it, r in zip(its, rs) if r > 0]
            user_pos_items[u] = pos

        # 3. 用户表示 c_u = mean(E_global[正样本 item])
        c = torch.zeros(num_users, latent_dim, device=device)
        for u in participants:
            if user_pos_items[u]:
                idx = torch.LongTensor(user_pos_items[u]).to(device)
                c[u] = E_global[idx].mean(dim=0)
            else:
                c[u] = E_global.mean(dim=0)
        c_norm = F.normalize(c, dim=-1)

        # 4. 对每个用户找 top-K 近邻 (排除自己)
        active = sorted(participants)
        for u in active:
            sims = c_norm[u] @ c_norm.T  # [num_users]
            sims[u] = -float('inf')
            k = min(knn_k, len(active) - 1)
            if k <= 0:
                continue
            top_idx = torch.topk(sims, k).indices  # [k]

            if knn_soft:
                # 软加权: 用 cosine 相似度做权重 (归一化)
                w = sims[top_idx].clamp(min=0.0)
                w_sum = w.sum()
                if w_sum <= 1e-8:
                    continue
                w = w / w_sum
                # 加权平均近邻的 item embedding
                agg = torch.zeros_like(round_user_params[u]['embedding_item.weight'].data)
                for j, v in enumerate(top_idx.tolist()):
                    agg += w[j] * round_user_params[v]['embedding_item.weight'].data
            else:
                # 硬平均
                agg = torch.zeros_like(round_user_params[u]['embedding_item.weight'].data)
                for v in top_idx.tolist():
                    agg += round_user_params[v]['embedding_item.weight'].data
                agg = agg / k

            self.client_model_params[u]['embedding_item.weight'].data = agg.clone()
            self.count[u] += 1

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [KNN] R{round_id:3d} | K={knn_k} soft={knn_soft} | n_users={len(active)}')

    def comm_graph_cluster(self, round_user_params, participants, all_train_data, round_id):
        """社区内协同图聚合: 语义社区划边界 + 社区内纯协同相似度建稀疏图 + 邻居加权平均.

        铁律 (防重蹈 KNN 全员聚合掉到 0.60 的覆辙):
          1. 边界用客户端上传的语义画像社区, 边权重用纯协同 (正样本 item 池化的 cosine)
          2. 稀疏图: 相似度阈值过滤, 继承 MAD 的"选择性" (绝不全员聚合)
          3. 用户表示 = 正样本 item 在全局 embedding 上池化 (非"整表均值", KNN bug 教训)

        与 MAD 的关系: 图替换 MAD 的"随机锚点 + 单 item 簇"低效壳,
        继承 MAD 的"选择性聚合"这个魂 (稀疏图), 用全向量相似度(全局视角)代替单簇相似度(噪声视角).

        Args:
            round_user_params: dict user -> params (含 embedding_item.weight [N, D])
            participants: 本轮参与用户
            all_train_data: [users, items, ratings], 用于取正样本 item
            round_id: 当前轮次
        """
        thresh = self.config.get('comm_graph_thresh', 0.6)
        lam = self.config.get('comm_graph_lambda', 0.1)
        min_pool = self.config.get('sem_community_min_pool', 3)
        num_users = self.config['num_users']
        latent_dim = self.config['latent_dim']
        device = self.server_model_param['embedding_item.weight'].data.device

        # 1. 全局参考 item embedding (统一坐标系, 纯协同)
        E_global = self.server_model_param['embedding_item.weight'].data  # [N, D]

        # 2. 用户正样本 item (rating > 0)
        user_pos_items = {}
        for u in participants:
            its = all_train_data[1][u]
            rs = all_train_data[2][u]
            pos = [it for it, r in zip(its, rs) if r > 0]
            user_pos_items[u] = pos

        # 3. 用户表示 c_u = mean(E_global[正样本 item])
        c = torch.zeros(num_users, latent_dim, device=device)
        for u in participants:
            if user_pos_items[u]:
                idx = torch.LongTensor(user_pos_items[u]).to(device)
                c[u] = E_global[idx].mean(dim=0)
            else:
                c[u] = E_global.mean(dim=0)
        c_norm = F.normalize(c, dim=-1)

        # 4. 社区内两两相似度 + 阈值稀疏建图 + 邻居加权平均 (保守插值)
        active = sorted(participants)
        n_edges = 0
        for u in active:
            pool = self._community_pool(u, active)
            if len(pool) < min_pool:
                continue
            pool_tensor = torch.LongTensor(pool).to(device)
            sims = c_norm[u] @ c_norm[pool_tensor].T  # [len(pool)]
            sims = sims.masked_fill(pool_tensor == u, -float('inf'))  # 排除自己
            # 阈值稀疏化
            keep = sims >= thresh
            if not keep.any():
                continue
            w = sims[keep].clamp(min=0.0)
            w_sum = w.sum()
            if w_sum <= 1e-8:
                continue
            w = w / w_sum
            neighbors = pool_tensor[keep]
            agg = torch.zeros_like(round_user_params[u]['embedding_item.weight'].data)
            for j, v in enumerate(neighbors.tolist()):
                agg += w[j] * round_user_params[v]['embedding_item.weight'].data
            # 保守插值: E_u = (1-lam)*E_u + lam*agg
            self.client_model_params[u]['embedding_item.weight'].data = \
                (1.0 - lam) * round_user_params[u]['embedding_item.weight'].data + lam * agg
            self.count[u] += 1
            n_edges += int(keep.sum())

        if round_id % 10 == 0 or round_id <= 5:
            logging.info(f'  [CommGraph] R{round_id:3d} | thresh={thresh} lambda={lam} '
                         f'| n_users={len(active)} n_edges={n_edges}')

    def fed_train_a_round(self, all_train_data, round_id):
        """train a round."""
        # sample users participating in single round.
        if self.config['clients_sample_ratio'] <= 1:
            num_participants = int(self.config['num_users'] * self.config['clients_sample_ratio'])
            participants = random.sample(range(self.config['num_users']), num_participants)
        else:
            participants = random.sample(range(self.config['num_users']), self.config['clients_sample_num'])

        # store users' model parameters of current round.
        round_participant_params = {}
        # store all the users' train loss and mae.
        all_loss = {}
        for user in participants:
            loss = 0
            model_client = copy.deepcopy(self.model)
            # for the first round, client models copy initialized parameters directly.
            # for other rounds, client models receive updated item embedding and score function from server.
            if round_id != 0:
                user_param_dict = copy.deepcopy(self.model.state_dict())
                if user in self.client_model_params.keys():
                    for key in self.client_model_params[user].keys():
                        user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                model_client.load_state_dict(user_param_dict)
            # optimizer is responsible for updating score function.
            optimizer = torch.optim.SGD(model_client.affine_output.parameters(),
                                        lr=self.config['lr'], weight_decay=self.config['l2_regularization'])  # MLP optimizer
            # optimizer_i is responsible for updating item embedding + semantic gate.
            item_and_gate_params = list(model_client.embedding_item.parameters())
            # 消融: gate 固定时不加入 item_gate (避免无梯度参数进优化器)
            if (hasattr(model_client, 'item_gate') and model_client.item_gate is not None
                    and getattr(model_client, 'gate_fixed_alpha', -1.0) < 0):
                item_and_gate_params.append(model_client.item_gate)
            # 属性节点 embedding 加入 item 优化器 (可学习)
            if hasattr(model_client, 'attr_emb') and model_client.attr_emb is not None:
                item_and_gate_params.append(model_client.attr_emb)
            optimizer_i = torch.optim.SGD(item_and_gate_params,
                                          lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'],
                                          weight_decay=self.config['l2_regularization'])  # Item optimizer
            optimizers = [optimizer, optimizer_i]
            user_train_data = [all_train_data[0][user], all_train_data[1][user], all_train_data[2][user]]
            user_dataloader = self.instance_user_train_loader(user_train_data)
            model_client.train()
            sample_num = 0
            # update client model.
            for epoch in range(self.config['local_epoch']):
                for batch_id, batch in enumerate(user_dataloader):
                    assert isinstance(batch[0], torch.LongTensor)
                    
                    model_client, loss_u = self.fed_train_single_batch(model_client, batch, optimizers, self.labels)
                    loss += loss_u * len(batch[0])
                    sample_num += len(batch[0])
                all_loss[user] = loss / sample_num
            client_param = model_client.state_dict()
            # store client models' local parameters for personalization.
            self.client_model_params[user] = copy.deepcopy(client_param)
            for key in self.client_model_params[user].keys():
                self.client_model_params[user][key] = self.client_model_params[user][key].data.cpu()
            # store client models' local parameters for global update.
            round_participant_params[user] = copy.deepcopy(self.client_model_params[user])
            del round_participant_params[user]['affine_output.weight']

        self.aggregate_clients_params(round_participant_params)
        rng_seed = self.config.get('seed', 2020) + round_id
        kmeans = KMeans(n_clusters=self.num_item_clusters, n_init=5, random_state=rng_seed)
        self.item_clusters = kmeans.fit_predict(self.server_model_param['embedding_item.weight'].data)
        self.labels = copy.deepcopy(torch.tensor(self.item_clusters, dtype=torch.long))
        # ── 语义标签 warm-start: 前 R 轮用语义 KMeans 标签替换协同 KMeans 标签 ──
        # 语义只作 SupCon 聚类标签先验, 不碰 embedding_item (避免污染协同相似度).
        if self.config.get('use_sem_cluster_init', 0) and round_id < self.config.get('sem_cluster_rounds', 20):
            sem_labels = getattr(self.model, 'sem_cluster_labels', None)
            if sem_labels is not None:
                self.item_clusters = sem_labels.detach().cpu().numpy()
                self.labels = sem_labels.clone().to(self.labels.device)
                if round_id <= 5 or round_id == self.config.get('sem_cluster_rounds', 20) - 1:
                    logging.info(f'  [SemInit] R{round_id:3d} | item cluster = semantic KMeans labels (warm-start)')
        # ── NMI/聚类时序诊断: 记录本轮 item 簇标签 ──
        self.item_clusters_history.append(np.array(self.item_clusters))

        # ── 相似度分布诊断 (每 10 轮 dump) ──
        if self.config.get('dump_sim_dist', 0) and (round_id % 10 == 0 or round_id == self.config['num_round'] - 1):
            self.diagnose_sim_distribution(round_participant_params, participants, self.item_clusters, round_id)

        if self.config.get('use_comm_graph', 0):
            # ── 社区内协同图聚合 (语义边界 + 协同稀疏图 + 邻居加权平均) ──
            self.comm_graph_cluster(round_participant_params, participants, all_train_data, round_id)
        elif self.config.get('use_knn', 0):
            # ── KNN 用户聚合 (替换 CAB) ──
            self.knn_cluster(round_participant_params, participants, all_train_data, round_id)
        elif self.config.get('use_cab_topk', 0):
            # ── CAB 骨架 + top-k 切分 (保留 item 聚类第一层) ──
            self.cab_topk_cluster(round_participant_params, participants, self.item_clusters, round_id)
        elif self.config.get('use_cab_spectral', 0):
            # ── CAB 骨架 + 谱聚类切分 (路径图谱二分) ──
            self.cab_spectral_cluster(round_participant_params, participants, self.item_clusters, round_id)
        elif self.config.get('use_cab_hdbscan', 0):
            # ── CAB 骨架 + HDBSCAN 密度切分 ──
            self.cab_hdbscan_cluster(round_participant_params, participants, self.item_clusters, round_id)
        elif self.config.get('use_cab_quantile', 0):
            # ── CAB 骨架 + 固定分位切分 (替换 elbow, 保持大面积平均) ──
            self.cab_quantile_cluster(round_participant_params, participants, self.item_clusters, round_id)
        elif self.config.get('use_cab_trimmed', 0):
            # ── CAB 骨架 + 鲁棒离群识别 (trimmed mean, Tukey/MAD) ──
            self.cab_trimmed_cluster(round_participant_params, participants, self.item_clusters, round_id)
        else:
            # ── 原始 CAB 用户聚合 ──
            self.cab_cluster(round_participant_params,participants,self.item_clusters,round_id)

        # ── Gate 行为分析: 每10轮输出 mean(gate) / std(gate) / β ──
        if round_id % 10 == 0 and self.config.get('use_sem_gate', 0):
            g_mean, g_std = self.model.get_gate_stats()
            beta_val = self.model.get_current_beta()
            logging.info(f'  [Gate] R{round_id:3d} | beta={beta_val:.3f} | mean={g_mean:.4f} std={g_std:.4f}')

        # ── NMI/聚类时序诊断: 每轮结束 dump 到 npz (供离线分析) ──
        if round_id % 5 == 0 or round_id == self.config['num_round'] - 1:
            np.savez(
                f"cluster_hist_{self.config['name']}.npz",
                clusters=np.stack(self.item_clusters_history),
                rounds=np.arange(len(self.item_clusters_history))
            )

        if round_id == 99:
            logging.info('Participe round is {}'.format(self.count))
        return all_loss


    def fed_evaluate(self, evaluate_data):
        # evaluate all client models' performance using testing data.
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
        temp = [0] * 100
        temp[0] = 1
        ratings = torch.FloatTensor(temp)
        if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            ratings = ratings.cuda()
        test_scores = None
        negative_scores = None
        all_loss = {}
        for user in range(self.config['num_users']):
            user_model = copy.deepcopy(self.model)
            # Cold-start clients may not participate in a sampled round.  Fall
            # back to the current server model instead of loading an undefined
            # parameter dictionary.
            user_param_dict = copy.deepcopy(self.model.state_dict())
            if user in self.client_model_params.keys():
                user_param_dict = copy.deepcopy(self.client_model_params[user])
                for key in user_param_dict.keys():
                    user_param_dict[key] = user_param_dict[key].data.cuda()
            user_model.load_state_dict(user_param_dict)
            user_model.eval()
            with torch.no_grad():
                test_user = test_users[user: user + 1]
                test_item = test_items[user: user + 1]
                negative_user = negative_users[user*99: (user+1)*99]
                negative_item = negative_items[user*99: (user+1)*99]
                test_score= user_model.forward_test(test_item )
                negative_score = user_model.forward_test(negative_item)
                if user == 0:
                    test_scores = test_score
                    negative_scores = negative_score
                else:
                    test_scores = torch.cat((test_scores, test_score))
                    negative_scores = torch.cat((negative_scores, negative_score))
                ratings_pred = torch.cat((test_score, negative_score))
                loss = self.crit(ratings_pred.view(-1), ratings)
            all_loss[user] = loss.item()
        if self.config['use_cuda'] is True:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio, ndcg = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        cold_hr = self._cal_cold_hit_ratio(top_k=10)
        return hit_ratio, ndcg, cold_hr, all_loss

    def fed_evaluate_full(self, evaluate_data, exclude_items=None, k_list=(10, 20, 50)):
        """全量排序评估 (Full-Rank): 每个用户对全部 item 打分, 计算 Recall@K 和 NDCG@K.

        与 fed_evaluate 的 1:99 采样不同, 这里正样本(held-out item)在全部 item 中排名.
        注意 v0 是 CAB 簇内平均, 每个用户有各自的 item embedding + affine, 故逐用户计算.

        exclude_items: dict user -> set(train+val 已交互 item), 用于排除.
        返回 (recalls, ndcgs): 各 k 的字典 {k: 值}.
        """
        test_items = evaluate_data[1]  # [num_users]
        num_users = self.config['num_users']
        num_items = self.config['num_items']
        device = next(self.model.parameters()).device
        all_item_idx = torch.arange(num_items).to(device)

        recalls = {k: 0.0 for k in k_list}
        ndcgs = {k: 0.0 for k in k_list}

        for u in range(num_users):
            user_model = copy.deepcopy(self.model)
            if u in self.client_model_params:
                user_param_dict = copy.deepcopy(self.client_model_params[u])
                for key in user_param_dict.keys():
                    user_param_dict[key] = user_param_dict[key].data.to(device)
                user_model.load_state_dict(user_param_dict)
            user_model.eval()
            with torch.no_grad():
                scores = user_model.forward_test(all_item_idx).view(-1)  # [num_items]
                if exclude_items is not None and u in exclude_items and exclude_items[u]:
                    ex_idx = torch.LongTensor(sorted(exclude_items[u])).to(device)
                    scores[ex_idx] = -float('inf')
                pos_item = int(test_items[u])
                # 正样本的 rank (1-based): 分数严格大于正样本的 item 数 + 1
                rank = 1 + int((scores > scores[pos_item]).sum())
            for k in k_list:
                if rank <= k:
                    recalls[k] += 1.0
                    ndcgs[k] += 1.0 / np.log2(rank + 1)

        for k in k_list:
            recalls[k] /= num_users
            ndcgs[k] /= num_users
        return recalls, ndcgs


    @torch.no_grad()
    def get_user_scores_all_items(self):
        """导出每个用户对全部 item 的预测分数矩阵 (供离线计算任意指标, 统一 save 格式).

        返回 numpy [num_users, num_items] float32.
        """
        import numpy as np
        num_users = self.config['num_users']
        num_items = self.config['num_items']
        device = next(self.model.parameters()).device
        all_item_idx = torch.arange(num_items).to(device)
        pred_scores = np.zeros((num_users, num_items), dtype=np.float32)

        for u in range(num_users):
            user_model = copy.deepcopy(self.model)
            if u in self.client_model_params:
                user_param_dict = copy.deepcopy(self.client_model_params[u])
                for key in user_param_dict.keys():
                    user_param_dict[key] = user_param_dict[key].data.to(device)
                user_model.load_state_dict(user_param_dict)
            user_model.eval()
            scores = user_model.forward_test(all_item_idx).view(-1)
            pred_scores[u] = scores.cpu().numpy().astype(np.float32)

        return pred_scores


    def save(self, alias, epoch_id, hit_ratio, ndcg):
        assert hasattr(self, 'model'), 'Please specify the exact model !'
        model_dir = self.config['model_dir'].format(alias, epoch_id, hit_ratio, ndcg)
        save_checkpoint(self.model, model_dir)
