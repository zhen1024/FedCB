import torch
from engine import Engine


class MLP(torch.nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']

        self.temperature = self.config['cl_t']
        self.base_temperature = self.config['base_t']
        self.reg = self.config['reg']

        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        self.affine_output = torch.nn.Linear(in_features=self.latent_dim, out_features=1)
        self.logistic = torch.nn.Sigmoid()

        # ── 语义增强 v2 (A+B): 语义初始化 + 逐物品可学习门控 ──
        self.use_sem_gate = config.get('use_sem_gate', 0)
        self.sem_dim = config.get('sem_dim', 384)
        # ── β 退火调度: square / linear / const_high / const_low ──
        self.beta_schedule = config.get('beta_schedule', 'square')
        self._num_rounds = config.get('num_round', 100)  # 用于退火分母
        # ── 消融开关 (默认值保持原行为) ──
        self.gate_fixed_alpha = config.get('gate_fixed_alpha', -1.0)  # -1=可学习, >=0=固定 gate 值
        self.use_sem_mlp = config.get('use_sem_mlp', 1)  # 1=有 sem_mlp 投影, 0=直接用 sem_frozen
        self.sem_random_anchor = config.get('sem_random_anchor', 0)  # 1=用随机冻结向量替代语义锚点 (null check)
        self.beta_scale = config.get('beta_scale', 1.0)  # β 的通用缩放系数, 扫描语义峰值强度用
        # ── 评估修正1: 打分前 L2 归一化 (掐断"负样本拉爆、test item 范数捡漏"伪信号) ──
        self.norm_emb = config.get('norm_emb', 0)  # 1=打分用归一化 embedding (只比方向不比范数)
        # ── 语义第二视图 (图对比): 语义只作聚类标签, 不注入 embedding ──
        self.use_sem_view = config.get('use_sem_view', 0)
        self.reg_sem = config.get('reg_sem', 0.002)  # 语义视图对比系数 (小于主对比 reg=0.005)
        # ── 语义标签 warm-start: 前 R 轮用语义 KMeans 标签作 SupCon 监督 (不碰 embedding) ──
        self.use_sem_cluster_init = config.get('use_sem_cluster_init', 0)
        self.sem_cluster_rounds = config.get('sem_cluster_rounds', 20)
        # ── 图对比退火: reg_sem 随轮次二次退火到 0 ──
        self.reg_sem_anneal = config.get('reg_sem_anneal', 0)
        # ── genre 真实标签 (离散语义, 非 MiniLM dense): 双视图图对比 + 初始化 ──
        self.use_genre_view = config.get('use_genre_view', 0)      # genre 标签作 SupCon 第二视图
        self.reg_genre = config.get('reg_genre', 0.002)           # genre 对比系数 (默认 < 主对比 reg)
        self.genre_view_mode = config.get('genre_view_mode', 'soft')  # soft=共享任一genre / hard=主genre相等
        self.reg_genre_anneal = config.get('reg_genre_anneal', 0)  # reg_genre 随轮次退火到 0
        self.use_genre_init = config.get('use_genre_init', 0)      # 同主genre的item初始embedding靠近
        self.genre_shuffle = config.get('genre_shuffle', 0)        # null check: 随机打乱 genre 标签
        # ── 双视图图对比 (KGCL 式): 协同图 vs 语义图跨视图 InfoNCE ──
        self.use_dual_view = config.get('use_dual_view', 0)        # 1=启用协同图↔语义图跨视图对齐
        self.lambda_dual = config.get('lambda_dual', 0.002)        # 双视图对比系数 (绝对值, < reg=0.005)
        self.dual_view_tau = config.get('dual_view_tau', 0.2)      # InfoNCE 温度
        self.dual_view_anneal = config.get('dual_view_anneal', 1)  # lambda_dual 随轮次二次退火到 0
        self.dual_view_shuffle = config.get('dual_view_shuffle', 0) # null check: 用打乱的语义图
        self.A_cf_norm = None
        self.A_sem_norm = None
        # ── 语义去噪协同图对比: 原始协同图视图 vs 语义去噪协同图视图 ──
        self.use_denoised_view = config.get('use_denoised_view', 0)   # 1=启用原始图↔去噪图对比
        self.lambda_denoised = config.get('lambda_denoised', 0.001)   # 去噪对比系数 (小, < reg=0.005)
        self.denoised_tau = config.get('denoised_tau', 0.2)           # InfoNCE 温度
        self.denoised_anneal = config.get('denoised_anneal', 1)       # lambda 随轮次二次退火到 0
        self.denoised_shuffle = config.get('denoised_shuffle', 0)     # null check: 用打乱语义的去噪图
        self.A_cf_denoised_norm = None
        # ── 语义正则 (软约束): 让 embedding 不偏离语义锚点太远, 系数极小 (语义作微弱背景拉力) ──
        self.use_sem_reg = config.get('use_sem_reg', 0)               # 1=启用语义锚点正则
        self.lambda_sem_reg = config.get('lambda_sem_reg', 1e-4)      # 正则系数 (绝对值, 极小)
        self.sem_reg_shuffle = config.get('sem_reg_shuffle', 0)       # null check: 随机化语义锚点
        self.register_buffer('sem_anchor', torch.zeros(0))
        # ── 语义温和增强协同图对比: 原始协同图视图 vs 语义增强视图 (只增不减) ──
        self.use_enhanced_view = config.get('use_enhanced_view', 0)   # 1=启用原始图↔增强图对比
        self.lambda_enhanced = config.get('lambda_enhanced', 0.001)   # 增强对比系数 (小)
        self.enhanced_tau = config.get('enhanced_tau', 0.2)           # InfoNCE 温度
        self.enhanced_anneal = config.get('enhanced_anneal', 1)       # lambda 随轮次退火到 0
        self.enhanced_shuffle = config.get('enhanced_shuffle', 0)     # null check: 打乱语义的增强图
        self.A_cf_enhanced_norm = None
        # ── 冷门 item 语义补图: 只对冷门 item 用语义图弱传播 (热门不碰) ──
        self.use_cold_sem = config.get('use_cold_sem', 0)             # 1=启用冷门 item 语义补边
        self.cold_alpha = config.get('cold_alpha', 0.1)               # 冷门语义传播强度 (弱)
        self.cold_sem_shuffle = config.get('cold_sem_shuffle', 0)     # null check: 打乱语义图
        self.A_sem_cold_norm = None
        self.cold_mask = None
        # ── 属性节点二部图 (语义→拓扑): item 通过独立属性节点间接获语义, 不压成 item-item ──
        self.use_attr_node = config.get('use_attr_node', 0)           # 1=启用属性节点传播
        self.attr_node_alpha = config.get('attr_node_alpha', 0.1)     # 属性表示融合强度 (弱)
        self.attr_node_anneal = config.get('attr_node_anneal', 1)     # alpha 随轮次二次退火到 0
        self.attr_node_shuffle = config.get('attr_node_shuffle', 0)   # null check: 打乱 multi_hot
        self.attr_emb = None                                          # [G, D] 可学习属性节点 embedding
        self.attr_mh = None                                           # [N, G] item-属性邻接矩阵 (归一化)
        # ── 评分层残差 (推理期语义传播): 训练纯协同, 只在打分时让 CF 分数沿语义图传播 ──
        self.use_score_residual = config.get('use_score_residual', 0)  # 1=启用评分层语义残差
        self.score_residual_lambda = config.get('score_residual_lambda', 0.1)  # 残差强度 (弱)
        self.score_residual_shuffle = config.get('score_residual_shuffle', 0)   # null check: 打乱语义图
        self.A_sem_score_norm = None  # 推理期用的语义图 (独立于训练)
        # ── 语义图对比正则 (SemGCL): item 自身向量对齐其语义邻居均值, 系数固定小不退火 ──
        self.use_semgcl = config.get('use_semgcl', 0)                # 1=启用 SemGCL
        self.lambda_semgcl = config.get('lambda_semgcl', 0.001)      # 对比系数 (固定, 不退火)
        self.semgcl_tau = config.get('semgcl_tau', 0.2)              # InfoNCE 温度
        self.semgcl_shuffle = config.get('semgcl_shuffle', 0)        # null check: 打乱语义图
        self.A_semgcl_norm = None                                     # 语义邻接矩阵 (归一化)

    def set_item_graphs(self, graphs):
        """加载 item-item 图 (协同共现图 + 语义 genre 共享图 + 语义去噪协同图), 均已对称归一化.

        graphs: dict
          - A_cf_norm                    : [N, N] 协同图 D^{-1/2}AD^{-1/2}
          - A_sem_norm / _shuffled       : [N, N] 语义图 (打乱版 null check)
          - A_cf_denoised_norm / _shuffled : [N, N] 语义去噪协同图 (打乱版 null check)
        """
        device = self.embedding_item.weight.device
        self.A_cf_norm = graphs['A_cf_norm'].float().to(device)
        if self.dual_view_shuffle:
            self.A_sem_norm = graphs['A_sem_norm_shuffled'].float().to(device)
        else:
            self.A_sem_norm = graphs['A_sem_norm'].float().to(device)
        if self.denoised_shuffle:
            self.A_cf_denoised_norm = graphs['A_cf_denoised_shuffled_norm'].float().to(device)
        else:
            self.A_cf_denoised_norm = graphs['A_cf_denoised_norm'].float().to(device)
        if self.enhanced_shuffle:
            self.A_cf_enhanced_norm = graphs.get('A_cf_enhanced_shuffled_norm')
        else:
            self.A_cf_enhanced_norm = graphs.get('A_cf_enhanced_norm')
        if self.A_cf_enhanced_norm is not None:
            self.A_cf_enhanced_norm = self.A_cf_enhanced_norm.float().to(device)
        # 冷门补图用语义图 (独立于 dual_view/enhanced 的 shuffle)
        if self.cold_sem_shuffle:
            self.A_sem_cold_norm = graphs['A_sem_norm_shuffled'].float().to(device)
        else:
            self.A_sem_cold_norm = graphs['A_sem_norm'].float().to(device)
        if 'cold_mask' in graphs and graphs['cold_mask'] is not None:
            self.cold_mask = graphs['cold_mask'].bool().to(device)
        # 评分层残差用的语义图 (独立 shuffle 开关)
        if self.score_residual_shuffle:
            self.A_sem_score_norm = graphs['A_sem_norm_shuffled'].float().to(device)
        else:
            self.A_sem_score_norm = graphs['A_sem_norm'].float().to(device)
        # SemGCL 用的语义图 (独立 shuffle 开关)
        if self.semgcl_shuffle:
            self.A_semgcl_norm = graphs['A_sem_norm_shuffled'].float().to(device)
        else:
            self.A_semgcl_norm = graphs['A_sem_norm'].float().to(device)

    def enhanced_view_contrastive(self, E):
        """语义温和增强图对比: 让原始协同图视图 Z_raw 对齐语义增强视图 Z_enhanced (detach).

        原始视图  Z_raw      = A_cf_norm          @ E  (纯协同)
        增强视图  Z_enhanced = A_cf_enhanced_norm @ E  (语义微微加权, 只增不减)

        语义含义: 语义只给"真实相关边"微微加一点权重 (正向引导), 不做判断/削减.
        stop-gradient 使语义增强只作温和靶子, 不反向污染协同.
        """
        n, d = E.shape
        Z_raw = self.A_cf_norm @ E
        Z_enhanced = self.A_cf_enhanced_norm @ E
        raw_deg = self.A_cf_norm.sum(dim=1)
        enh_deg = self.A_cf_enhanced_norm.sum(dim=1)
        if (raw_deg == 0).any():
            Z_raw[raw_deg == 0] = E[raw_deg == 0]
        if (enh_deg == 0).any():
            Z_enhanced[enh_deg == 0] = E[enh_deg == 0]
        Z_raw = torch.nn.functional.normalize(Z_raw, dim=-1)
        Z_enhanced = torch.nn.functional.normalize(Z_enhanced, dim=-1)
        Z_enhanced = Z_enhanced.detach()  # stop-gradient: 增强视图作固定靶子

        logits = (Z_raw @ Z_enhanced.T) / self.enhanced_tau
        labels = torch.arange(n, device=E.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return loss

    def semantic_reg_loss(self, E_norm):
        """语义正则 (软约束): mean ‖normalize(E_i) - anchor_i‖², 缺失 item 排除.

        anchor = 每 item 的主 genre 中心 (冻结), 语义只作背景拉力不抢方向盘.
        """
        diff = (E_norm - self.sem_anchor.to(E_norm.device)) ** 2
        diff = diff.sum(-1)  # [N]
        valid = (~self.genre_missing.to(E_norm.device)).float()
        loss = (diff * valid).sum() / (valid.sum() + 1e-6)
        return loss

    def denoised_view_contrastive(self, E):
        """语义去噪图对比: 让原始协同图视图 Z_raw 对齐语义去噪图视图 Z_denoised.

        原始视图  Z_raw      = A_cf_norm          @ E  (含噪声共现边)
        去噪视图  Z_denoised = A_cf_denoised_norm @ E  (语义去噪后的干净结构, detach)

        语义含义: 让模型学到"哪些共现边是真实相关(去噪后保留)、哪些是噪声(被压低)".
        stop-gradient 使语义只作净化靶子, 不反向污染协同 embedding.
        """
        n, d = E.shape
        Z_raw = self.A_cf_norm @ E
        Z_denoised = self.A_cf_denoised_norm @ E
        # 孤立节点回退为自身
        raw_deg = self.A_cf_norm.sum(dim=1)
        den_deg = self.A_cf_denoised_norm.sum(dim=1)
        if (raw_deg == 0).any():
            Z_raw[raw_deg == 0] = E[raw_deg == 0]
        if (den_deg == 0).any():
            Z_denoised[den_deg == 0] = E[den_deg == 0]
        Z_raw = torch.nn.functional.normalize(Z_raw, dim=-1)
        Z_denoised = torch.nn.functional.normalize(Z_denoised, dim=-1)
        Z_denoised = Z_denoised.detach()  # stop-gradient: 去噪视图作固定靶子

        logits = (Z_raw @ Z_denoised.T) / self.denoised_tau
        labels = torch.arange(n, device=E.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return loss

    def dual_view_contrastive(self, E):
        """跨视图 InfoNCE: 让协同视图 Z_cf 对齐语义视图 Z_sem (语义视图 detach).

        协同视图 Z_cf  = A_cf_norm  @ E  (item 的"协同邻居均值")
        语义视图 Z_sem = A_sem_norm @ E  (item 的"语义邻居均值", detach 防反噬)
        正对 = 同一 item 的两个视图; 负对 = 不同 item.

        关键: 语义视图 stop-gradient (detach), 梯度只从协同视图流回 E,
              语义只作固定靶子, 不污染协同.
        """
        n, d = E.shape
        # 一阶邻域聚合得到两个视图 (不加自环; 孤立 item 回退为自身)
        Z_cf = self.A_cf_norm @ E
        Z_sem = self.A_sem_norm @ E
        # 孤立节点回退 (归一化后行全 0 → 用自身 embedding)
        cf_deg = self.A_cf_norm.sum(dim=1)
        sem_deg = self.A_sem_norm.sum(dim=1)
        if (cf_deg == 0).any():
            Z_cf[cf_deg == 0] = E[cf_deg == 0]
        if (sem_deg == 0).any():
            Z_sem[sem_deg == 0] = E[sem_deg == 0]
        # L2 归一化后算余弦相似度
        Z_cf = torch.nn.functional.normalize(Z_cf, dim=-1)
        Z_sem = torch.nn.functional.normalize(Z_sem, dim=-1)
        # stop-gradient: 语义视图冻结
        Z_sem = Z_sem.detach()

        logits = (Z_cf @ Z_sem.T) / self.dual_view_tau  # [N, N]
        labels = torch.arange(n, device=E.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return loss

    def semgcl_contrastive(self, E):
        """语义图对比正则 (SemGCL): item 自身向量对齐其"语义邻居均值" (stop-gradient).

        视图1  V1 = normalize(E)                      (item 自己的协同向量, 有梯度)
        视图2  V2 = normalize(A_semgcl_norm @ E)      (语义邻域加权平均, detach 作固定靶子)

        正对 = 同一 item 的两个视图; 负对 = 不同 item.
        与 dual_view 的本质区别:
          - dual_view 比"两张图" (A_cf@E vs A_sem@E), 协同图进 loss → 与 CF 打架
          - SemGCL 只比"自己 vs 语义邻居", 协同图完全不进 loss → 不打架
        系数固定小、不退火: 语义只作长期表示空间对齐, 不指导聚合.
        """
        n, d = E.shape
        Z_sem = self.A_semgcl_norm @ E
        sem_deg = self.A_semgcl_norm.sum(dim=1)
        if (sem_deg == 0).any():
            Z_sem[sem_deg == 0] = E[sem_deg == 0]
        V1 = torch.nn.functional.normalize(E, dim=-1)
        V2 = torch.nn.functional.normalize(Z_sem, dim=-1)
        V2 = V2.detach()  # stop-gradient: 语义邻域作固定靶子, 梯度只流回 E 自身
        logits = (V1 @ V2.T) / self.semgcl_tau  # [N, N]
        labels = torch.arange(n, device=E.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return loss

    def set_item_genre(self, item_genre):
        """加载 item 真实 genre 标签 (从 ML-1M movies.dat 提取, 与 MiniLM dense 不同源).

        item_genre: dict
          - multi_hot  : [N, 18] float, 多标签 one-hot
          - primary    : [N] long, 主 genre 索引 (movies.dat 第一个 genre)
          - missing    : [N] bool, 缺失 genre 的 item (图对比时排除)
        """
        device = self.embedding_item.weight.device
        self.genre_multi_hot = item_genre['multi_hot'].float().to(device)
        self.genre_primary = item_genre['primary'].long().to(device)
        self.genre_missing = item_genre['missing'].bool().to(device)
        # ── null check: 随机打乱 genre 标签 (保持分布结构, 破坏内容对齐) ──
        if self.genre_shuffle:
            g = torch.Generator(device='cpu').manual_seed(self.config.get('seed', 2020) + 999)
            perm = torch.randperm(self.genre_multi_hot.shape[0], generator=g)
            self.genre_multi_hot = self.genre_multi_hot[perm]
            self.genre_primary = self.genre_primary[perm]
            self.genre_missing = self.genre_missing[perm]
        # ── genre 初始化 embedding: 同主 genre 的 item 初始向量靠近 (结构化起点) ──
        if self.use_genre_init:
            with torch.no_grad():
                G = self.genre_multi_hot.shape[1]
                g = torch.Generator(device='cpu').manual_seed(self.config.get('seed', 2020))
                centers = torch.randn(G, self.latent_dim, generator=g)
                centers = torch.nn.functional.normalize(centers, dim=-1)
                prim = self.genre_primary.cpu()
                miss = self.genre_missing.cpu()
                emb = centers[prim].clone()  # [N, D] 主 genre 中心
                noise = 0.5 * torch.randn(self.num_items, self.latent_dim, generator=g)
                emb = emb + noise
                emb = torch.nn.functional.normalize(emb, dim=-1)
                emb[miss] = torch.nn.functional.normalize(
                    torch.randn(miss.sum().item(), self.latent_dim, generator=g), dim=-1)
                self.embedding_item.weight.data.copy_(emb.to(device))

        # ── 语义正则锚点: 每 item 的主 genre 中心 (冻结 buffer) ──
        if self.use_sem_reg:
            G = self.genre_multi_hot.shape[1]
            g = torch.Generator(device='cpu').manual_seed(self.config.get('seed', 2020))
            centers = torch.randn(G, self.latent_dim, generator=g)
            centers = torch.nn.functional.normalize(centers, dim=-1)
            prim = self.genre_primary.cpu()
            anchor = centers[prim]  # [N, D]
            if self.sem_reg_shuffle:  # null check: 随机打乱锚点
                perm = torch.randperm(self.num_items, generator=g)
                anchor = anchor[perm]
            self.register_buffer('sem_anchor', anchor.to(device))

        # ── 属性节点二部图: 可学习属性节点 embedding (每个 genre 一个 [D] 向量) ──
        # item 语义表示 = (归一化的 multi_hot) @ attr_emb = 所属 genre 的属性向量均值
        # 关键: 保留属性节点中间层 (item-属性二部图), 不压成 item-item 矩阵 (避免与协同图打架)
        if self.use_attr_node:
            G = self.genre_multi_hot.shape[1]
            g = torch.Generator(device='cpu').manual_seed(self.config.get('seed', 2020))
            attr_emb = torch.randn(G, self.latent_dim, generator=g)
            attr_emb = torch.nn.functional.normalize(attr_emb, dim=-1)
            self.attr_emb = torch.nn.Parameter(attr_emb.to(device))
            mh = self.genre_multi_hot.clone()
            if self.attr_node_shuffle:  # null check: 打乱 item-属性对应 (保持度数, 破坏对齐)
                perm = torch.randperm(self.num_items, generator=g)
                mh = mh[perm]
            # 行归一化: 每个 item 的属性表示 = 其所属 genre 属性向量的均值
            row_sum = mh.sum(dim=1, keepdim=True).clamp(min=1.0)
            self.attr_mh = (mh / row_sum).to(device)  # [N, G]

    def supcon_genre(self, features):
        """genre 真实标签的 SupCon (图对比): 正样本对 = 共享任一 genre (soft) 或主genre相等 (hard).

        缺失 genre 的 item 不参与 (mask 行全 0, loss 只在有效 item 上平均).
        """
        device = features.device
        n = features.shape[0]
        if self.genre_view_mode == 'soft':
            mh = self.genre_multi_hot.to(device)  # [N, G]
            mask = (mh @ mh.T > 0).float()       # 共享任一 genre = 正样本对
        else:
            p = self.genre_primary.to(device)
            mask = torch.eq(p.view(-1, 1), p.view(1, -1)).float()
        # 排除缺失 item (行/列置 0)
        valid = (~self.genre_missing.to(device)).float()
        mask = mask * valid.view(-1, 1) * valid.view(1, -1)
        # 去掉自环
        mask = mask * (1.0 - torch.eye(n, device=device))

        anchor_dot_contrast = torch.matmul(features, features.T) / self.temperature
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        logits_mask = torch.ones((n, n), device=device) - torch.eye(n, device=device)
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        valid_sum = valid.sum() + 1e-6
        loss = - (self.temperature / self.base_temperature) * (mean_log_prob_pos * valid).sum() / valid_sum
        return loss

    def set_item_sem(self, item_sem):
        """v4: 随机初始化 + L2归一化 + 残差门控融合 + 渐进退火.

        A (语义锚点): sem_frozen = L2_norm(MLP(384→64→32)(sem)), 冻结
        B (随机初始化): item_emb = L2_norm(Xavier init), 可训练
        C (可学习语义投影): sem_proj = sem_mlp(sem_frozen), 过滤语义子空间
        D (逐物品门控): gate 控制语义修正的幅度
        E (渐进退火): β(r) = max(0.1, (1-r/100)^2), 早期防崩后期释放

        融合公式: fused = emb + β·(1-gate)·(sem_mlp(sem_frozen) - emb)

        关键改进 (vs v3):
        - 插值→残差: gate/β 解耦, 不再强耦合
        - sem_mlp: 学习语义的有利子空间方向
        - 二次退火: 前期慢降防崩, 后期快降释放天花板
        """
        if not (self.use_sem_gate or self.use_sem_view or self.use_sem_cluster_init):
            return
        device = self.embedding_item.weight.device
        item_sem = item_sem.float().to(device)
        sem_dim = item_sem.shape[1]
        # MLP 投影: 384 → 64 → 32
        proj = torch.nn.Sequential(
            torch.nn.Linear(sem_dim, 64, bias=True),
            torch.nn.ReLU(),
            torch.nn.Linear(64, self.latent_dim, bias=False)
        ).to(device)
        for layer in proj:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
        with torch.no_grad():
            sem_init = proj(item_sem)  # [N, 32]
            sem_init = torch.nn.functional.normalize(sem_init, dim=-1)
            # null check: 用随机冻结向量替代语义锚点 (排除"稳定来自冻结效应而非语义内容")
            if self.sem_random_anchor:
                g = torch.Generator(device='cpu').manual_seed(self.config.get('seed', 2020))
                sem_init = torch.randn(sem_init.shape, generator=g).to(device)
                sem_init = torch.nn.functional.normalize(sem_init, dim=-1)
            self.register_buffer('sem_init_fixed', sem_init)

        # ── 语义簇标签 (第二视图图对比 + 聚类 warm-start 共用): KMeans 于语义向量, 不注入 embedding ──
        if self.use_sem_view or self.use_sem_cluster_init:
            from sklearn.cluster import KMeans
            _k = self.config.get('item_cluster', 30)
            _km = KMeans(n_clusters=_k, n_init=5, random_state=0)
            _sem_labels = _km.fit_predict(sem_init.detach().cpu().numpy())
            self.register_buffer('sem_cluster_labels', torch.tensor(_sem_labels, dtype=torch.long))

        if not self.use_sem_gate:
            del proj
            return

        # v4: 可学习语义子空间投影 32→32 (消融开关 use_sem_mlp=0 时跳过)
        # 关键: 初始化为近恒等映射, delta 起点 = sem_frozen - emb (有意义方向)
        # 而非 Xavier 随机 (纯噪声, 导致 gate 立即退化)
        if self.use_sem_mlp:
            self.sem_mlp = torch.nn.Linear(self.latent_dim, self.latent_dim, bias=False).to(device)
            torch.nn.init.eye_(self.sem_mlp.weight)  # 恒等初始化
            with torch.no_grad():
                self.sem_mlp.weight.data += 0.01 * torch.randn_like(self.sem_mlp.weight)  # 加微小噪声打破对称
        else:
            self.sem_mlp = None

        # Xavier 随机初始化 item_emb
        torch.nn.init.xavier_uniform_(self.embedding_item.weight.data)
        with torch.no_grad():
            self.embedding_item.weight.data = torch.nn.functional.normalize(
                self.embedding_item.weight.data, dim=-1)

        # 逐物品可学习门控
        self.item_gate = torch.nn.Parameter(torch.zeros(self.num_items))
        # 当前训练轮次
        self._current_round = 0
        del proj

    def set_round(self, r):
        """设置当前训练轮次, 用于 β 退火调度."""
        self._current_round = r

    def get_enhanced_emb(self):
        """v4 残差融合: fused = emb + β·(1-gate)·(sem_mlp(sem_frozen) - emb).

        β(r) = max(0.1, (1-r/100)^2)  二次衰减, 前期慢后期快
        gate: 逐物品标量, 控制语义修正的接收程度
        sem_mlp: 可学习投影, 过滤语义的有利子空间方向
        """
        item_emb = self.embedding_item.weight  # [N, 32]
        if self.use_sem_gate and hasattr(self, 'sem_init_fixed') and self.sem_init_fixed is not None:
            dev = item_emb.device
            # 消融: gate 固定 (gate_fixed_alpha >= 0) vs 可学习
            if self.gate_fixed_alpha >= 0:
                gate_prob = torch.full((self.num_items, 1), self.gate_fixed_alpha, device=dev)
            else:
                gate_prob = torch.sigmoid(self.item_gate.to(dev)).unsqueeze(1)  # [N, 1]
            sem_frozen = self.sem_init_fixed.to(dev)
            # 消融: 语义子空间投影 (use_sem_mlp=0 时直接用 sem_frozen)
            if self.sem_mlp is not None:
                sem_proj = self.sem_mlp(sem_frozen.detach())  # [N, 32]
            else:
                sem_proj = sem_frozen
            # 残差修正方向
            delta = sem_proj - item_emb  # [N, 32]
            # 渐进退火调度
            r = getattr(self, '_current_round', 0)
            T = getattr(self, '_num_rounds', 100)
            if self.beta_schedule == 'square':
                beta = max(0.1, (1.0 - r / T) ** 2)
            elif self.beta_schedule == 'half_square':
                beta = max(0.05, 0.5 * (1.0 - r / T) ** 2)
            elif self.beta_schedule == 'linear':
                beta = max(0.05, 0.5 * (1.0 - r / T))  # 半强度线性 0.5→0.05 (对齐 v5 服务器)
            elif self.beta_schedule == 'const_high':
                beta = 1.0
            elif self.beta_schedule == 'const_low':
                beta = 0.1
            else:
                beta = max(0.1, (1.0 - r / T) ** 2)  # 默认 square
            beta = beta * self.beta_scale
            fused = item_emb + beta * (1 - gate_prob) * delta
            out = fused
        else:
            out = item_emb
        # ── 冷门 item 语义补图: 只对冷门 item 用语义图做弱传播 (热门保持纯协同) ──
        # 诊断依据: Genre 冷门 lift=+0.0216 (有信息) vs 热门 lift=−0.0457 (有害) → 只补冷门.
        if self.use_cold_sem and self.A_sem_cold_norm is not None and self.cold_mask is not None:
            Z_sem = self.A_sem_cold_norm.to(out.device) @ out  # 语义邻居加权平均
            mix = self.cold_mask.to(out.device).float().unsqueeze(-1)  # [N,1] 冷门=1
            out = out + mix * self.cold_alpha * Z_sem
        # ── 属性节点二部图: item 通过独立属性节点间接获得语义 (语义→拓扑) ──
        # attr_rep = attr_mh @ attr_emb = 所属 genre 属性向量的均值 (走属性节点路径, 不碰 item-item)
        if self.use_attr_node and self.attr_emb is not None and self.attr_mh is not None:
            attr_rep = self.attr_mh.to(out.device) @ self.attr_emb.to(out.device)  # [N, D]
            if self.attr_node_anneal:
                r = getattr(self, '_current_round', 0)
                T = getattr(self, '_num_rounds', 100)
                alpha_eff = self.attr_node_alpha * max(0.0, (1.0 - r / T)) ** 2
            else:
                alpha_eff = self.attr_node_alpha
            out = out + alpha_eff * attr_rep
        # ── 评估修正1: 打分前 L2 归一化 (只比方向不比范数) ──
        if self.norm_emb:
            out = torch.nn.functional.normalize(out, dim=-1)
        return out

    def get_gate_stats(self):
        """返回逐物品 gate 的 mean 和 std，用于行为分析."""
        if self.use_sem_gate and self.gate_fixed_alpha >= 0:
            return self.gate_fixed_alpha, 0.0
        if self.use_sem_gate and hasattr(self, 'item_gate') and self.item_gate is not None:
            gate_prob = torch.sigmoid(self.item_gate)
            return gate_prob.mean().item(), gate_prob.std().item()
        return 0.0, 0.0

    def get_current_beta(self):
        """返回当前轮次的 β 值 (含 beta_scale)."""
        r = getattr(self, '_current_round', 0)
        T = getattr(self, '_num_rounds', 100)
        if self.beta_schedule == 'square':
            beta = max(0.1, (1.0 - r / T) ** 2)
        elif self.beta_schedule == 'half_square':
            beta = max(0.05, 0.5 * (1.0 - r / T) ** 2)
        elif self.beta_schedule == 'linear':
            beta = max(0.05, 0.5 * (1.0 - r / T))  # 半强度线性 0.5→0.05 (对齐 v5 服务器)
        elif self.beta_schedule == 'const_high':
            beta = 1.0
        elif self.beta_schedule == 'const_low':
            beta = 0.1
        else:
            beta = max(0.1, (1.0 - r / T) ** 2)
        return beta * self.beta_scale

    def forward(self, item_indices, labels):#[1,2,5],[1,1,0]
        enhanced_all = self.get_enhanced_emb()
        item_embedding = enhanced_all[item_indices]
        logits = self.affine_output(item_embedding)
        rating = self.logistic(logits)
        if labels.shape[0] == 2:
            supcon = torch.tensor(0.0, device=rating.device)
            gate_reg = torch.tensor(0.0, device=rating.device)
        else:
            embedding = torch.nn.functional.normalize(enhanced_all)
            supcon = self.supcon(embedding,labels)
            # ── 语义第二视图对比 (图对比): 语义簇标签监督协同 embedding, 系数小 ──
            if self.use_sem_view and hasattr(self, 'sem_cluster_labels') and self.sem_cluster_labels is not None:
                sem_labels = self.sem_cluster_labels.to(embedding.device)
                supcon_sem = self.supcon(embedding, sem_labels)
                # 退火: reg_sem 随轮次二次退火到 0 (语义只前期扶一把)
                if self.reg_sem_anneal:
                    r = getattr(self, '_current_round', 0)
                    T = getattr(self, '_num_rounds', 100)
                    reg_eff = self.reg_sem * max(0.0, (1.0 - r / T)) ** 2
                else:
                    reg_eff = self.reg_sem
                supcon = supcon + (reg_eff / self.reg) * supcon_sem
            # ── genre 真实标签图对比 (双视图): 真实标签 vs 协同伪标签, 系数小 ──
            if self.use_genre_view and hasattr(self, 'genre_multi_hot'):
                supcon_genre = self.supcon_genre(embedding)
                if self.reg_genre_anneal:
                    r = getattr(self, '_current_round', 0)
                    T = getattr(self, '_num_rounds', 100)
                    reg_eff = self.reg_genre * max(0.0, (1.0 - r / T)) ** 2
                else:
                    reg_eff = self.reg_genre
                supcon = supcon + (reg_eff / self.reg) * supcon_genre
            # ── 双视图图对比 (KGCL 式): 协同图↔语义图跨视图 InfoNCE, 退火+stop-gradient ──
            if self.use_dual_view and self.A_cf_norm is not None and self.A_sem_norm is not None:
                dual_loss = self.dual_view_contrastive(enhanced_all)
                if self.dual_view_anneal:
                    r = getattr(self, '_current_round', 0)
                    T = getattr(self, '_num_rounds', 100)
                    lam_eff = self.lambda_dual * max(0.0, (1.0 - r / T)) ** 2
                else:
                    lam_eff = self.lambda_dual
                supcon = supcon + (lam_eff / self.reg) * dual_loss
            # ── 语义去噪图对比: 原始协同图视图 ↔ 语义去噪视图 (小系数+退火+stop-gradient) ──
            if self.use_denoised_view and self.A_cf_norm is not None and self.A_cf_denoised_norm is not None:
                denoised_loss = self.denoised_view_contrastive(enhanced_all)
                if self.denoised_anneal:
                    r = getattr(self, '_current_round', 0)
                    T = getattr(self, '_num_rounds', 100)
                    lam_eff = self.lambda_denoised * max(0.0, (1.0 - r / T)) ** 2
                else:
                    lam_eff = self.lambda_denoised
                supcon = supcon + (lam_eff / self.reg) * denoised_loss
            # ── 语义温和增强图对比: 原始图 ↔ 语义增强视图 (只增不减, 小系数+退火+stop-gradient) ──
            if self.use_enhanced_view and self.A_cf_norm is not None and self.A_cf_enhanced_norm is not None:
                enhanced_loss = self.enhanced_view_contrastive(enhanced_all)
                if self.enhanced_anneal:
                    r = getattr(self, '_current_round', 0)
                    T = getattr(self, '_num_rounds', 100)
                    lam_eff = self.lambda_enhanced * max(0.0, (1.0 - r / T)) ** 2
                else:
                    lam_eff = self.lambda_enhanced
                supcon = supcon + (lam_eff / self.reg) * enhanced_loss
            # ── 语义图对比正则 (SemGCL): 自己 vs 语义邻居, 系数固定小不退火 ──
            if self.use_semgcl and self.A_semgcl_norm is not None:
                semgcl_loss = self.semgcl_contrastive(enhanced_all)
                supcon = supcon + (self.lambda_semgcl / self.reg) * semgcl_loss
            # ── 语义正则 (软约束): 让 embedding 不偏离语义锚点太远, 系数极小 ──
            if self.use_sem_reg and self.sem_anchor is not None:
                sem_reg = self.semantic_reg_loss(embedding)
                supcon = supcon + (self.lambda_sem_reg / self.reg) * sem_reg
            # v4: gate 退化正则 — L2 toward 0.5, 防止 gate 塌缩到全0或全1
            if self.use_sem_gate and self.gate_fixed_alpha < 0:
                gate_prob = torch.sigmoid(self.item_gate)
                gate_reg = 0.001 * ((gate_prob - 0.5) ** 2).mean()
            else:
                gate_reg = torch.tensor(0.0, device=rating.device)
        return rating, supcon + gate_reg
        return rating,supcon
    
    def forward_test(self, item_indices):#[1,2,5],[1,1,0]
        enhanced_all = self.get_enhanced_emb()
        # 先对全 item 算 CF 分数 [N, 1] (评分层残差需要"全部 item"的分数才能沿语义图传播)
        all_logits = self.affine_output(enhanced_all)
        # ── 评分层语义残差 (推理期传播): 训练完全纯协同, 只在打分时让 CF 分数沿语义图传播 ──
        # s(i) = CF_logit(i) + λ · Σ_{j∈语义邻居(i)} A_sem[i,j] · CF_logit(j)
        if self.use_score_residual and self.A_sem_score_norm is not None:
            A = self.A_sem_score_norm.to(all_logits.device)
            all_logits = all_logits + self.score_residual_lambda * (A @ all_logits)
        logits = all_logits[item_indices]
        rating = self.logistic(logits)
        return rating
    
    def supcon(self, features, labels=None, mask=None):
        """Compute loss for model. 
        Args:
            features: hidden vector of shape [bsz, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz].
        Returns:
            A loss scalar.
        """
        device = features.device
        #device = 'cpu'
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)
            
        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
       
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        mean_log_prob_pos = (mask*log_prob).sum(1)/(mask.sum(1)+1e-6)
       
        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()

        return loss
    
    def unif_loss(self, x, t=2):
        sq_pdist = torch.pdist(x, p=2).pow(2)
        return sq_pdist.mul(-t).exp().mean().log()

    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass

class MLPEngine(Engine):
    """Engine for training & evaluating GMF model"""
    def __init__(self, config):
        self.model = MLP(config)
        if config['use_cuda'] is True:
            # use_cuda(True, config['device_id'])
            self.model.cuda()
        super(MLPEngine, self).__init__(config)
        print(self.model)
