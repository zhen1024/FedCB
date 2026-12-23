import pandas as pd
import numpy as np
import datetime
import os
import random
import argparse
import torch
from mlp_supcon import MLPEngine
from data import SampleGenerator
from utils import *


# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--alias', type=str, default='FedCB')
parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
parser.add_argument('--clients_sample_num', type=int, default=0)
parser.add_argument('--num_round', type=int, default=100)
parser.add_argument('--local_epoch', type=int, default=2)
parser.add_argument('--lr_eta', type=int, default=80)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--optimizer', type=str, default='sgd')
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--dataset', type=str, default='100k')
parser.add_argument('--num_users', type=int)
parser.add_argument('--num_items', type=int)
parser.add_argument('--latent_dim', type=int, default=32)
parser.add_argument('--num_negative', type=int, default=4)
parser.add_argument('--l2_regularization', type=float, default=0.)
parser.add_argument('--rho', type=float, default=0)

#---------------
parser.add_argument('--use_cuda', type=bool, default=True)
#-----------------
#-----------------------
parser.add_argument('--device_id', type=int, default=0)
#-----------------------
parser.add_argument('--user_cluster', type=int, default=1)
parser.add_argument('--item_cluster', type=int, default=30)
parser.add_argument('--reg', type=float, default=0.005)
parser.add_argument('--cl_t', type=float, default=0.1)
parser.add_argument('--base_t', type=float, default=0.5)
parser.add_argument('--name', type=str, default="None")
parser.add_argument('--model_dir', type=str, default='checkpoints/{}_Epoch{}_HR{:.4f}_NDCG{:.4f}.model')
parser.add_argument('--ind', type=int, default=0)
# ── 语义增强 v2 (A+B): 语义初始化 + 逐物品门控 ──
parser.add_argument('--use_sem_gate', type=int, default=0,
                    help='A+B方案: sem_init + per-item gate (1=启用)')
parser.add_argument('--sem_dim', type=int, default=384,
                    help='语义嵌入维度 (MiniLM=384)')
parser.add_argument('--seed', type=int, default=123, help='random seed')
parser.add_argument('--beta_schedule', type=str, default='square',
                    choices=['square', 'half_square', 'linear', 'const_high', 'const_low'],
                    help='beta 退火调度: square(1→0.1)/half_square(0.5→0.05)/linear/const_high/const_low')
# ── 消融开关 ──
parser.add_argument('--gate_fixed_alpha', type=float, default=-1.0,
                    help='固定 gate 值 (-1=可学习, >=0=固定为给定值, 消融用)')
parser.add_argument('--use_sem_mlp', type=int, default=1,
                    help='语义子空间投影 (1=有 sem_mlp, 0=直接用 sem_frozen, 消融用)')
parser.add_argument('--sem_random_anchor', type=int, default=0,
                    help='null check: 用随机冻结向量替代语义锚点 (1=启用)')
parser.add_argument('--beta_scale', type=float, default=1.0,
                    help='β 的通用缩放系数, 扫描语义峰值强度用 (默认1.0)')
# ── KNN 用户聚合 (替换 CAB 的用户分组) ──
parser.add_argument('--use_knn', type=int, default=0,
                    help='用 KNN 用户聚合替换 CAB (1=启用)')
parser.add_argument('--knn_k', type=int, default=10,
                    help='KNN 每个用户的近邻数')
parser.add_argument('--knn_soft', type=int, default=1,
                    help='KNN 聚合方式: 1=软加权(cosine) 0=硬平均')
# ── CAB + top-k 用户聚合 (保留 item 聚类第一层, elbow→top-k 切分) ──
parser.add_argument('--use_cab_topk', type=int, default=0,
                    help='用簇内 top-k 替换 CAB 的 elbow 切分 (1=启用, 保留 item 聚类第一层)')
parser.add_argument('--cab_topk_k', type=int, default=20,
                    help='簇内相似度排序后取 top-k 个用户进组 (替换 elbow)')
# ── 谱聚类切分 (路径图谱二分, 替换 elbow) ──
parser.add_argument('--use_cab_spectral', type=int, default=0,
                    help='用谱聚类切分替换 CAB 的 elbow (1=启用, 路径图 Fiedler 向量二分)')
# ── HDBSCAN 密度切分 (替换 elbow) ──
parser.add_argument('--use_cab_hdbscan', type=int, default=0,
                    help='用 HDBSCAN 密度切分替换 CAB 的 elbow (1=启用)')
parser.add_argument('--hdbscan_min_cluster_size', type=int, default=30,
                    help='HDBSCAN 最小簇大小 (小于该大小的簇判为噪声, 防止极端小簇)')
# ── 固定分位切分 (替换 elbow, 保持大面积平均) ──
parser.add_argument('--use_cab_quantile', type=int, default=0,
                    help='用固定分位切分替换 CAB 的 elbow (1=启用, 保留相似度前 keep_ratio)')
parser.add_argument('--keep_ratio', type=float, default=0.92,
                    help='每轮进组比例 (count ≈ keep_ratio × num_round, 默认 0.92 锚定 CAB 实测)')
# ── 鲁棒离群识别 (trimmed mean, Tukey/MAD) ──
parser.add_argument('--use_cab_trimmed', type=int, default=1,
                    help='用鲁棒离群识别(Tukey IQR/MAD)替换 CAB 的 elbow (1=启用)')
parser.add_argument('--cut_method', type=str, default='mad',
                    choices=['tukey', 'mad'],
                    help='离群识别准则: tukey(Q1-1.5IQR) / mad(median-k*MAD)')
parser.add_argument('--mad_k', type=float, default=2.5,
                    help='MAD 准则的常数 k (Hampel identifier, 默认 2.5)')
parser.add_argument('--disable_mad', type=int, default=0,
                    help='1=保留社区聚合路径但停用 MAD 剔除 (减法消融用，默认 0)')
# ── 语义第二视图 (图对比) ──
parser.add_argument('--use_sem_view', type=int, default=0,
                    help='语义第二视图(图对比): 语义簇标签作对比监督, 不注入 embedding (1=启用)')
parser.add_argument('--reg_sem', type=float, default=0.002,
                    help='语义视图对比系数 (默认 0.002, 小于主对比 reg=0.005)')
# ── 语义标签 warm-start (语义只作 SupCon 聚类标签先验, 不碰 embedding) ──
parser.add_argument('--use_sem_cluster_init', type=int, default=0,
                    help='前 sem_cluster_rounds 轮用语义 KMeans 标签作 SupCon 监督 (1=启用)')
parser.add_argument('--sem_cluster_rounds', type=int, default=20,
                    help='语义标签 warm-start 生效轮数 (之后交还协同 KMeans)')
# ── 图对比退火 (reg_sem 随轮次退火到 0) ──
parser.add_argument('--reg_sem_anneal', type=int, default=0,
                    help='reg_sem 随轮次二次退火到 0 (1=启用, 语义只前期扶一把)')
# ── genre 真实标签 (离散语义, 非 MiniLM dense): 双视图图对比 + 初始化 ──
parser.add_argument('--use_genre_view', type=int, default=0,
                    help='genre 真实标签作 SupCon 第二视图 (图对比, 1=启用)')
parser.add_argument('--reg_genre', type=float, default=0.002,
                    help='genre 对比系数 (默认 0.002, 小于主对比 reg=0.005)')
parser.add_argument('--genre_view_mode', type=str, default='soft',
                    choices=['soft', 'hard'],
                    help='genre 正样本对定义: soft=共享任一genre / hard=主genre相等')
parser.add_argument('--reg_genre_anneal', type=int, default=0,
                    help='reg_genre 随轮次二次退火到 0 (1=启用)')
parser.add_argument('--use_genre_init', type=int, default=0,
                    help='同主 genre 的 item 初始 embedding 靠近 (1=启用)', )
parser.add_argument('--genre_shuffle', type=int, default=0,
                    help='null check: 随机打乱 genre 标签 (保持分布, 破坏对齐, 1=启用)')
# ── 双视图图对比 (KGCL 式): 协同图 vs 语义图跨视图 InfoNCE ──
parser.add_argument('--use_dual_view', type=int, default=0,
                    help='协同图↔语义图跨视图对比 (1=启用)')
parser.add_argument('--lambda_dual', type=float, default=0.002,
                    help='双视图对比系数 (绝对值, 默认 0.002 < reg=0.005)')
parser.add_argument('--dual_view_tau', type=float, default=0.2,
                    help='InfoNCE 温度 (默认 0.2)')
parser.add_argument('--dual_view_anneal', type=int, default=1,
                    help='lambda_dual 随轮次二次退火到 0 (1=启用)')
parser.add_argument('--dual_view_shuffle', type=int, default=0,
                    help='null check: 用打乱的语义图 (1=启用)')
# ── 语义去噪协同图对比: 原始图 vs 语义去噪图 ──
parser.add_argument('--use_denoised_view', type=int, default=0,
                    help='原始协同图视图 ↔ 语义去噪视图对比 (1=启用)')
parser.add_argument('--lambda_denoised', type=float, default=0.001,
                    help='去噪对比系数 (小, 默认 0.001 < reg=0.005)')
parser.add_argument('--denoised_tau', type=float, default=0.2,
                    help='去噪对比 InfoNCE 温度 (默认 0.2)')
parser.add_argument('--denoised_anneal', type=int, default=1,
                    help='lambda_denoised 随轮次二次退火到 0 (1=启用)')
parser.add_argument('--denoised_shuffle', type=int, default=0,
                    help='null check: 用打乱语义的去噪图 (1=启用)')
parser.add_argument('--denoised_delta', type=float, default=0.5,
                    help='语义去噪强度 (1-去噪比例, 越大语义影响越小, 0.5/0.7/0.8/0.9/1.0)')
# ── 语义正则 (软约束): embedding 不偏离语义锚点太远, 系数极小 ──
parser.add_argument('--use_sem_reg', type=int, default=0,
                    help='语义锚点正则 (软约束, 1=启用)')
parser.add_argument('--lambda_sem_reg', type=float, default=1e-4,
                    help='语义正则系数 (绝对值, 默认 1e-4)')
parser.add_argument('--sem_reg_shuffle', type=int, default=0,
                    help='null check: 随机化语义锚点 (1=启用)')
# ── 语义温和增强协同图对比: 只增不减 ──
parser.add_argument('--use_enhanced_view', type=int, default=0,
                    help='原始图 ↔ 语义增强视图对比 (1=启用)')
parser.add_argument('--lambda_enhanced', type=float, default=0.001,
                    help='增强对比系数 (默认 0.001)')
parser.add_argument('--enhanced_tau', type=float, default=0.2,
                    help='增强对比 InfoNCE 温度 (默认 0.2)')
parser.add_argument('--enhanced_anneal', type=int, default=1,
                    help='lambda_enhanced 随轮次二次退火到 0 (1=启用)')
parser.add_argument('--enhanced_shuffle', type=int, default=0,
                    help='null check: 打乱语义的增强图 (1=启用)')
# ── 冷门 item 语义补图: 只对冷门 item 用语义图弱传播 (热门不碰) ──
parser.add_argument('--use_cold_sem', type=int, default=0,
                    help='冷门 item 语义补边 (1=启用)')
parser.add_argument('--cold_alpha', type=float, default=0.1,
                    help='冷门语义传播强度 (默认 0.1)')
parser.add_argument('--cold_sem_shuffle', type=int, default=0,
                    help='null check: 打乱语义图 (1=启用)')
# ── 属性节点二部图 (语义→拓扑): item 通过独立属性节点间接获语义 ──
parser.add_argument('--use_attr_node', type=int, default=0,
                    help='属性节点传播 (语义→拓扑, 1=启用)')
parser.add_argument('--attr_node_alpha', type=float, default=0.1,
                    help='属性表示融合强度 (默认 0.1)')
parser.add_argument('--attr_node_anneal', type=int, default=1,
                    help='alpha 随轮次二次退火到 0 (1=启用)')
parser.add_argument('--attr_node_shuffle', type=int, default=0,
                    help='null check: 打乱 item-属性对应 (1=启用)')
# ── 评分层残差 (推理期语义传播): 训练纯协同, 只打分时让 CF 分数沿语义图传播 ──
parser.add_argument('--use_score_residual', type=int, default=0,
                    help='评分层语义残差 (推理期传播, 1=启用)')
parser.add_argument('--score_residual_lambda', type=float, default=0.1,
                    help='评分层残差强度 (默认 0.1)')
parser.add_argument('--score_residual_shuffle', type=int, default=0,
                    help='null check: 打乱语义图 (1=启用)')
# ── 语义图对比正则 (SemGCL): item 自身向量对齐其语义邻居均值, 系数固定小不退火 ──
parser.add_argument('--use_semgcl', type=int, default=1,
                    help='语义图对比正则: item 自身 vs 语义邻居 InfoNCE (1=启用)')
parser.add_argument('--lambda_semgcl', type=float, default=0.001,
                    help='SemGCL 对比系数 (固定, 不退火, 默认 0.001)')
parser.add_argument('--semgcl_tau', type=float, default=0.2,
                    help='SemGCL InfoNCE 温度 (默认 0.2)')
parser.add_argument('--semgcl_shuffle', type=int, default=0,
                    help='null check: 打乱语义图 (1=启用)')
# ── 语义社区边界: 语义只限定 MAD 交换范围 (不碰相似度/embedding), 用户 genre 画像 -> 社区 ──
parser.add_argument('--use_sem_community', type=int, default=1,
                    help='语义社区边界: MAD 锚点只与同社区用户交换 (1=启用)')
parser.add_argument('--sem_community_k', type=int, default=3,
                    help='语义社区数 K (IDF 加权 genre 画像上 KMeans, 默认 5)')
parser.add_argument('--sem_community_shuffle', type=int, default=0,
                    help='null check: 打乱 user->community 映射 (1=启用)')
parser.add_argument('--sem_community_min_pool', type=int, default=3,
                    help='社区内候选用户最小数, 低于则跳过聚合 (默认 3)')
parser.add_argument('--sem_community_lambda', type=float, default=1.0,
                    help='语义社区边界软硬: 1.0=硬边界(只同社区交换, 原逻辑), <1.0=软边界'
                         '(交换值=(1-λ)·全局trimmed中心+λ·社区trimmed中心, 小数据集防信息流收窄)')
# ── 社区内协同图: 语义社区划边界 + 社区内纯协同相似度建稀疏图 + 邻居加权平均 ──
parser.add_argument('--use_comm_graph', type=int, default=0,
                    help='社区内协同图聚合: 语义边界 + 协同稀疏图 + 邻居加权平均 (1=启用)')
parser.add_argument('--comm_graph_thresh', type=float, default=0.6,
                    help='建边相似度阈值 (默认 0.6, 越小图越密, 有全员聚合风险)')
parser.add_argument('--comm_graph_lambda', type=float, default=0.1,
                    help='聚合强度 lambda (保守插值 E_u=(1-lam)E_u+lam·agg, 默认 0.1)')
# ── 相似度分布诊断 (dump 每10轮的用户相似度降序序列统计) ──
parser.add_argument('--dump_sim_dist', type=int, default=0,
                    help='1=每10轮 dump 用户相似度分布统计 (诊断切组方法用)')
# ── 评估修正1: 打分前 L2 归一化 (掐断"负样本拉爆、test item 范数捡漏"伪信号) ──
parser.add_argument('--norm_emb', type=int, default=0,
                    help='1=打分用 L2 归一化 embedding (只比方向不比范数)')
# ── 断点续跑 (checkpoint): 每 N 轮保存训练全状态, 中断后可从中断处继续 ──
parser.add_argument('--resume', type=int, default=0,
                    help='1=从 checkpoint 断点续跑 (默认 0, 全新训练)')
parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                    help='checkpoint 保存目录 (默认 checkpoints)')
parser.add_argument('--checkpoint_interval', type=int, default=10,
                    help='每 N 轮保存一次 checkpoint (默认 10, 设 0 禁用)')
args = parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


config = vars(args)
set_seed(config['seed'])
if config['dataset'] == 'ml-1m':
    config['num_users'] = 6040
    config['num_items'] = 3706
elif config['dataset'] == '100k':
    config['num_users'] = 943
    config['num_items'] = 1682
elif config['dataset'] == 'lastfm-2k':
    config['num_users'] = 1869
    config['num_items'] = 4607
elif config['dataset'] == 'filmtrust':
    config['num_users'] = 1227
    config['num_items'] = 2059
else:
    pass
engine = MLPEngine(config)

# Logging (必须在语义加载之前初始化).
path = 'log/'
if args.name == "None":
    current_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
else:
    current_time = "{}".format(args.name)
logname = os.path.join(path, current_time+'.txt')
initLogging(logname)

# ── 语义 v2 (A+B): 语义初始化 + 逐物品门控 ──
if config.get('use_sem_gate', 0) or config.get('use_sem_view', 0) or config.get('use_sem_cluster_init', 0):
    _sem_path = os.path.join('data', config['dataset'], 'item_sem.pt')
    if os.path.exists(_sem_path):
        _sem_data = torch.load(_sem_path, map_location='cpu', weights_only=True)
        if isinstance(_sem_data, dict):
            _item_sem = _sem_data['item_sem'].float()
        else:
            _item_sem = _sem_data.float()
        engine.model.set_item_sem(_item_sem)
        logging.info(f'[SemGate v4] A: sem_frozen = L2_norm(MLP(384→64→32)(sem)), frozen')
        logging.info(f'[SemGate v4] B: item_emb = L2_norm(Xavier init), trainable')
        logging.info(f'[SemGate v4] C: sem_mlp = Linear(32→32) learnable projection')
        logging.info(f'[SemGate v4] D: fused = emb + β·(1-σ(gate))·(sem_mlp(sem_frozen) - emb)')
        logging.info(f"[SemGate v4] E: β(r) schedule={config['beta_schedule']}, gate_reg L2→0.5")
        logging.info(f'[SemGate v4] item_sem: {_item_sem.shape}, per-item learnable gate added')
    else:
        logging.info(f'[SemGate v4] WARNING: item_sem.pt not found at {_sem_path}, fallback to CF-only')

# ── genre 真实标签 (离散语义, 双视图图对比 + 初始化 + 正则 + 属性节点) ──
if config.get('use_genre_view', 0) or config.get('use_genre_init', 0) or config.get('use_sem_reg', 0) \
        or config.get('use_attr_node', 0):
    _genre_path = os.path.join('data', config['dataset'], 'item_genre.pt')
    if os.path.exists(_genre_path):
        _genre_data = torch.load(_genre_path, map_location='cpu', weights_only=True)
        engine.model.set_item_genre(_genre_data)
        logging.info(f"[Genre] 真实标签已加载: multi_hot={_genre_data['multi_hot'].shape}, "
                     f"mode={config['genre_view_mode']}, reg_genre={config['reg_genre']}, "
                     f"init={config['use_genre_init']}")
        if config.get('use_attr_node', 0):
            logging.info(f"[AttrNode] 属性节点二部图: alpha={config['attr_node_alpha']}, "
                         f"anneal={config['attr_node_anneal']}, shuffle={config['attr_node_shuffle']}")
    else:
        logging.info(f'[Genre] WARNING: item_genre.pt not found at {_genre_path}, fallback to CF-only')

# ── 双视图图对比: 协同图 + 语义图 ──
if config.get('use_dual_view', 0) or config.get('use_denoised_view', 0) or config.get('use_enhanced_view', 0) \
        or config.get('use_cold_sem', 0) or config.get('use_score_residual', 0) \
        or config.get('use_semgcl', 0):
    _d = config.get('denoised_delta', 0.5)
    if _d == 0.5:
        _graph_path = os.path.join('data', config['dataset'], 'item_graphs.pt')
    else:
        _graph_path = os.path.join('data', config['dataset'], f'item_graphs_d{_d:g}.pt')
    if os.path.exists(_graph_path):
        _graphs = torch.load(_graph_path, map_location='cpu', weights_only=True)
        engine.model.set_item_graphs(_graphs)
        logging.info(f"[DualView] 图已加载: A_cf={_graphs['A_cf_norm'].shape}, "
                     f"lambda={config['lambda_dual']}, tau={config['dual_view_tau']}, "
                     f"anneal={config['dual_view_anneal']}, shuffle={config['dual_view_shuffle']}")
        if config.get('use_denoised_view', 0):
            logging.info(f"[DenoisedView] 语义去噪图对比: lambda={config['lambda_denoised']}, "
                         f"tau={config['denoised_tau']}, anneal={config['denoised_anneal']}, "
                         f"shuffle={config['denoised_shuffle']}, delta={config['denoised_delta']}")
        if config.get('use_enhanced_view', 0):
            logging.info(f"[EnhancedView] 语义温和增强图对比: lambda={config['lambda_enhanced']}, "
                         f"tau={config['enhanced_tau']}, anneal={config['enhanced_anneal']}, "
                         f"shuffle={config['enhanced_shuffle']}")
        if config.get('use_cold_sem', 0):
            logging.info(f"[ColdSem] 冷门 item 语义补边: alpha={config['cold_alpha']}, "
                         f"shuffle={config['cold_sem_shuffle']}")
        if config.get('use_score_residual', 0):
            logging.info(f"[ScoreResidual] 评分层语义残差: lambda={config['score_residual_lambda']}, "
                         f"shuffle={config['score_residual_shuffle']}")
        if config.get('use_semgcl', 0):
            logging.info(f"[SemGCL] 语义图对比正则: lambda={config['lambda_semgcl']}, "
                         f"tau={config['semgcl_tau']}, shuffle={config['semgcl_shuffle']}")
    else:
        logging.info(f'[DualView] WARNING: item_graphs.pt not found at {_graph_path}, fallback to CF-only')

# Load Data
dataset_dir = "data/" + config['dataset'] + "/" + "ratings.dat"
if config['dataset'] == "ml-1m":
    rating = pd.read_csv(dataset_dir, sep='::', header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "100k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "lastfm-2k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
elif config['dataset'] == "filmtrust":
    rating = pd.read_csv(dataset_dir, sep="\t", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    rating = rating.sort_values(by='uid', ascending=True)
else:
    pass
# Reindex
user_id = rating[['uid']].drop_duplicates().reindex()
user_id['userId'] = np.arange(len(user_id))
rating = pd.merge(rating, user_id, on=['uid'], how='left')
item_id = rating[['mid']].drop_duplicates()
item_id['itemId'] = np.arange(len(item_id))
rating = pd.merge(rating, item_id, on=['mid'], how='left')
rating = rating[['userId', 'itemId', 'rating', 'timestamp']]
logging.info('Range of userId is [{}, {}]'.format(rating.userId.min(), rating.userId.max()))
logging.info('Range of itemId is [{}, {}]'.format(rating.itemId.min(), rating.itemId.max()))
logging.info(str(args))

# ── 冷门 item 集合: 按 item 协同度 (被多少不同用户交互) bottom 20% ──
item_degree = rating.groupby('itemId')['userId'].nunique()
cold_thresh = item_degree.quantile(0.2)
cold_item_set = set(item_degree[item_degree <= cold_thresh].index.tolist())
engine.cold_item_set = cold_item_set
logging.info(f'[ColdItem] 冷门阈值(协同度)={cold_thresh:.0f}, 冷门 item={len(cold_item_set)}/{config["num_items"]}')

# DataLoader for training
sample_generator = SampleGenerator(ratings=rating)

validate_data = sample_generator.validate_data
test_data = sample_generator.test_data

# ── 本地语义画像 -> 服务器社区划分 ────────────────────────────────────────
# 先完成 leave-one-out，再由每个客户端仅使用 train_ratings 构建画像。
# 训练脚本在单进程中模拟客户端上传，但数据流与部署语义保持一致：
# 客户端上传画像，服务器只接收画像矩阵并返回社区标签；验证/测试交互不进入画像。
if config.get('use_sem_community', 0) or config.get('use_comm_graph', 0):
    _genre_path = os.path.join('data', config['dataset'], 'item_genre.pt')
    if os.path.exists(_genre_path):
        _genre_data = torch.load(_genre_path, map_location='cpu', weights_only=True)
        _genre_mh = _genre_data['multi_hot'].float().numpy()
        _df_g = (_genre_mh > 0).sum(axis=0)
        _idf = np.log((_genre_mh.shape[0] + 1.0) / (_df_g + 1.0)) + 1.0

        # 客户端本地构建 p_u，仅使用该客户端的训练交互集合 I_u^train。
        _profiles = np.zeros((config['num_users'], _genre_mh.shape[1]), dtype=np.float32)
        for _uid, _grp in sample_generator.train_ratings.groupby('userId'):
            _its = _grp['itemId'].unique().astype(np.int64)
            _profiles[int(_uid)] = (_genre_mh[_its] * _idf[None, :]).sum(axis=0)
        _profiles /= np.linalg.norm(_profiles, axis=1, keepdims=True).clip(min=1e-8)
        logging.info('[SemCommunity] clients built local profiles from train-only interactions: '
                     f'shape={_profiles.shape}')

        # 服务器端接收画像并进行 K-means 社区划分。
        from sklearn.cluster import KMeans
        _km = KMeans(n_clusters=config['sem_community_k'], n_init=10,
                     random_state=config['seed'])
        _labels = _km.fit_predict(_profiles)
        if config.get('sem_community_shuffle', 0):
            _rng = np.random.default_rng(config['seed'] + 999)
            _labels = _rng.permutation(_labels)
        _user_comm = {int(_uid): int(_labels[_uid]) for _uid in range(config['num_users'])}
        engine.set_user_community(_user_comm)
        logging.info('[SemCommunity] server clustered uploaded profiles and returned labels: '
                     f'K={config["sem_community_k"]}')
    else:
        logging.info(f'[SemCommunity] WARNING: item_genre.pt not found, fallback to CF-only')

# ── 全量排序评估: 构建排除集合 (train+val 已交互 item) ──
exclude_test = (pd.concat([sample_generator.train_ratings, sample_generator.val_ratings])
                .groupby('userId')['itemId'].apply(set).to_dict())

hit_ratio_list = []
ndcg_list = []
val_hr_list = []
val_ndcg_list = []
train_loss_list = []
test_loss_list = []
val_loss_list = []
full_test_recall10_list = []
full_test_ndcg10_list = []
best_val_hr = 0
final_test_round = 0

def _mean_loss(log):
    """Convert per-user loss dictionary (or scalar) to one scalar for logging."""
    if isinstance(log, dict):
        vals = [float(v) for v in log.values() if v is not None]
        return float(np.mean(vals)) if vals else float('nan')
    try:
        return float(log)
    except Exception:
        return float('nan')

# ── 中间状态保存 (best round 的每用户全量预测分数, 供离线计算任意指标) ──
_save_dir = os.path.join('save', config['dataset'], config['name'])
os.makedirs(_save_dir, exist_ok=True)
_save_test_items = test_data[1].numpy()
_save_val_items = validate_data[1].numpy()

# ── 断点续跑 (checkpoint) ──
_ckpt_path = os.path.join(config['checkpoint_dir'], f"{config['name']}_ckpt.pt")


def _save_training_ckpt(path, round_next):
    """保存训练全状态, 供中断后从中断处继续."""
    ckpt = {
        'round': round_next,
        # engine 跨轮状态
        'client_model_params': engine.client_model_params,
        'server_model_param': engine.server_model_param,
        'item_clusters': engine.item_clusters,
        'labels': engine.labels,
        'count': engine.count,
        'item_clusters_history': engine.item_clusters_history,
        'sim_dist_history': engine.sim_dist_history,
        'sim_dist_rounds': engine.sim_dist_rounds,
        # train.py 指标列表
        'hit_ratio_list': hit_ratio_list,
        'ndcg_list': ndcg_list,
        'val_hr_list': val_hr_list,
        'val_ndcg_list': val_ndcg_list,
        'train_loss_list': train_loss_list,
        'test_loss_list': test_loss_list,
        'val_loss_list': val_loss_list,
        'full_test_recall10_list': full_test_recall10_list,
        'full_test_ndcg10_list': full_test_ndcg10_list,
        'best_val_hr': best_val_hr,
        'final_test_round': final_test_round,
        # 随机状态 (复现采样轨迹)
        'random_state': random.getstate(),
        'np_random_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'torch_cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(ckpt, path)
    logging.info(f'[Checkpoint] saved round={round_next - 1} -> {path}')


start_round = 0
if config.get('resume', 0):
    # 优先读中途 checkpoint (_ckpt.pt), 否则读训练完成保留的 final checkpoint (_final.pt)
    _final_path = _ckpt_path.replace('_ckpt.pt', '_final.pt')
    _resume_path = _ckpt_path if os.path.exists(_ckpt_path) else (_final_path if os.path.exists(_final_path) else None)
    if _resume_path is not None and os.path.exists(_resume_path):
        _ckpt = torch.load(_resume_path, map_location='cpu', weights_only=False)
        start_round = _ckpt['round']
        engine.client_model_params = _ckpt['client_model_params']
        engine.server_model_param = _ckpt['server_model_param']
        engine.item_clusters = _ckpt['item_clusters']
        engine.labels = _ckpt['labels']
        engine.count = _ckpt['count']
        engine.item_clusters_history = _ckpt['item_clusters_history']
        engine.sim_dist_history = _ckpt.get('sim_dist_history', [])
        engine.sim_dist_rounds = _ckpt.get('sim_dist_rounds', [])
        hit_ratio_list = _ckpt['hit_ratio_list']
        ndcg_list = _ckpt['ndcg_list']
        val_hr_list = _ckpt['val_hr_list']
        val_ndcg_list = _ckpt['val_ndcg_list']
        train_loss_list = _ckpt['train_loss_list']
        test_loss_list = _ckpt['test_loss_list']
        val_loss_list = _ckpt['val_loss_list']
        full_test_recall10_list = _ckpt['full_test_recall10_list']
        full_test_ndcg10_list = _ckpt['full_test_ndcg10_list']
        best_val_hr = _ckpt['best_val_hr']
        final_test_round = _ckpt['final_test_round']
        random.setstate(_ckpt['random_state'])
        np.random.set_state(_ckpt['np_random_state'])
        torch.set_rng_state(_ckpt['torch_rng_state'])
        if _ckpt.get('torch_cuda_rng_state') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(_ckpt['torch_cuda_rng_state'])
        logging.info(f'[Checkpoint] resumed, next round = {start_round} / {config["num_round"]}')
    else:
        logging.info(f'[Checkpoint] WARNING: resume=1 but {_ckpt_path} not found, start from scratch')
        start_round = 0

for round in range(start_round, config['num_round']):
    logging.info('-' * 80)
    logging.info('Round {} starts !'.format(round))

    all_train_data = sample_generator.store_all_train_data(config['num_negative'])
    num_inter = sample_generator.num_inter
    logging.info('-' * 80)
    logging.info('Training phase!')
    # v4: 通知模型当前轮次 (用于 β 渐进退火 / reg_sem 退火 / reg_genre 退火 / dual_view 退火 / 去噪图退火 / 增强图退火)
    if config.get('use_sem_gate', 0) or config.get('use_sem_view', 0) or config.get('use_sem_cluster_init', 0) \
            or config.get('use_genre_view', 0) or config.get('use_dual_view', 0) or config.get('use_denoised_view', 0) \
            or config.get('use_enhanced_view', 0) or config.get('use_attr_node', 0):
        engine.model.set_round(round)
    tr_loss = engine.fed_train_a_round(all_train_data,round_id=round)
    # break
    train_loss_list.append(tr_loss)
    logging.info('[Train Loss Epoch {}] {:.6f}'.format(round, _mean_loss(tr_loss)))

    logging.info('-' * 80)
    logging.info('Testing phase!')
    hit_ratio, ndcg, cold_hr, te_loss = engine.fed_evaluate(test_data)
    test_loss_list.append(te_loss)
    logging.info('[Test Loss Epoch {}] {:.6f}'.format(round, _mean_loss(te_loss)))
    # break
    logging.info('[Testing Epoch {}] HR = {:.4f}, NDCG = {:.4f}, ColdHR = {:.4f}'.format(round, hit_ratio, ndcg, cold_hr))
    hit_ratio_list.append(hit_ratio)
    ndcg_list.append(ndcg)

    # ── 全量排序评估 (Recall@K / NDCG@K, 排除 train+val 已交互) ──
    recalls, full_ndcgs = engine.fed_evaluate_full(test_data, exclude_items=exclude_test,
                                                   k_list=(10, 20, 50))
    full_test_recall10_list.append(recalls[10])
    full_test_ndcg10_list.append(full_ndcgs[10])
    logging.info('[Full-Rank Test Epoch {}] Recall@10={:.4f} Recall@20={:.4f} Recall@50={:.4f} | '
                 'NDCG@10={:.4f} NDCG@20={:.4f} NDCG@50={:.4f}'.format(
        round, recalls[10], recalls[20], recalls[50],
        full_ndcgs[10], full_ndcgs[20], full_ndcgs[50]))

    logging.info('-' * 80)
    logging.info('Validating phase!')
    val_hit_ratio, val_ndcg, val_cold_hr, v_loss = engine.fed_evaluate(validate_data)
    val_loss_list.append(v_loss)
    logging.info('[Val Loss Epoch {}] {:.6f}'.format(round, _mean_loss(v_loss)))
    logging.info(
        '[Evluating Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, val_hit_ratio, val_ndcg))
    val_hr_list.append(val_hit_ratio)
    val_ndcg_list.append(val_ndcg)

    if val_hit_ratio >= best_val_hr:
            best_val_hr = val_hit_ratio
            final_test_round = round
            # 保存中间状态 (best round 的每用户全量预测分数, 供离线计算任意指标)
            _pred = engine.get_user_scores_all_items()
            np.save(os.path.join(_save_dir, 'pred_scores.npy'), _pred)
            np.save(os.path.join(_save_dir, 'test_items.npy'), _save_test_items)
            np.save(os.path.join(_save_dir, 'val_items.npy'), _save_val_items)

    # ── 断点续跑: 每 checkpoint_interval 轮保存一次全状态 ──
    if config.get('checkpoint_interval', 0) > 0 and \
            ((round + 1) % config['checkpoint_interval'] == 0 or round == config['num_round'] - 1):
        _save_training_ckpt(_ckpt_path, round + 1)

# ── 训练正常完成: 保留 checkpoint (改名 final, 供续跑 num_round 更大的实验) ──
# 注意: Best HR 若出现在最后一轮说明未收敛, 需要用 --resume 1 --num_round 150 续跑,
#       所以完成时绝不能删 checkpoint.
if os.path.exists(_ckpt_path):
    try:
        _final_path = _ckpt_path.replace('_ckpt.pt', '_final.pt')
        os.replace(_ckpt_path, _final_path)
        logging.info(f'[Checkpoint] training complete, kept {_final_path} (resume with --resume 1 --num_round N)')
    except OSError:
        pass

current_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
str = current_time + '-' + 'latent_dim: ' + str(config['latent_dim']) + '-' + 'lr: ' + str(config['lr']) + '-' + \
      'clients_sample_ratio: ' + str(config['clients_sample_ratio']) + '-' + 'num_round: ' + str(config['num_round']) \
      + '-' + 'negatives: ' + str(config['num_negative']) + '-' + 'lr_eta: ' + str(config['lr_eta']) + '-' + \
      'batch_size: ' + str(config['batch_size']) + '-' + 'hr: ' + str(hit_ratio_list[final_test_round]) + '-' \
      + 'ndcg: ' + str(ndcg_list[final_test_round]) + '-' + 'best_round: ' + str(final_test_round) + '-' + \
      'optimizer: ' + config['optimizer'] + '-' + 'l2_regularization: ' + str(config['l2_regularization'])
file_name = "sh_result/"+config['dataset']+".txt"
with open(file_name, 'a') as file:
    file.write(str + '\n')

logging.info('PFedRec')
logging.info('clients_sample_ratio: {}, lr_eta: {}, bz: {}, lr: {}, dataset: {}, factor: {}, negatives: {}'.
             format(config['clients_sample_ratio'], config['lr_eta'], config['batch_size'], config['lr'],
                    config['dataset'], config['latent_dim'], config['num_negative']))

logging.info('Best test hr: {}, ndcg: {} at round {}'.format(hit_ratio_list[final_test_round],
                                                             ndcg_list[final_test_round],
                                                             final_test_round))
logging.info('Best test Recall@10 (full-rank): {}, NDCG@10 (full-rank): {} at round {}'.format(
    full_test_recall10_list[final_test_round],
    full_test_ndcg10_list[final_test_round],
    final_test_round))
