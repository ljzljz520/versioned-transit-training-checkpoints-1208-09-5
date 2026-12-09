"""确定性的一跳消息传递客流模型。

预测分（站 s -> 站 t）：
    score(s, t) = bias + node_w[s] + node_w[t]
                  + mean_{e in out(s)} edge_w[e] + mean_{e in in(t)} edge_w[e]

训练对一批行程做平方损失 SGD。核心梯度函数 ``_batch_gradients`` 只按
行程在批次中的位置与站点/边的全局编号做累加（``np.add.at``），浮点
求和顺序与"哪个进程席位认领这条行程"完全无关。分区路径传入 0/1 席位
掩码复用同一个函数，因此集中训练与多席位训练在同样全局批次下逐位
相同，换席位读档续训也不引入任何额外误差。
"""

from __future__ import annotations

import numpy as np

from .schema import Network, TrainingState, TripSet

LEARNING_RATE = 0.05


def init_state(network: Network, trips: TripSet, global_seed: int = 20261209) -> TrainingState:
    """从初始权重开训。RNG 只按规范顺序抽取一次，结果可复现。"""
    rng = np.random.default_rng(global_seed)
    node_w = rng.normal(0.0, 0.1, size=network.n_stations).astype(np.float64)
    edge_w = rng.normal(0.0, 0.1, size=network.n_edges).astype(np.float64)
    bias = float(rng.normal(0.0, 0.05))
    return TrainingState(
        version=network.version,
        step=0,
        consumed=0,
        node_w=node_w,
        edge_w=edge_w,
        bias=bias,
        topology_digest=network.digest(),
        trip_digest=trips.digest(),
        global_seed=global_seed,
        history=[],
    )


def _build_adjacency(network: Network):
    n, e = network.n_stations, network.n_edges
    out_lists: list[list[int]] = [[] for _ in range(n)]
    in_lists: list[list[int]] = [[] for _ in range(n)]
    for edge_id in range(e):
        out_lists[int(network.edge_src[edge_id])].append(edge_id)
        in_lists[int(network.edge_dst[edge_id])].append(edge_id)
    return out_lists, in_lists


def predict(
    network: Network,
    state: TrainingState,
    src: np.ndarray,
    dst: np.ndarray,
    out_lists: list[list[int]] | None = None,
    in_lists: list[list[int]] | None = None,
) -> np.ndarray:
    """对任意 (src, dst) 行程数组给出预测分，float64。"""
    if out_lists is None or in_lists is None:
        out_lists, in_lists = _build_adjacency(network)
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    scores = np.full(src.shape[0], state.bias, dtype=np.float64)
    scores += state.node_w[src] + state.node_w[dst]

    out_terms = np.empty(src.shape[0], dtype=np.float64)
    in_terms = np.empty(dst.shape[0], dtype=np.float64)
    for i in range(src.shape[0]):
        edges_s = out_lists[int(src[i])]
        edges_t = in_lists[int(dst[i])]
        out_terms[i] = state.edge_w[edges_s].mean() if edges_s else 0.0
        in_terms[i] = state.edge_w[edges_t].mean() if edges_t else 0.0
    return scores + out_terms + in_terms


def held_out_scores(network: Network, state: TrainingState) -> dict[int, float]:
    """每个留出站的预测分：以固定虚拟源站（编号 0）到该留出站。"""
    held = network.held_out_indices()
    if held.size == 0:
        return {}
    out_lists, in_lists = _build_adjacency(network)
    src = np.zeros(held.shape[0], dtype=np.int64)
    vals = predict(network, state, src, held, out_lists, in_lists)
    return {int(s): float(v) for s, v in zip(held, vals)}


def _batch_gradients(
    network: Network,
    state: TrainingState,
    src: np.ndarray,
    dst: np.ndarray,
    labels: np.ndarray,
    out_lists: list[list[int]],
    in_lists: list[list[int]],
    mask: np.ndarray | None = None,
):
    """共享梯度内核。

    mask 为 None 时是整批集中训练；否则是 0/1 席位掩码。被掩码行程的
    上游梯度严格为 0，参与 np.add.at 也不改变累加结果与顺序。归一化
    分母始终是全局批大小 b，保证各席位分片之和等于整批梯度。
    """
    b = src.shape[0]
    scores = predict(network, state, src, dst, out_lists, in_lists)
    raw_err = scores - labels
    if mask is None:
        eff_err = raw_err
        loss = float(np.mean(raw_err * raw_err))
        active = b
    else:
        eff_err = raw_err * mask
        loss = float(((raw_err * raw_err) * mask).sum() / max(float(mask.sum()), 1.0))
        active = int(mask.sum())

    grad_scale = (2.0 / b) * LEARNING_RATE
    g = eff_err * grad_scale

    grad_node = np.zeros(network.n_stations, dtype=np.float64)
    np.add.at(grad_node, src, g)
    np.add.at(grad_node, dst, g)

    grad_edge = np.zeros(network.n_edges, dtype=np.float64)
    for i in range(b):
        gi = g[i]
        if gi == 0.0:
            continue
        edges_s = out_lists[int(src[i])]
        edges_t = in_lists[int(dst[i])]
        if edges_s:
            np.add.at(grad_edge, edges_s, gi / len(edges_s))
        if edges_t:
            np.add.at(grad_edge, edges_t, gi / len(edges_t))

    return grad_node, grad_edge, float(g.sum()), loss, active


def _apply(state: TrainingState, grad_node, grad_edge, grad_bias) -> None:
    state.node_w -= grad_node
    state.edge_w -= grad_edge
    state.bias -= grad_bias


def train_step(
    network: Network,
    trips: TripSet,
    state: TrainingState,
    batch_size: int,
    out_lists: list[list[int]] | None = None,
    in_lists: list[list[int]] | None = None,
    mask: np.ndarray | None = None,
) -> dict:
    """消费接下来的一个全局批次并做一步 SGD。

    mask=None 为集中式；传入与批次等长的 0/1 掩码即某席位的分片更新。
    """
    if out_lists is None or in_lists is None:
        out_lists, in_lists = _build_adjacency(network)

    start = state.consumed
    end = min(start + batch_size, trips.n_trips)
    if start >= trips.n_trips:
        raise StopIteration("所有行程均已消费完毕")

    src = trips.src[start:end]
    dst = trips.dst[start:end]
    labels = trips.labels[start:end]

    grad_node, grad_edge, grad_bias, loss, active = _batch_gradients(
        network, state, src, dst, labels, out_lists, in_lists, mask
    )
    _apply(state, grad_node, grad_edge, grad_bias)

    state.step += 1
    state.consumed = end
    summary = {
        "step": state.step,
        "loss": loss,
        "trip_start": int(start),
        "trip_end": int(end),
        "batch": int(active),
    }
    state.history.append(summary)
    return summary


def train_on_batch(
    network: Network,
    state: TrainingState,
    src: np.ndarray,
    dst: np.ndarray,
    labels: np.ndarray,
    out_lists: list[list[int]],
    in_lists: list[list[int]],
    start: int,
    end: int,
    mask: np.ndarray | None = None,
) -> dict:
    """对调用方给定的同一全局批次，先算梯度、再做一次 SGD 更新。

    分布式驱动把各席位的掩码梯度先累加成总梯度，再统一更新一次参数，
    因此与集中式整批单步在数学和浮点上完全等价。游标由调用方管理。
    """
    grad_node, grad_edge, grad_bias, loss, active = _batch_gradients(
        network, state, src, dst, labels, out_lists, in_lists, mask
    )
    _apply(state, grad_node, grad_edge, grad_bias)
    state.step += 1
    state.consumed = end
    return {
        "step": state.step,
        "loss": loss,
        "trip_start": int(start),
        "trip_end": int(end),
        "batch": int(active),
    }


def batch_gradient(
    network: Network,
    state: TrainingState,
    src: np.ndarray,
    dst: np.ndarray,
    labels: np.ndarray,
    out_lists: list[list[int]],
    in_lists: list[list[int]],
    mask: np.ndarray | None = None,
):
    """只算梯度不更新，供多席位把分片梯度累加成总梯度。"""
    return _batch_gradients(
        network, state, src, dst, labels, out_lists, in_lists, mask
    )
