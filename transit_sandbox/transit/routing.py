"""历史图上的可通行边打分与签发路径复演。

打分沿用同一个一跳消息传递模型：对历史季度图与该季度训练状态，
边 e 的通行分 = 该边作为一条 (src, dst) 行程时的预测分。

纯函数、只读网络与参数，按边的全局编号逐条计算；结果与调用方是
"整图一次算" 还是 "按行政区拆分后逐区算" 无关——两种调用复用
``model.predict``，逐边只依赖自身参数，不累加任何跨区量。

复演规则（签发路径验收用）：
  * 候选边必须存在于该季度图（时序隔离，新桥等未建成设施绝不混入）；
  * 该边通行分 >= 阈值；
  * 起点可为行程任意一端，逐段沿可通行边前进。
"""

from __future__ import annotations

import numpy as np

from . import model
from .schema import Network, TrainingState

# 通行分阈值：低于它的路段视为该季度不可步行通过
DEFAULT_THRESHOLD = 0.9


def score_edges(
    network: Network,
    state: TrainingState,
    out_lists: list | None = None,
    in_lists: list | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """对整张历史图的每条边给出通行分（float64，长度 = n_edges）。"""
    if out_lists is None or in_lists is None:
        out_lists, in_lists = model._build_adjacency(network)
    s = np.asarray(network.edge_src, dtype=np.int64)
    t = np.asarray(network.edge_dst, dtype=np.int64)
    return model.predict(network, state, s, t, out_lists, in_lists)


def score_edges_by_district(
    network: Network,
    state: TrainingState,
    district_of: np.ndarray,
    out_lists: list | None = None,
    in_lists: list | None = None,
) -> np.ndarray:
    """按行政区拆分后逐区算，再拼回全图顺序。

    ``district_of`` 是每个站点（季度内下标）所属行政区编号；拆分只影响
    "哪批边一起算"，不改变任何一条边的公式，因此与整图直算逐位一致。
    合并行政区只是把多段下标并回同一组，同样不改变结果。
    """
    district_of = np.asarray(district_of, dtype=np.int64)
    if district_of.shape[0] != network.n_stations:
        raise ValueError("district_of 长度与站点数不符")
    if out_lists is None or in_lists is None:
        out_lists, in_lists = model._build_adjacency(network)

    src = np.asarray(network.edge_src, dtype=np.int64)
    dst = np.asarray(network.edge_dst, dtype=np.int64)
    scores = np.empty(network.n_edges, dtype=np.float64)

    order = np.argsort(district_of[src], kind="stable")
    boundaries = np.nonzero(np.diff(district_of[src[order]]))[0] + 1
    for chunk in np.split(order, boundaries):
        if chunk.size == 0:
            continue
        scores[chunk] = model.predict(
            network, state, src[chunk], dst[chunk], out_lists, in_lists
        )
    return scores


def is_passable(score: float, threshold: float = DEFAULT_THRESHOLD) -> bool:
    return float(score) >= float(threshold)


def trace_steps(
    network: Network,
    state: TrainingState,
    origin_key: np.ndarray | list[int],
    out_lists: list | None = None,
    in_lists: list | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """沿可通行有向边从起点逐步走一遍，返回沿途站点与每段得分。

    返回值每项::

        {"from_key", "to_key", "edge_id", "score", "passable"}

    只走存在于该季度图中的边；遇到无可用出边即停止（记录 ``stopped``）。
    """
    if out_lists is None or in_lists is None:
        out_lists, in_lists = model._build_adjacency(network)
    scores = score_edges(network, state, out_lists, in_lists, threshold)
    key_to_index = {int(k): i for i, k in enumerate(network.station_ids)}

    src = np.asarray(network.edge_src, dtype=np.int64)
    dst = np.asarray(network.edge_dst, dtype=np.int64)

    origin = [int(k) for k in origin_key]
    if len(origin) < 2:
        return []
    steps: list[dict] = []
    for a_key, b_key in zip(origin, origin[1:]):
        if a_key not in key_to_index or b_key not in key_to_index:
            steps.append(
                {
                    "from_key": a_key,
                    "to_key": b_key,
                    "edge_id": None,
                    "score": None,
                    "passable": False,
                    "reason": "edge_missing_in_era",
                }
            )
            break
        a = key_to_index[a_key]
        b = key_to_index[b_key]
        candidates = np.nonzero((src == a) & (dst == b))[0]
        if candidates.size == 0:
            steps.append(
                {
                    "from_key": a_key,
                    "to_key": b_key,
                    "edge_id": None,
                    "score": None,
                    "passable": False,
                    "reason": "edge_missing_in_era",
                }
            )
            break
        edge_id = int(candidates[0])
        score = float(scores[edge_id])
        ok = is_passable(score, threshold)
        steps.append(
            {
                "from_key": a_key,
                "to_key": b_key,
                "edge_id": edge_id,
                "score": score,
                "passable": ok,
            }
        )
        if not ok:
            break
    return steps


def path_is_passable(steps: list[dict]) -> bool:
    """整条路径都能走通（每段都命中可通行边，且无中途截断）。"""
    return bool(steps) and all(s["passable"] for s in steps)
