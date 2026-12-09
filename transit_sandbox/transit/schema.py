"""线网拓扑与训练状态的核心数据结构。

站点与边一律使用规范化整数编号：站点按 station id 升序为 0..N-1，
边按 (src, dst) 升序后的下标作为 edge id。训练中的全部聚合都按这套
规范顺序进行，因此数值结果与进程席位（分区）无关，只取决于已消费的
行程游标和参数本身——这是断点恢复逐位一致的基础。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


class TopologyError(ValueError):
    """读档时拓扑摘要与线网文件不匹配。"""


@dataclass(frozen=True)
class Network:
    version: str
    station_ids: np.ndarray          # int64, 0..N-1 规范编号
    station_names: np.ndarray        # <U 字符串，与 station_ids 对齐
    is_boundary: np.ndarray          # bool，边界站
    is_held_out: np.ndarray          # bool，留出站（只预测不训练）
    edge_src: np.ndarray             # int64
    edge_dst: np.ndarray             # int64
    edge_weights: np.ndarray         # float64，线路固有属性（不参与训练）

    @property
    def n_stations(self) -> int:
        return int(self.station_ids.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_src.shape[0])

    def held_out_indices(self) -> np.ndarray:
        return np.nonzero(self.is_held_out)[0].astype(np.int64)

    def boundary_indices(self) -> np.ndarray:
        return np.nonzero(self.is_boundary)[0].astype(np.int64)

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.version.encode("utf-8"))
        h.update(self.n_stations.to_bytes(8, "little"))
        h.update(np.ascontiguousarray(self.edge_src, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.edge_dst, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.is_boundary, dtype=np.uint8).tobytes())
        h.update(np.ascontiguousarray(self.is_held_out, dtype=np.uint8).tobytes())
        return h.hexdigest()

    def adjacency(self) -> list[np.ndarray]:
        """每个站点的出边邻居列表（惰性构建，界面展示用）。"""
        adj: list[list[int]] = [[] for _ in range(self.n_stations)]
        src = self.edge_src
        dst = self.edge_dst
        for e in range(self.n_edges):
            adj[int(src[e])].append(int(dst[e]))
        return [np.asarray(nb, dtype=np.int64) for nb in adj]


@dataclass
class TripSet:
    """某个线网版本的全量行程，按 trip id 升序即消费顺序。"""

    version: str
    src: np.ndarray                   # int64
    dst: np.ndarray                   # int64
    labels: np.ndarray                # float64，目标客流
    trip_ids: np.ndarray = field(default=None)  # int64，缺省等于下标

    def __post_init__(self) -> None:
        n = self.src.shape[0]
        if self.trip_ids is None:
            self.trip_ids = np.arange(n, dtype=np.int64)

    @property
    def n_trips(self) -> int:
        return int(self.src.shape[0])

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.version.encode("utf-8"))
        h.update(np.ascontiguousarray(self.src, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.dst, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.labels, dtype=np.float64).tobytes())
        return h.hexdigest()


@dataclass
class TrainingState:
    """一次训练（或读档续训）的完整可序列化状态。

    分区布局不进状态：它只决定行程由哪个进程席位认领，聚合仍按全局
    规范顺序，所以换席位续训不改变任何数值。
    """

    version: str
    step: int
    consumed: int                     # 已消费行程数（全规范行程表中的游标）
    node_w: np.ndarray                # float64, 长度 N
    edge_w: np.ndarray                # float64, 长度 E
    bias: float
    topology_digest: str
    trip_digest: str
    global_seed: int
    history: list[dict] = field(default_factory=list)  # 每步 loss 等摘要

    def params_digest(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.node_w, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.edge_w, dtype=np.float64).tobytes())
        h.update(np.float64(self.bias).tobytes())
        h.update(self.step.to_bytes(8, "little"))
        h.update(self.consumed.to_bytes(8, "little"))
        return h.hexdigest()
