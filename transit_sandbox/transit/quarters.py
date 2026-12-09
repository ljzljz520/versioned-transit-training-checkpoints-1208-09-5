"""按季留存的历史线网。

每季度一张独立拓扑，站点与边都带生命周期：
  * 站点有开张/拆除季度；
  * 边有建成/停用季度。

关键约束：
  * 后来拆掉的老站点，在其存续季度里必须仍然存在（历史图可见）；
  * 当年尚未建成的「新桥」等设施，在其建成季度之前绝不出现在历史图里；
  * 每个季度目录独立落盘，互不可见。

同一站名可以出现在不同季度对应不同实体（例如旧木桥与新桥都叫「新桥」），
因此跨季识别一律使用全局站号 station_ids，而不是站名。
"""

from __future__ import annotations

import numpy as np

from . import checkpoints as cp
from .schema import Network, TripSet

# 六个季度，按时间顺序排列；季度下标即生命周期比较用的序号
ERAS: tuple[str, ...] = (
    "1880Q1",
    "1880Q2",
    "1880Q3",
    "1881Q1",
    "1881Q2",
    "1881Q3",
)

# 全局站号 -> 站名。0..23 为原沙盘 24 站；24 为早期木桥（后拆），
# 与 6 号「新桥」（后建）同名，用于同名站身份识别。
NAME_BY_KEY: dict[int, str] = {
    0: "中央",
    1: "北苑",
    2: "西港",
    3: "东山",
    4: "南湖",
    5: "临河",
    6: "新桥",        # 新桥，1881Q1 建成
    7: "古城",        # 1881Q2 拆除
    8: "大学城",
    9: "机场",
    10: "会展",
    11: "体育",
    12: "医疗",
    13: "科技园",
    14: "物流",
    15: "行政",
    16: "文旅",
    17: "制造",
    18: "湿地",
    19: "口岸",
    20: "高铁",
    21: "副中心",
    22: "老城",       # 1881Q1 拆除
    23: "新区",       # 1880Q2 开张
    24: "新桥",       # 早期木桥，1881Q1 拆除，与 6 号同名不同实体
}

# key -> (开张季度下标, 拆除季度下标或 None)。None 表示一直存续。
_LIFETIME: dict[int, tuple[int, int | None]] = {
    6: (3, None),
    7: (0, 4),
    22: (0, 3),
    23: (1, None),
    24: (0, 3),
}

# 固定边界站 / 留出站（按全局站号）
BOUNDARY_KEYS = (0, 1, 2, 3, 4, 5)
HELD_OUT_KEYS = (8, 9, 10, 11)


def _lifetime(key: int) -> tuple[int, int | None]:
    return _LIFETIME.get(key, (0, None))


def _edge_catalog() -> dict[tuple[int, int], tuple[int, int | None]]:
    """(src_key, dst_key) -> (建成年份下标, 停用年份下标或 None)。"""

    def build(edges: list[tuple[int, int]], since: int = 0, until: int | None = None) -> None:
        for a, b in edges:
            catalog.setdefault((a, b), (since, until))
            catalog.setdefault((b, a), (since, until))

    catalog: dict[tuple[int, int], tuple[int, int | None]] = {}
    # 主干骨架：0..23 相邻双向
    build([(i, i + 1) for i in range(23)])
    # 边界环线
    build([(i, (i + 1) % 6) for i in range(6)])
    # 早期木桥（24 号）连向西港、临河、老城
    build([(24, 2), (24, 5), (24, 22)])
    # 新桥（6 号）在 1881Q1 建成后才出现
    build([(6, 2), (6, 3), (6, 20)], since=3)
    # 新区开张后与副中心直连
    build([(21, 23)], since=2)
    # 跨区联络线
    build([(8, 12), (13, 20), (14, 21), (18, 19), (10, 17), (11, 15)])
    build([(9, 20), (16, 21)], since=1)
    # 一条真实中断的临时通道：1881Q2 起停用
    build([(12, 17)], since=0, until=4)
    return catalog


_EDGES = _edge_catalog()


def build_era(era: str) -> Network:
    """按季度构造历史线网（站号规范重排，station_ids 保留全局站号）。"""
    if era not in ERAS:
        raise KeyError(f"未知季度 {era!r}，可选：{', '.join(ERAS)}")
    q = ERAS.index(era)

    open_keys = sorted(
        key
        for key in NAME_BY_KEY
        if _lifetime(key)[0] <= q
        and (_lifetime(key)[1] is None or q < int(_lifetime(key)[1]))
    )
    index = {key: i for i, key in enumerate(open_keys)}

    edges: list[tuple[int, int]] = []
    for (a, b), (since, until) in _EDGES.items():
        if a not in index or b not in index:
            continue
        if q < since:
            continue
        if until is not None and q >= until:
            continue
        edges.append((index[a], index[b]))
    edges.sort()
    src = np.array([e[0] for e in edges], dtype=np.int64)
    dst = np.array([e[1] for e in edges], dtype=np.int64)

    names = np.array([NAME_BY_KEY[k] for k in open_keys], dtype="<U16")
    is_boundary = np.array([k in BOUNDARY_KEYS for k in open_keys], dtype=bool)
    is_held_out = np.array([k in HELD_OUT_KEYS for k in open_keys], dtype=bool)

    rng = np.random.default_rng(900 + q)
    weights = rng.uniform(0.5, 2.0, size=src.shape[0]).astype(np.float64)

    return Network(
        version=era,
        station_ids=np.array(open_keys, dtype=np.int64),
        station_names=names,
        is_boundary=is_boundary,
        is_held_out=is_held_out,
        edge_src=src,
        edge_dst=dst,
        edge_weights=weights,
    )


def build_trips(era: str, network: Network, n_trips: int = 2000) -> TripSet:
    """季度行程：与季度序号绑定的确定性行程表。"""
    q = ERAS.index(era)
    rng = np.random.default_rng(2000 + q)
    n = network.n_stations
    src = rng.integers(0, n, size=n_trips, dtype=np.int64)
    dst = rng.integers(0, n, size=n_trips, dtype=np.int64)
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, network.edge_dst, 1.0)
    labels = (
        1.0
        + 0.05 * deg[dst]
        + 0.03 * deg[src]
        + rng.normal(0, 0.1, n_trips)
    ).astype(np.float64)
    return TripSet(version=era, src=src, dst=dst, labels=labels)


def provision(root: str) -> dict[str, dict]:
    """把六个季度线网与行程落盘；已存在则原样保留（幂等）。"""
    summary: dict[str, dict] = {}
    for era in ERAS:
        if not (cp.version_dir(root, era) / "network.npz").exists():
            net = build_era(era)
            cp.save_network(root, net)
            cp.save_trips(root, build_trips(era, net))
        net = cp.load_network(root, era)
        summary[era] = {
            "stations": net.n_stations,
            "edges": net.n_edges,
            "station_keys": net.station_ids.tolist(),
            "digest": net.digest(),
        }
    return summary


def station_key_index(network: Network) -> dict[int, int]:
    """全局站号 -> 季度内规范下标。"""
    return {int(k): i for i, k in enumerate(network.station_ids)}


def resident_keys(network: Network) -> set[int]:
    return set(int(k) for k in network.station_ids)


def key_at(network: Network, index: int) -> int:
    return int(network.station_ids[int(index)])


def keys_of(network: Network, indices) -> tuple[int, ...]:
    return tuple(int(network.station_ids[int(i)]) for i in indices)


def find_by_name(network: Network, name: str) -> list[int]:
    """按站名查找季度内下标；可能 0 个或多个（同名实体）。"""
    return [i for i in range(network.n_stations) if str(network.station_names[i]) == name]
