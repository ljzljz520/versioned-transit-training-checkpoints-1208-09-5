"""自带的新旧两张线网样例与行程生成器。

两张图共享同一批站点（便于并排对比），区别只在边：
  * legacy-v1  旧线网：基础骨架 + 环线
  * modern-v2  新线网：在旧图所有边之外，新增一批"新线"边
新版多出的边只写入 modern-v2 的版本目录，物理隔离。
"""

from __future__ import annotations

import numpy as np

from .schema import Network, TripSet

N_STATIONS = 24
N_BOUNDARY = 6
N_HELD_OUT = 4


def _station_meta():
    rng = np.random.default_rng(77)
    names = np.array(
        [f"S{i:02d}-{c}" for i, c in enumerate(
            ["中央", "北苑", "西港", "东山", "南湖", "临河", "新桥", "古城",
             "大学城", "机场", "会展", "体育", "医疗", "科技园", "物流", "行政",
             "文旅", "制造", "湿地", "口岸", "高铁", "副中心", "老城", "新区"]
        )],
        dtype="<U16",
    )
    is_boundary = np.zeros(N_STATIONS, dtype=bool)
    is_boundary[:N_BOUNDARY] = True
    is_held_out = np.zeros(N_STATIONS, dtype=bool)
    is_held_out[N_BOUNDARY:N_BOUNDARY + N_HELD_OUT] = True
    return names, is_boundary, is_held_out, rng


def build_legacy() -> Network:
    names, is_boundary, is_held_out, rng = _station_meta()
    edges: list[tuple[int, int]] = []
    # 主干骨架：相邻站双向
    for i in range(N_STATIONS - 1):
        edges.append((i, i + 1))
        edges.append((i + 1, i))
    # 环线：6 个边界站首尾相连（双向）
    boundary = list(range(N_BOUNDARY))
    for k, s in enumerate(boundary):
        t = boundary[(k + 1) % len(boundary)]
        edges.append((s, t))
    src, dst = _canonical_edges(edges)
    weights = rng.uniform(0.5, 2.0, size=src.shape[0]).astype(np.float64)
    return Network(
        version="legacy-v1",
        station_ids=np.arange(N_STATIONS, dtype=np.int64),
        station_names=names,
        is_boundary=is_boundary,
        is_held_out=is_held_out,
        edge_src=src,
        edge_dst=dst,
        edge_weights=weights,
    )


def build_modern(legacy: Network) -> Network:
    """新线网 = 旧图全部边 + 新增新线边。"""
    rng = np.random.default_rng(88)
    existing = set(zip(legacy.edge_src.tolist(), legacy.edge_dst.tolist()))
    added: list[tuple[int, int]] = []
    # 新线：边界站直连新区/副中心/机场等远端枢纽，双向
    hubs = [20, 21, 9, 14, 18]
    for b in range(N_BOUNDARY):
        for h in hubs:
            for cand in ((b, h), (h, b)):
                if cand not in existing:
                    existing.add(cand)
                    added.append(cand)
    # 再加一组跨城快线
    for a, z in ((2, 22), (22, 3), (5, 23), (23, 4), (21, 9), (9, 20)):
        if (a, z) not in existing:
            existing.add((a, z))
            added.append((a, z))

    new_src = np.concatenate([legacy.edge_src, np.array([e[0] for e in added], dtype=np.int64)])
    new_dst = np.concatenate([legacy.edge_dst, np.array([e[1] for e in added], dtype=np.int64)])
    order = np.lexsort((new_dst, new_src))
    new_src, new_dst = new_src[order], new_dst[order]
    weights = rng.uniform(0.5, 2.0, size=new_src.shape[0]).astype(np.float64)
    return Network(
        version="modern-v2",
        station_ids=np.arange(N_STATIONS, dtype=np.int64),
        station_names=legacy.station_names.copy(),
        is_boundary=legacy.is_boundary.copy(),
        is_held_out=legacy.is_held_out.copy(),
        edge_src=new_src,
        edge_dst=new_dst,
        edge_weights=weights,
    )


def _canonical_edges(edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    uniq = sorted(set(edges))
    src = np.array([e[0] for e in uniq], dtype=np.int64)
    dst = np.array([e[1] for e in uniq], dtype=np.int64)
    return src, dst


def build_trips(network: Network, n_trips: int = 2000, seed: int = 0) -> TripSet:
    rng = np.random.default_rng(1000 + seed)
    src = rng.integers(0, network.n_stations, size=n_trips, dtype=np.int64)
    dst = rng.integers(0, network.n_stations, size=n_trips, dtype=np.int64)
    # 标签由线网固有属性决定，保证同版本行程表可复现；与训练参数无关
    deg = np.zeros(network.n_stations, dtype=np.float64)
    np.add.at(deg, network.edge_dst, 1.0)
    labels = 1.0 + 0.05 * deg[dst] + 0.03 * deg[src] + rng.normal(0, 0.1, n_trips)
    return TripSet(version=network.version, src=src, dst=dst, labels=labels.astype(np.float64))


def provision(root: str) -> dict:
    """把两张样例线网与行程落盘，返回摘要。"""
    from . import checkpoints as cp

    legacy = build_legacy()
    modern = build_modern(legacy)
    summary = {}
    for net, seed in ((legacy, 1), (modern, 2)):
        cp.save_network(root, net)
        trips = build_trips(net, n_trips=2000, seed=seed)
        cp.save_trips(root, trips)
        summary[net.version] = {
            "stations": net.n_stations,
            "edges": net.n_edges,
            "boundary": int(net.is_boundary.sum()),
            "held_out": int(net.is_held_out.sum()),
            "trips": trips.n_trips,
            "digest": net.digest(),
        }
    legacy_edges = set(zip(legacy.edge_src.tolist(), legacy.edge_dst.tolist()))
    modern_only = [
        (int(s), int(t))
        for s, t in zip(modern.edge_src, modern.edge_dst)
        if (int(s), int(t)) not in legacy_edges
    ]
    summary["_modern_only_edges"] = modern_only
    return summary
