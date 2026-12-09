"""大规模加载性能基准：80 万条边、10 万个参数级别的存档读档。

用 taskset 限定 4 核运行：
    taskset -c 0-3 PYTHONPATH=. python3 -m tests.bench_load
指标：从"选中存点"到"能算出第一个可交互预测"的端到端耗时，目标 < 2s，
并验证重复打开同一存点不重复消费行程。
"""

from __future__ import annotations

import time

import numpy as np

from transit import checkpoints as cp
from transit import engine, model
from transit.schema import Network, TrainingState, TripSet


def build_huge(root: str, n_stations: int = 100_000, n_edges: int = 800_000) -> str:
    version = "huge-bench"
    rng = np.random.default_rng(42)
    src = rng.integers(0, n_stations, size=n_edges, dtype=np.int64)
    dst = rng.integers(0, n_stations, size=n_edges, dtype=np.int64)
    # 去掉自环与重复边，再补足/截断到目标边数
    keep = src != dst
    src, dst = src[keep], dst[keep]
    order = np.lexsort((dst, src))
    pair = np.unique(np.stack([src[order], dst[order]]), axis=1)
    src, dst = pair[0], pair[1]
    if src.shape[0] > n_edges:
        src, dst = src[:n_edges], dst[:n_edges]
    n_edges = src.shape[0]

    is_boundary = np.zeros(n_stations, dtype=bool)
    is_boundary[: max(100, n_stations // 100)] = True
    is_held_out = np.zeros(n_stations, dtype=bool)
    is_held_out[100:200] = True
    net = Network(
        version=version,
        station_ids=np.arange(n_stations, dtype=np.int64),
        station_names=np.array([f"ST{i}" for i in range(n_stations)], dtype="<U12"),
        is_boundary=is_boundary,
        is_held_out=is_held_out,
        edge_src=src,
        edge_dst=dst,
        edge_weights=rng.uniform(0.5, 2.0, n_edges).astype(np.float64),
    )
    n_trips = 200_000
    trips = TripSet(
        version=version,
        src=rng.integers(0, n_stations, n_trips, dtype=np.int64),
        dst=rng.integers(0, n_stations, n_trips, dtype=np.int64),
        labels=rng.uniform(0, 5, n_trips).astype(np.float64),
    )
    cp.save_network(root, net)
    cp.save_trips(root, trips)

    state = model.init_state(net, trips)
    state.consumed = 12_800
    state.step = 200
    cp.save_checkpoint(root, state, "cp-200", note="bench checkpoint")
    return version


def bench(root: str, version: str = "huge-bench") -> dict:
    # 计时起点：用户在界面上"选中存点"
    t0 = time.perf_counter()
    session = engine.open_checkpoint(root, version, "cp-200")
    # 第一个可交互预测：对留出站实时算分
    first_scores = model.held_out_scores(session.network, session.state)
    t1 = time.perf_counter()

    consumed_before = session.state.consumed
    # 重复打开多次，游标必须纹丝不动
    for _ in range(3):
        again = engine.open_checkpoint(root, version, "cp-200")
        assert again.state.consumed == consumed_before
    t2 = time.perf_counter()

    return {
        "stations": session.network.n_stations,
        "edges": session.network.n_edges,
        "node_params": session.state.node_w.shape[0],
        "edge_params": session.state.edge_w.shape[0],
        "load_to_first_predict_s": t1 - t0,
        "three_reopens_s": t2 - t1,
        "held_out_scored": len(first_scores),
        "consumed": consumed_before,
    }


if __name__ == "__main__":
    import tempfile

    root = tempfile.mkdtemp()
    print("构建大规模线网与存档 ...")
    tb = time.perf_counter()
    version = build_huge(root)
    print(f"构建耗时 {time.perf_counter() - tb:.2f}s")
    result = bench(root, version)
    print("\n=== 4 核加载基准 ===")
    for k, v in result.items():
        print(f"{k:30s}: {v}")
    ok = result["load_to_first_predict_s"] < 2.0
    print(f"\n2 秒门槛: {'通过' if ok else '未通过'}")
    raise SystemExit(0 if ok else 1)
