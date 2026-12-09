"""断点恢复演示：复现验收场景并打印逐站对比。

    PYTHONPATH=. python3 demo_resume.py
"""

from __future__ import annotations

import tempfile

import numpy as np

from transit import checkpoints as cp
from transit import engine, samples

BATCH = 64
N_SEATS = 3
LAYOUT_A = 11
LAYOUT_B = 99
TOL = 0.0002


def main() -> None:
    root = tempfile.mkdtemp(prefix="resume-demo-")
    samples.provision(root)
    net = cp.load_network(root, "legacy-v1")
    trips = cp.load_trips(root, "legacy-v1")

    # 参照：同初值、同全局批次、一口气的集中训练
    ref = engine.open_fresh(root, net, trips)
    engine.run_centralized(ref, 12, BATCH)

    # 分布式：两个进程席位布局，先 9 步再存盘
    worker = engine.open_fresh(root, net, trips)
    engine.run_distributed(worker, 9, BATCH, N_SEATS, LAYOUT_A)
    cp.save_checkpoint(root, worker.state, "step9", note="9 distributed updates")

    # 故意把边界站换到另一套席位，读档续 3 步
    resumed = engine.open_checkpoint(root, "legacy-v1", "step9")
    engine.run_distributed(resumed, 3, BATCH, N_SEATS, LAYOUT_B)

    print("== 拓扑与消费进度 ==")
    print("拓扑摘要一致 :", resumed.network.digest() == ref.network.digest())
    print("步数         :", resumed.state.step, "vs", ref.state.step)
    print("行程消费     :", resumed.state.consumed, "vs", ref.state.consumed)

    print("\n== 留出站预测分对比（阈值 %.4f） ==" % TOL)
    ref_scores, got_scores = ref.held_out(), resumed.held_out()
    worst = 0.0
    for station in sorted(ref_scores):
        diff = abs(ref_scores[station] - got_scores[station])
        worst = max(worst, diff)
        name = net.station_names[station]
        print(f"  {name:8s} 集中={ref_scores[station]: .10f}  续训={got_scores[station]: .10f}  差={diff:.2e}")
    print(f"\n最大分差 {worst:.2e} -> {'通过' if worst <= TOL else '未通过'}")

    print("\n== 版本隔离 ==")
    legacy = cp.load_network(root, "legacy-v1")
    modern = cp.load_network(root, "modern-v2")
    le = set(zip(legacy.edge_src.tolist(), legacy.edge_dst.tolist()))
    me = set(zip(modern.edge_src.tolist(), modern.edge_dst.tolist()))
    print(f"旧图边 {len(le)}，新图边 {len(me)}，新版独有 {len(me - le)}，旧图看不到任何新边: {le.isdisjoint(me - le)}")


if __name__ == "__main__":
    main()
