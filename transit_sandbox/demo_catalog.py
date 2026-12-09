"""旧城导览册复刻演示：迁入 → 试走 → 核站 → 签发 → 复演。

    PYTHONPATH=. python3 demo_catalog.py
"""

from __future__ import annotations

import tempfile

from transit import catalog, checkpoints as cp, engine, quarters, recompute


def main() -> None:
    root = tempfile.mkdtemp(prefix="catalog-demo-")
    quarters.provision(root)
    print("== 按季历史线网 ==")
    for era in quarters.ERAS:
        net = cp.load_network(root, era)
        keys = list(net.station_ids)
        bridge = "新桥(6)" if 6 in keys else "木桥(24)" if 24 in keys else "无桥"
        print(f"  {era}: {net.n_stations} 站 / {net.n_edges} 边 · {bridge}")

    print("\n== 24 张导览签逐段试走并签发 ==")
    routes = {
        "1880Q1": [[8, 12, 17, 18, 19], [22, 24, 5], [9, 8, 12, 13], [17, 18, 19, 20]],
        "1880Q2": [[0, 5, 24, 22, 21, 20], [16, 21, 20, 19, 18], [23, 22, 21, 14], [8, 12, 17, 18]],
        "1880Q3": [[0, 5, 24, 2], [16, 21, 20, 9, 10, 17, 18], [23, 21, 14, 15], [8, 9, 20, 21, 22]],
        "1881Q1": [[1, 2, 3, 6, 7, 8], [1, 2, 3, 6, 20, 13, 14], [5, 6, 20, 9], [16, 17, 18]],
        "1881Q2": [[0, 5, 6, 20, 9, 8], [16, 21, 20, 9, 10, 17], [0, 1, 2, 3], [21, 16, 15]],
        "1881Q3": [[0, 5, 6], [0, 5, 6, 20, 21, 14, 15], [0, 1, 2, 3, 4, 5], [8, 12, 11, 15]],
    }
    ok = 0
    for era, rs in routes.items():
        for i, r in enumerate(rs):
            cid = f"{era}-{i}"
            card = catalog.import_card(root, card_id=cid, title=cid, cover_era=era, route_keys=r)
            card = catalog.trace_card(root, cid)
            card = catalog.check_stations(root, cid)
            card = catalog.issue_card(root, cid, signed_era=era)
            if card.status == catalog.STATUS_ISSUED:
                ver = catalog.verify_issued(root, cid)
                if ver["same_steps"] and ver["passable"]:
                    ok += 1
    print(f"  签发并复演通过 {ok} / 24 张")

    print("\n== 待核稿 ==")
    c = catalog.import_card(root, card_id="pending", title="年代不详", cover_era="光绪年间", route_keys=[0, 5])
    print(f"  {c.card_id}: {c.status}（不猜算，无试走记录）")

    print("\n== 跨季候选（切回旧图重放） ==")
    sess = engine.open_fresh(
        root, cp.load_network(root, "1880Q3"), cp.load_trips(root, "1880Q3")
    )
    engine.run_centralized(sess, catalog.GUIDE_STEPS, catalog.GUIDE_BATCH)
    sess.save("old-q3")
    survey = recompute.replay_survey_from_checkpoint(root, "1880Q3", "old-q3")
    for e in survey.entries:
        print(f"  {e.src_key}->{e.dst_key}: {e.verdict} ({e.note})")

    print("\n== 双分区增量重算 ==")
    raw = [[1, 2, 3, 6, 7, 8], [5, 6, 20, 9]]
    s = engine.open_fresh(
        root, cp.load_network(root, "1881Q1"), cp.load_trips(root, "1881Q1")
    )
    engine.run_centralized(s, catalog.GUIDE_STEPS, catalog.GUIDE_BATCH)
    r = recompute.recompute_two_partitions(s.network, s.state, raw, workers=2)
    print(f"  {r['n_routes']} 条路线 · {r['elapsed_s']*1000:.1f} ms · 两分区 {r['affected_per_partition']}")
    print(f"  1 秒门槛: {'通过' if r['elapsed_s'] <= 1.0 else '未通过'}")


if __name__ == "__main__":
    main()
