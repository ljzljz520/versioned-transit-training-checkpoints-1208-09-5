"""旧城导览册复刻 · 按季历史线网验收。

覆盖：
  1. 路段打分在行政区拆分/合并下与整图直算偏差 < 0.00015；
  2. 签发路径按同一得分与通行限制原样复演；
  3. 24 张历史导览签逐段对照当季路图（老站点出现、新桥不混入）；
  4. 日期说不清的旧件转待核稿；
  5. 跨季候选：真实中断 + 同名站陷阱；切回旧图重放；续训后新版清单；
     整图单推在各时期分别验证被误列的站与真正需核的站；
  6. 双分区 2000 修订 -> 100 条路线重走 < 1 秒；
  7. 新图标签改动不反向写回已签发旧册。

运行：
    PYTHONPATH=. python3 -m unittest tests.test_catalog -v
"""

from __future__ import annotations

import tempfile
import unittest

import numpy as np

from transit import catalog, checkpoints as cp, engine, model, quarters, recompute, routing

THRESHOLD = routing.DEFAULT_THRESHOLD
TOL = 0.00015


def _trained(root, era):
    net = cp.load_network(root, era)
    trips = cp.load_trips(root, era)
    sess = engine.open_fresh(root, net, trips)
    engine.run_centralized(sess, catalog.GUIDE_STEPS, catalog.GUIDE_BATCH)
    return sess


def _card_routes() -> dict[str, list[list[int]]]:
    """24 张历史导览签（每季 4 张），全部由真实可通行路段拼成。"""
    return {
        "1880Q1": [
            [8, 12, 17, 18, 19],
            [22, 24, 5],
            [9, 8, 12, 13],
            [17, 18, 19, 20],
        ],
        "1880Q2": [
            [0, 5, 24, 22, 21, 20],
            [16, 21, 20, 19, 18],
            [23, 22, 21, 14],
            [8, 12, 17, 18],
        ],
        "1880Q3": [
            [0, 5, 24, 2],
            [16, 21, 20, 9, 10, 17, 18],
            [23, 21, 14, 15],
            [8, 9, 20, 21, 22],
        ],
        "1881Q1": [
            [1, 2, 3, 6, 7, 8],
            [1, 2, 3, 6, 20, 13, 14],
            [5, 6, 20, 9],
            [16, 17, 18],
        ],
        "1881Q2": [
            [0, 5, 6, 20, 9, 8],
            [16, 21, 20, 9, 10, 17],
            [0, 1, 2, 3],
            [21, 16, 15],
        ],
        "1881Q3": [
            [0, 5, 6],
            [0, 5, 6, 20, 21, 14, 15],
            [0, 1, 2, 3, 4, 5],
            [8, 12, 11, 15],
        ],
    }


class DistrictSplitEquivalence(unittest.TestCase):
    """拆区/并区后逐边得分仍与整图直算一致。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)

    def test_split_merge_matches_whole_graph(self):
        layouts = {
            "parity": lambda net: net.station_ids % 2,
            "blocks3": lambda net: net.station_ids // 3,
            "merge_two": lambda net: (net.station_ids > 12).astype(np.int64),
            "each": lambda net: np.arange(net.n_stations),
        }
        for era in quarters.ERAS:
            sess = _trained(self.root, era)
            whole = routing.score_edges(
                sess.network, sess.state, sess.out_lists, sess.in_lists
            )
            for label, fn in layouts.items():
                district = fn(sess.network)
                split = routing.score_edges_by_district(
                    sess.network, sess.state, district,
                    sess.out_lists, sess.in_lists,
                )
                diff = float(np.abs(whole - split).max()) if whole.size else 0.0
                self.assertLess(
                    diff, TOL, f"{era} {label} 拆分后偏差 {diff:.3e} 超阈"
                )


class CardAcceptance(unittest.TestCase):
    """24 张历史导览签逐段对照当季路图。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)
        self.routes = _card_routes()

    def test_twenty_four_cards_against_era_graph(self):
        total = 0
        for era, routes in self.routes.items():
            net = cp.load_network(self.root, era)
            residents = quarters.resident_keys(net)
            edge_map = {
                (int(net.station_ids[a]), int(net.station_ids[b]))
                for a, b in zip(net.edge_src, net.edge_dst)
            }
            new_bridge_present = (2, 6) in edge_map
            if era < "1881Q1":
                # 新桥建成之前，当季图中绝不能有 (2,6)
                self.assertFalse(new_bridge_present, f"{era} 混入了新桥")

            for idx, route in enumerate(routes):
                card_id = f"{era}-{idx}"
                card = catalog.import_card(
                    self.root,
                    card_id=card_id,
                    title=f"{era} 导览 {idx}",
                    cover_era=era,
                    route_keys=route,
                )
                self.assertEqual(card.status, catalog.STATUS_DRAFT)
                card = catalog.trace_card(self.root, card_id)
                trace = card.trace
                self.assertEqual(len(trace), len(route) - 1)
                for step, (a, b) in zip(trace, zip(route, route[1:])):
                    # 每段必须是当季真实路段，站点都在当季
                    self.assertIsNotNone(step["edge_id"], f"{card_id} {a}->{b} 无路段")
                    self.assertIn(a, residents)
                    self.assertIn(b, residents)
                    self.assertGreaterEqual(step["score"], THRESHOLD - 1e-12)
                    self.assertTrue(step["passable"])
                    if era < "1881Q1":
                        # 新桥建成之前，任何签都不得引用站号 6（新桥）
                        self.assertNotIn(6, (a, b), f"{card_id} {era} 混入新桥")
                card = catalog.check_stations(self.root, card_id)
                self.assertEqual(card.status, catalog.STATUS_CHECKED)
                card = catalog.issue_card(self.root, card_id, signed_era=era)
                self.assertEqual(card.status, catalog.STATUS_ISSUED)
                self.assertEqual(card.issued["signed_era"], era)
                # 签发路径按同一得分与通行限制原样复演
                ver = catalog.verify_issued(self.root, card_id)
                self.assertTrue(ver["same_steps"])
                self.assertTrue(ver["passable"])
                total += 1

        self.assertEqual(total, 24, "必须有 24 张导览签通过逐段验收")

    def test_old_stations_appear_new_bridge_absent(self):
        """后来拆掉的老站点当年仍在；当年未建的新桥绝不出现在清单。"""
        early = cp.load_network(self.root, "1880Q1")
        early_keys = quarters.resident_keys(early)
        self.assertIn(24, early_keys, "早期木桥站必须存在")
        self.assertIn(22, early_keys, "老城必须存在")
        self.assertNotIn(6, early_keys, "新桥 1880Q1 不应存在")
        # 早期导览签可以经过老木桥/老城
        card = catalog.import_card(
            self.root, card_id="early-old",
            title="老城线", cover_era="1880Q1", route_keys=[22, 24, 5],
        )
        self.assertEqual(card.status, catalog.STATUS_DRAFT)

        late = cp.load_network(self.root, "1881Q2")
        late_keys = quarters.resident_keys(late)
        self.assertNotIn(24, late_keys, "木桥 1881Q2 已拆")
        self.assertNotIn(22, late_keys, "老城 1881Q2 已拆")
        self.assertIn(6, late_keys, "新桥 1881Q1 建成后应存在")

    def test_trace_replay_uses_same_scores(self):
        """试走与签发复演在同一参数快照下逐段得分一致。"""
        card = catalog.import_card(
            self.root, card_id="replay",
            title="复演", cover_era="1881Q1", route_keys=[1, 2, 3, 6, 7, 8],
        )
        card = catalog.trace_card(self.root, "replay")
        card = catalog.check_stations(self.root, "replay")
        card = catalog.issue_card(self.root, "replay", signed_era="1881Q1")
        ver = catalog.verify_issued(self.root, "replay")
        for orig, again in zip(card.issued["steps"], ver["steps"]):
            self.assertEqual(orig["edge_id"], again["edge_id"])
            self.assertAlmostEqual(orig["score"], again["score"], places=12)


class PendingReview(unittest.TestCase):
    """日期说不清的旧件不硬算，直接待核稿。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)

    def test_ambiguous_dates_go_pending(self):
        for ambiguous in [None, "", "光绪年间", "1881年", "未知", "约1880"]:
            card = catalog.import_card(
                self.root, card_id=f"amb-{ambiguous}",
                title="旧件", cover_era=ambiguous, route_keys=[0, 5, 3],
            )
            self.assertEqual(card.status, catalog.STATUS_PENDING)
            self.assertIsNone(card.era)
            self.assertEqual(card.trace, [])
            self.assertIsNone(card.issued)

    def test_pending_cannot_be_traced_or_issued(self):
        catalog.import_card(
            self.root, card_id="p", title="x", cover_era="光绪年间", route_keys=[0, 1],
        )
        with self.assertRaises(cp.TopologyError):
            catalog.trace_card(self.root, "p")
        with self.assertRaises(cp.TopologyError):
            catalog.issue_card(self.root, "p", signed_era="1880Q1")

    def test_cover_era_must_match_traced_era(self):
        catalog.import_card(
            self.root, card_id="c", title="x", cover_era="1880Q1",
            route_keys=[22, 24, 5],
        )
        catalog.trace_card(self.root, "c")
        catalog.check_stations(self.root, "c")
        with self.assertRaises(cp.TopologyError):
            catalog.issue_card(self.root, "c", signed_era="1880Q2")


class CrossSeason(unittest.TestCase):
    """跨季：真实中断 + 同名站陷阱；旧图重放；续训新版清单。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)
        # 旧季存档：1880Q3 的旧图与旧参数
        sess = _trained(self.root, "1880Q3")
        sess.save("old-q3")

    def test_replay_old_survey_on_old_graph(self):
        survey = recompute.replay_survey_from_checkpoint(
            self.root, "1880Q3", "old-q3", save_as="old-list"
        )
        entries = {(e.src_key, e.dst_key): e for e in survey.entries}
        # 真实中断：老城 ->「新桥」(22,24) 在旧图里存在且可通行
        e = entries[(22, 24)]
        self.assertTrue(e.edge_present)
        self.assertEqual(e.verdict, "passable")
        # 新桥 (2,6) 在 1880Q3 尚未建成 -> missing
        e = entries[(2, 6)]
        self.assertFalse(e.edge_present)
        self.assertEqual(e.verdict, "missing")
        # 重放结果等于直接在旧图上算
        net = cp.load_network(self.root, "1880Q3")
        state, _ = cp.load_checkpoint(self.root, "1880Q3", "old-q3", network=net)
        direct = recompute.build_survey(net, state)
        self.assertEqual(survey.params_digest, direct.params_digest)
        self.assertEqual(survey.topology_digest, direct.topology_digest)
        self.assertEqual(
            [e.verdict for e in survey.entries],
            [e.verdict for e in direct.entries],
        )

    def test_resume_builds_new_survey(self):
        old = recompute.replay_survey_from_checkpoint(
            self.root, "1880Q3", "old-q3"
        )
        new, sess = recompute.resume_and_survey(
            self.root, "1880Q3", "old-q3", steps=3, save_as="new-list"
        )
        self.assertGreater(sess.state.step, 12)
        self.assertEqual(new.era, "1880Q3")
        # 新版清单摘要来自续训后参数
        self.assertNotEqual(new.params_digest, old.params_digest)
        # 拓扑没变，真实中断/同名站判断不变
        self.assertEqual(new.topology_digest, old.topology_digest)
        self.assertEqual(
            [e.verdict for e in new.entries],
            [e.verdict for e in old.entries],
        )

    def test_whole_graph_misused_station_validation(self):
        """整图单推分别在各时期验证被误列的站与真正需核的站。"""
        # 在 1880Q3（旧图）上：同名站陷阱 (22,24) 可通行，是旧木桥
        survey_old = recompute.replay_survey_from_checkpoint(
            self.root, "1880Q3", "old-q3"
        )
        # 在 1881Q1（新图）上：老城与木桥已拆，(22,24) 站点缺失
        net_new = cp.load_network(self.root, "1881Q1")
        sess_new = _trained(self.root, "1881Q1")
        survey_new = recompute.build_survey(net_new, sess_new.state)
        entries_old = {(e.src_key, e.dst_key): e for e in survey_old.entries}
        entries_new = {(e.src_key, e.dst_key): e for e in survey_new.entries}

        # 同名站：旧图 passable（旧实体），新图 missing（实体已拆）
        self.assertEqual(entries_old[(22, 24)].verdict, "passable")
        self.assertEqual(entries_new[(22, 24)].verdict, "missing")
        # 真正需核：新桥旧图 missing，新图 present 且需人工核
        self.assertEqual(entries_old[(2, 6)].verdict, "missing")
        self.assertTrue(entries_new[(2, 6)].edge_present)

        # 整图单推（直接在整张图上逐条 predict）与清单逐条一致
        for survey in (survey_old, survey_new):
            net = cp.load_network(self.root, survey.era)
            if survey is survey_old:
                state, _ = cp.load_checkpoint(
                    self.root, survey.era, "old-q3", network=net
                )
                out_lists, in_lists = model._build_adjacency(net)
            else:
                state = sess_new.state
                out_lists, in_lists = sess_new.out_lists, sess_new.in_lists
            for e in survey.entries:
                if not e.edge_present:
                    continue
                src = np.array([quarters.station_key_index(net)[e.src_key]])
                dst = np.array([quarters.station_key_index(net)[e.dst_key]])
                direct = float(
                    model.predict(net, state, src, dst, out_lists, in_lists)[0]
                )
                self.assertLess(abs(direct - e.score), TOL)

        # 真正中断：在 1881Q2，(12,17) 已停用
        net_q2 = cp.load_network(self.root, "1881Q2")
        sess_q2 = _trained(self.root, "1881Q2")
        survey_q2 = recompute.build_survey(
            net_q2, sess_q2.state, links=((12, 17), (2, 6))
        )
        e = {(x.src_key, x.dst_key): x for x in survey_q2.entries}
        self.assertEqual(e[(12, 17)].verdict, "missing")
        self.assertIsNotNone(e[(2, 6)].score)

    def test_same_name_is_not_same_station(self):
        """同名站陷阱：按站名匹配会把不同实体错认成同一个。

        旧木桥（24）与新桥（6）都叫「新桥」。在 1881Q2 图里按名字查
        「新桥」只能得到新桥（6）；旧路线里的 24 号木桥与它并非同一实体，
        若按名字替换就会把真正的旧木桥误列成新桥。
        """
        net_old = cp.load_network(self.root, "1880Q1")
        net_new = cp.load_network(self.root, "1881Q2")
        old_wood = quarters.find_by_name(net_old, "新桥")
        new_steel = quarters.find_by_name(net_new, "新桥")
        self.assertEqual(old_wood, [quarters.station_key_index(net_old)[24]])
        self.assertEqual(new_steel, [quarters.station_key_index(net_new)[6]])
        # 同一名字，不同全局站号 => 不同实体
        self.assertNotEqual(
            quarters.key_at(net_old, old_wood[0]),
            quarters.key_at(net_new, new_steel[0]),
        )
        # 按站号识别：旧路线里的木桥 24 在新图已不存在
        self.assertNotIn(24, quarters.resident_keys(net_new))
        # 同名站候选 (22,24) 在旧图可通行、被按站名改成 (22,6) 时会被拆穿
        survey_old = recompute.replay_survey_from_checkpoint(
            self.root, "1880Q3", "old-q3"
        )
        entries = {(e.src_key, e.dst_key): e for e in survey_old.entries}
        self.assertEqual(entries[(22, 24)].verdict, "passable")
        self.assertNotIn((22, 6), entries, "旧图根本没有跨到新桥的候选")


class IncrementalRecompute(unittest.TestCase):
    """双分区 2000 修订 -> 100 条路线重走 < 1 秒（双核）。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)
        self.sess = _trained(self.root, "1881Q1")

    def test_two_partitions_within_budget(self):
        routes = [
            [1, 2, 3, 6, 7, 8],
            [1, 2, 3, 6, 20, 13, 14],
            [5, 6, 20, 9],
            [16, 17, 18],
        ]
        raw = [routes[i % len(routes)] for i in range(100)]
        result = recompute.recompute_two_partitions(
            self.sess.network, self.sess.state, raw, workers=2
        )
        self.assertEqual(result["n_routes"], 100)
        self.assertEqual(result["affected_per_partition"], (50, 50))
        self.assertLess(result["elapsed_s"], recompute.REPLAY_BUDGET_S)
        # 结果顺序规范：route_id 升序
        ids = [r["route_id"] for r in result["results"]]
        self.assertEqual(ids, sorted(ids))

    def test_partitions_match_serial(self):
        routes = [[5, 6, 20, 9], [16, 17, 18]]
        raw = [routes[i % 2] for i in range(100)]
        result = recompute.recompute_two_partitions(
            self.sess.network, self.sess.state, raw
        )
        p0, p1 = recompute.build_impacted(raw)
        serial = recompute.replay_impacted(
            self.sess.network, self.sess.state, p0 + p1
        )
        serial_sorted = sorted(serial, key=lambda x: x["route_id"])
        for a, b in zip(result["results"], serial_sorted):
            self.assertEqual(a["route_id"], b["route_id"])
            self.assertEqual(
                [s["edge_id"] for s in a["steps"]],
                [s["edge_id"] for s in b["steps"]],
            )


class IssuedImmutability(unittest.TestCase):
    """新图改标签绝不反向写回已签发旧册。"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        quarters.provision(self.root)
        catalog.import_card(
            self.root, card_id="sealed", title="旧册",
            cover_era="1880Q1", route_keys=[22, 24, 5],
        )
        catalog.trace_card(self.root, "sealed")
        catalog.check_stations(self.root, "sealed")
        self.card = catalog.issue_card(self.root, "sealed", signed_era="1880Q1")

    def test_relabel_new_graph_does_not_touch_old_book(self):
        before = catalog.load_card(self.root, "sealed").to_json()
        # 在另一季（新图）上大幅改标签并重新训练

        modern = cp.load_network(self.root, "1881Q2")
        trips = cp.load_trips(self.root, "1881Q2")
        mutated = type(trips)(
            version=trips.version,
            src=trips.src,
            dst=trips.dst,
            labels=trips.labels + 100.0,
            trip_ids=trips.trip_ids,
        )
        cp.save_trips(self.root, mutated)
        sess = engine.open_fresh(self.root, modern, mutated)
        engine.run_centralized(sess, 20, 64)

        after = catalog.load_card(self.root, "sealed").to_json()
        self.assertEqual(before, after, "旧册被新图标签改动污染")
        # 签发时冻结的标签摘要保留
        self.assertEqual(
            self.card.issued["label"], before["issued"]["label"]
        )
        # 已签发册子拒绝再次覆盖
        sealed = catalog.load_card(self.root, "sealed")
        with self.assertRaises(cp.TopologyError):
            catalog._persist(self.root, sealed)

    def test_replay_still_reflects_old_snapshot(self):
        ver = catalog.verify_issued(self.root, "sealed")
        self.assertTrue(ver["same_steps"])
        self.assertEqual(ver["era"], "1880Q1")

    def test_reimport_same_id_cannot_overwrite_issued(self):
        """用同一个签号再次迁入，不得覆盖已签发旧册。"""
        with self.assertRaises(cp.TopologyError):
            catalog.import_card(
                self.root, card_id="sealed", title="冒充", cover_era="1881Q1",
                route_keys=[0, 5, 6],
            )
        # 旧册保持原样
        card = catalog.load_card(self.root, "sealed")
        self.assertEqual(card.status, catalog.STATUS_ISSUED)
        self.assertEqual(card.era, "1880Q1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
