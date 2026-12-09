"""验收测试：断点恢复准确性、版本隔离、读档幂等。

运行：
    PYTHONPATH=. python3 -m unittest tests.test_acceptance -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from transit import checkpoints as cp
from transit import engine, samples

BATCH = 64
N_SEATS = 3
LAYOUT_A = 11
LAYOUT_B = 99
TOL = 0.0002


class ResumeAcceptance(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        samples.provision(self.root)
        self.net = cp.load_network(self.root, "legacy-v1")
        self.trips = cp.load_trips(self.root, "legacy-v1")

    def test_resume_matches_centralized(self):
        """9 步分布式存盘 -> 边界站换席位 -> 读档续 3 步，对比 12 步集中式。"""
        # 参照：同初值、同全局批次、一口气的集中训练
        ref = engine.open_fresh(self.root, self.net, self.trips)
        engine.run_centralized(ref, 12, BATCH)

        # 分布式：两个训练进程席位布局，先跑 9 步存盘
        worker = engine.open_fresh(self.root, self.net, self.trips)
        engine.run_distributed(worker, 9, BATCH, N_SEATS, LAYOUT_A)
        self.assertEqual(worker.state.step, 9)
        cp.save_checkpoint(self.root, worker.state, "step9", note="9 updates")

        # 故意把边界站换到另一套进程席位（换 layout_seed），读档续 3 步
        resumed = engine.open_checkpoint(self.root, "legacy-v1", "step9")
        engine.run_distributed(resumed, 3, BATCH, N_SEATS, LAYOUT_B)

        # 1) 拓扑结构完全吻合
        self.assertEqual(resumed.network.digest(), ref.network.digest())
        # 2) 消费进度完全吻合（步数与行程游标）
        self.assertEqual(resumed.state.step, ref.state.step)
        self.assertEqual(resumed.state.consumed, ref.state.consumed)
        self.assertEqual(resumed.state.consumed, 12 * BATCH)
        # 3) 每个留出站预测分差 <= 0.0002
        ref_scores = ref.held_out()
        got_scores = resumed.held_out()
        self.assertEqual(set(got_scores), set(ref_scores))
        max_diff = max(abs(ref_scores[k] - got_scores[k]) for k in ref_scores)
        self.assertLessEqual(max_diff, TOL)
        # 参数层面也应只差浮点舍入（远严于留出站阈值）
        self.assertLessEqual(
            np.abs(ref.state.node_w - resumed.state.node_w).max(), 1e-12
        )
        self.assertLessEqual(
            np.abs(ref.state.edge_w - resumed.state.edge_w).max(), 1e-12
        )

    def test_repeated_open_does_not_reconsume(self):
        """同一存点反复打开，消费游标不变，不会重复跑行程。"""
        worker = engine.open_fresh(self.root, self.net, self.trips)
        engine.run_centralized(worker, 5, BATCH)
        worker.save("step5")
        consumed_first = worker.state.consumed

        for _ in range(3):
            again = engine.open_checkpoint(self.root, "legacy-v1", "step5")
            self.assertEqual(again.state.consumed, consumed_first)
            self.assertEqual(again.state.step, 5)
        # 再开一次并续训，正好从旧游标之后开始
        again = engine.open_checkpoint(self.root, "legacy-v1", "step5")
        engine.run_centralized(again, 1, BATCH)
        self.assertEqual(again.state.consumed, consumed_first + BATCH)

    def test_topology_mismatch_rejected(self):
        """存档拓扑摘要与线网文件不符时拒绝读档。"""
        worker = engine.open_fresh(self.root, self.net, self.trips)
        engine.run_centralized(worker, 2, BATCH)
        worker.save("guard")
        meta_path = cp.checkpoint_dir(self.root, "legacy-v1", "guard") / "meta.json"
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["topology_digest"] = "deadbeef"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(cp.TopologyError):
            engine.open_checkpoint(self.root, "legacy-v1", "guard")


class VersionIsolation(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.summary = samples.provision(self.root)

    def test_new_edges_not_visible_in_old(self):
        """新版多出的边只能在新场看到，绝不串进旧图。"""
        legacy = cp.load_network(self.root, "legacy-v1")
        modern = cp.load_network(self.root, "modern-v2")
        legacy_edges = set(zip(legacy.edge_src.tolist(), legacy.edge_dst.tolist()))
        modern_edges = set(zip(modern.edge_src.tolist(), modern.edge_dst.tolist()))

        self.assertTrue(legacy_edges.issubset(modern_edges))
        added = modern_edges - legacy_edges
        self.assertEqual(len(added), len(self.summary["_modern_only_edges"]))
        self.assertGreater(len(added), 0)

        # 物理隔离：两个版本目录各自独立，存档互不污染
        self.assertNotEqual(legacy.digest(), modern.digest())
        ldir = cp.version_dir(self.root, "legacy-v1")
        mdir = cp.version_dir(self.root, "modern-v2")
        self.assertTrue(ldir.is_dir() and mdir.is_dir())
        self.assertFalse((ldir / "checkpoints").exists()
                         and any((ldir / "checkpoints").iterdir()))

        # 在新版存盘后，旧版读不到该存点，旧图边数也不变
        m_trips = cp.load_trips(self.root, "modern-v2")
        sess = engine.open_fresh(self.root, modern, m_trips)
        engine.run_centralized(sess, 3, BATCH)
        sess.save("modern-cp3")
        self.assertEqual(cp.list_checkpoints(self.root, "legacy-v1"), [])
        legacy_reload = cp.load_network(self.root, "legacy-v1")
        self.assertEqual(legacy_reload.n_edges, legacy.n_edges)
        self.assertEqual(
            len(cp.list_checkpoints(self.root, "modern-v2")), 1
        )

    def test_both_versions_train_from_initial_weights(self):
        """新旧两场都能从初始权重独立开训。"""
        for version in ("legacy-v1", "modern-v2"):
            net = cp.load_network(self.root, version)
            trips = cp.load_trips(self.root, version)
            sess = engine.open_fresh(self.root, net, trips)
            engine.run_centralized(sess, 4, BATCH)
            self.assertEqual(sess.state.step, 4)
            self.assertEqual(sess.state.consumed, 4 * BATCH)
            self.assertEqual(len(sess.held_out()), net.is_held_out.sum())


class PartitionEdgeCases(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        samples.provision(self.root)

    def test_uneven_seats_and_partial_batch(self):
        """席位认领不均 + 末批不足批大小，仍与集中式逐位对齐。"""
        net = cp.load_network(self.root, "modern-v2")
        trips = cp.load_trips(self.root, "modern-v2")
        # 7 个席位大概率认领不均；批大小 60，34 步会覆盖末尾仅 20 条的不足批
        ref = engine.open_fresh(self.root, net, trips)
        engine.run_centralized(ref, 34, batch_size=60)

        worker = engine.open_fresh(self.root, net, trips)
        engine.run_distributed(worker, 21, 60, n_seats=7, layout_seed=5)
        worker.save("mid")
        resumed = engine.open_checkpoint(self.root, "modern-v2", "mid")
        engine.run_distributed(resumed, 13, 60, n_seats=7, layout_seed=501)

        self.assertEqual(resumed.state.consumed, ref.state.consumed)
        self.assertEqual(resumed.state.step, ref.state.step)
        diffs = [
            abs(a - b)
            for a, b in zip(
                ref.held_out().values(), resumed.held_out().values()
            )
        ]
        self.assertLessEqual(max(diffs), TOL)
        self.assertLessEqual(
            np.abs(ref.state.edge_w - resumed.state.edge_w).max(), 1e-12
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
