"""线网训练沙盘的本地 Web 服务。

界面只与本进程内的会话注册表交互；每个版本持有独立会话，互不串数据。
所有训练与读档都走 transit.engine，保证与验收测试同一条代码路径。
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, jsonify, request, send_from_directory

from transit import checkpoints as cp
from transit import catalog, engine, model, quarters, recompute, routing, samples
from transit.partitions import assign_seats

DATA_ROOT = Path(__file__).resolve().parent.parent / "sandbox_data"


class SessionRegistry:
    """version -> 已打开的 Session。线程内串行操作，锁仅保护字典。"""

    def __init__(self, root: str | Path):
        self.root = str(root)
        self._sessions: dict[str, engine.Session] = {}
        self._lock = threading.Lock()

    def ensure_provisioned(self):
        if not cp.list_versions(self.root):
            samples.provision(self.root)
        missing = [era for era in quarters.ERAS
                   if not (cp.version_dir(self.root, era) / "network.npz").exists()]
        if missing:
            quarters.provision(self.root)

    def versions(self) -> list[dict]:
        out = []
        for v in cp.list_versions(self.root):
            net = cp.load_network(self.root, v)
            out.append(
                {
                    "version": v,
                    "stations": net.n_stations,
                    "edges": net.n_edges,
                    "boundary": int(net.is_boundary.sum()),
                    "held_out": int(net.is_held_out.sum()),
                    "digest": net.digest(),
                    "checkpoints": cp.list_checkpoints(self.root, v),
                }
            )
        return out

    def open_fresh(self, version: str) -> engine.Session:
        net = cp.load_network(self.root, version)
        trips = cp.load_trips(self.root, version)
        sess = engine.open_fresh(self.root, net, trips)
        with self._lock:
            self._sessions[version] = sess
        return sess

    def open_checkpoint(self, version: str, name: str) -> engine.Session:
        sess = engine.open_checkpoint(self.root, version, name)
        with self._lock:
            self._sessions[version] = sess
        return sess

    def get(self, version: str) -> engine.Session:
        with self._lock:
            sess = self._sessions.get(version)
        if sess is None:
            raise KeyError(f"版本 {version} 尚未打开会话")
        return sess

    def close(self, version: str):
        with self._lock:
            self._sessions.pop(version, None)


def create_app(root: str | Path | None = None) -> Flask:
    root = str(root or DATA_ROOT)
    registry = SessionRegistry(root)
    registry.ensure_provisioned()

    app = Flask(
        __name__,
        static_folder=str(Path(__file__).parent / "static"),
        template_folder=str(Path(__file__).parent / "templates"),
    )
    app.registry = registry

    @app.errorhandler(KeyError)
    def handle_missing_session(err):
        return jsonify({"error": str(err), "hint": "请先打开该版本的会话或读入存档点"}), 409

    @app.errorhandler(cp.TopologyError)
    def handle_topology(err):
        return jsonify({"error": str(err)}), 409

    @app.get("/")
    def index():
        return send_from_directory(app.template_folder, "index.html")

    @app.get("/api/versions")
    def api_versions():
        return jsonify(registry.versions())

    @app.post("/api/session/fresh")
    def api_fresh():
        body = request.get_json(force=True)
        sess = registry.open_fresh(body["version"])
        return jsonify(session_payload(sess))

    @app.post("/api/session/open")
    def api_open():
        body = request.get_json(force=True)
        sess = registry.open_checkpoint(body["version"], body["checkpoint"])
        return jsonify(session_payload(sess))

    @app.post("/api/session/close")
    def api_close():
        body = request.get_json(force=True)
        registry.close(body["version"])
        return jsonify({"ok": True})

    @app.get("/api/session/<version>")
    def api_session(version: str):
        return jsonify(session_payload(registry.get(version)))

    @app.post("/api/train")
    def api_train():
        body = request.get_json(force=True)
        sess = registry.get(body["version"])
        steps = int(body.get("steps", 1))
        batch = int(body.get("batch_size", 64))
        mode = body.get("mode", "centralized")
        if mode == "centralized":
            engine.run_centralized(sess, steps, batch)
        else:
            engine.run_distributed(
                sess,
                steps,
                batch,
                n_seats=int(body.get("n_seats", 3)),
                layout_seed=int(body.get("layout_seed", 11)),
            )
        return jsonify(session_payload(sess))

    @app.post("/api/checkpoint")
    def api_checkpoint():
        body = request.get_json(force=True)
        sess = registry.get(body["version"])
        meta = sess.save(body["name"], note=body.get("note", ""))
        return jsonify(meta)

    @app.get("/api/checkpoints/<version>")
    def api_checkpoints(version: str):
        return jsonify(cp.list_checkpoints(registry.root, version))

    @app.post("/api/predict")
    def api_predict():
        body = request.get_json(force=True)
        sess = registry.get(body["version"])
        src = np.asarray([int(body["src"])], dtype=np.int64)
        dst = np.asarray([int(body["dst"])], dtype=np.int64)
        score = float(
            model.predict(
                sess.network, sess.state, src, dst, sess.out_lists, sess.in_lists
            )[0]
        )
        return jsonify(
            {
                "version": body["version"],
                "src": int(body["src"]),
                "dst": int(body["dst"]),
                "score": score,
                "consumed": sess.state.consumed,
                "step": sess.state.step,
            }
        )

    @app.get("/api/topology/<version>")
    def api_topology(version: str):
        """首屏拓扑：返回节点与边（大图由前端抽样渲染，后端给全量计数）。"""
        net = cp.load_network(registry.root, version)
        limit = int(request.args.get("limit", 1500))
        e = min(net.n_edges, limit)
        return jsonify(
            {
                "version": version,
                "n_stations": net.n_stations,
                "n_edges": net.n_edges,
                "rendered_edges": e,
                "stations": [
                    {
                        "id": int(s),
                        "name": str(net.station_names[s]),
                        "boundary": bool(net.is_boundary[s]),
                        "held_out": bool(net.is_held_out[s]),
                    }
                    for s in range(net.n_stations)
                ],
                "edges": [
                    {"src": int(net.edge_src[i]), "dst": int(net.edge_dst[i])}
                    for i in range(e)
                ],
                "digest": net.digest(),
            }
        )

    @app.get("/api/diff")
    def api_diff():
        """并排对比：两张图的边集合差异。"""
        left = request.args["left"]
        right = request.args["right"]
        a = cp.load_network(registry.root, left)
        b = cp.load_network(registry.root, right)
        ea = set(zip(a.edge_src.tolist(), a.edge_dst.tolist()))
        eb = set(zip(b.edge_src.tolist(), b.edge_dst.tolist()))
        return jsonify(
            {
                "left": left,
                "right": right,
                "left_edges": a.n_edges,
                "right_edges": b.n_edges,
                "shared": len(ea & eb),
                "only_left": len(ea - eb),
                "only_right": len(eb - ea),
                "only_right_sample": sorted(eb - ea)[:200],
                "only_left_sample": sorted(ea - eb)[:200],
            }
        )

    @app.get("/api/seats/<version>")
    def api_seats(version: str):
        """预览某套布局下边界站的席位归属（换席位可视化）。"""
        n_seats = int(request.args.get("n_seats", 3))
        layout_seed = int(request.args.get("layout_seed", 11))
        net = cp.load_network(registry.root, version)
        seat_map = assign_seats(net, n_seats, layout_seed)
        return jsonify(
            {
                "version": version,
                "n_seats": n_seats,
                "layout_seed": layout_seed,
                "boundary_seats": {
                    int(s): int(seat_map[s]) for s in net.boundary_indices()
                },
            }
        )

    # ------------------------------------------------------------------
    # 旧城导览册：季度图、候选清单、导览签工作流
    # ------------------------------------------------------------------

    @app.get("/api/quarters")
    def api_quarters():
        out = []
        for era in quarters.ERAS:
            net = cp.load_network(registry.root, era)
            out.append(
                {
                    "era": era,
                    "stations": net.n_stations,
                    "edges": net.n_edges,
                    "station_keys": [int(k) for k in net.station_ids],
                    "names": [str(n) for n in net.station_names],
                    "digest": net.digest(),
                }
            )
        return jsonify(out)

    @app.get("/api/survey/<era>")
    def api_survey(era: str):
        """候选清单：当季整图单推（或指定旧存档点参数重放）。"""
        checkpoint = request.args.get("checkpoint")
        if checkpoint:
            survey = recompute.replay_survey_from_checkpoint(
                registry.root, era, checkpoint
            )
        else:
            net = cp.load_network(registry.root, era)
            sess = engine.open_fresh(
                registry.root, net, cp.load_trips(registry.root, era)
            )
            engine.run_centralized(sess, catalog.GUIDE_STEPS, catalog.GUIDE_BATCH)
            survey = recompute.build_survey(net, sess.state)
        return jsonify(survey.to_json())

    @app.get("/api/cards")
    def api_cards():
        status = request.args.get("status")
        return jsonify([c.to_json() for c in catalog.list_cards(registry.root, status)])

    @app.post("/api/cards/import")
    def api_cards_import():
        body = request.get_json(force=True)
        card = catalog.import_card(
            registry.root,
            card_id=body["card_id"],
            title=body.get("title", ""),
            cover_era=body.get("cover_era"),
            route_keys=body.get("route_keys", []),
            note=body.get("note", ""),
        )
        return jsonify(card.to_json())

    @app.post("/api/cards/<card_id>/trace")
    def api_cards_trace(card_id: str):
        body = request.get_json(force=True) or {}
        card = catalog.trace_card(
            registry.root, card_id,
            checkpoint=body.get("checkpoint"),
            threshold=float(body.get("threshold", routing.DEFAULT_THRESHOLD)),
        )
        return jsonify(card.to_json())

    @app.post("/api/cards/<card_id>/check")
    def api_cards_check(card_id: str):
        body = request.get_json(force=True) or {}
        card = catalog.check_stations(
            registry.root, card_id,
            threshold=float(body.get("threshold", routing.DEFAULT_THRESHOLD)),
        )
        return jsonify(card.to_json())

    @app.post("/api/cards/<card_id>/issue")
    def api_cards_issue(card_id: str):
        body = request.get_json(force=True)
        card = catalog.issue_card(
            registry.root, card_id,
            signed_era=body["signed_era"],
            checkpoint=body.get("checkpoint"),
            threshold=float(body.get("threshold", routing.DEFAULT_THRESHOLD)),
        )
        return jsonify(card.to_json())

    @app.get("/api/cards/<card_id>/verify")
    def api_cards_verify(card_id: str):
        return jsonify(catalog.verify_issued(registry.root, card_id))

    @app.post("/api/recompute")
    def api_recompute():
        body = request.get_json(force=True)
        version = body["version"]
        net = cp.load_network(registry.root, version)
        sess = engine.open_fresh(
            registry.root, net, cp.load_trips(registry.root, version)
        )
        engine.run_centralized(sess, catalog.GUIDE_STEPS, catalog.GUIDE_BATCH)
        raw = body.get("routes") or [
            [1, 2, 3, 6, 7, 8], [1, 2, 3, 6, 20, 13, 14],
            [5, 6, 20, 9], [16, 17, 18],
        ]
        result = recompute.recompute_two_partitions(
            net, sess.state, raw, workers=int(body.get("workers", 2))
        )
        return jsonify(
            {
                "version": version,
                "elapsed_s": result["elapsed_s"],
                "n_routes": result["n_routes"],
                "affected_per_partition": list(result["affected_per_partition"]),
                "within_budget": result["elapsed_s"] <= recompute.REPLAY_BUDGET_S,
                "results": result["results"],
            }
        )

    return app


def session_payload(sess: engine.Session) -> dict:
    net, state, trips = sess.network, sess.state, sess.trips
    return {
        "version": net.version,
        "step": state.step,
        "consumed": state.consumed,
        "n_trips": trips.n_trips,
        "n_stations": net.n_stations,
        "n_edges": net.n_edges,
        "bias": state.bias,
        "topology_digest": state.topology_digest,
        "held_out": sess.held_out(),
        "history": state.history,
        "checkpoints": cp.list_checkpoints(sess.root, net.version),
    }


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8000, debug=False)
