"""跨季候选清单与增量重算。

两类跨季场景：
  * **真实中断**：一条线在某季之后停用（旧图里有、新图里没有的拓扑缺口）；
  * **同名站**：另一条线连接的是与往季同名的另一个实体（例如旧木桥）。

看清单时必须"切回旧图"：用旧版拓扑与旧版参数重放，才能复现真实的
调查清单；续训完成后，再用新版拓扑与续训后的参数建立新版清单。

版本隔离：清单随参数一并冻结；新图上改过的标签绝不能反向写回已经
签发出去的旧册。

增量重算：当两个分区各推来 2000 处修订时，只需重走受波及的 100 条
路线；两分区互不相交、并行跑，结果按规范路线顺序拼回。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import checkpoints as cp
from . import model, routing
from .schema import Network, TrainingState

# 跨季候选：全局站号对
CROSS_SEASON_LINKS: tuple[tuple[int, int], ...] = (
    (2, 6),    # 真正的跨季候选：西港 -> 新桥（1881Q1 才建成）
    (22, 24),  # 同名站陷阱：老城 ->「新桥」，实际是早期木桥
)

REVISION_SUPPLY = 2000              # 每个分区推来的修订条数
IMPACTED_ROUTES_PER_PARTITION = 50  # 每分区受波及路线数（两分区共 100 条）
REPLAY_BUDGET_S = 1.0               # 双核重走总预算


@dataclass
class SurveyEntry:
    src_key: int
    dst_key: int
    era: str
    edge_present: bool
    score: float | None
    passable: bool
    verdict: str                # passable / impassable / missing
    note: str = ""

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Survey:
    era: str
    params_digest: str
    topology_digest: str
    created_at: float
    entries: list[SurveyEntry] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "era": self.era,
            "params_digest": self.params_digest,
            "topology_digest": self.topology_digest,
            "created_at": self.created_at,
            "entries": [e.to_json() for e in self.entries],
        }


def _survey_dir(root: str | Path, era: str, name: str) -> Path:
    d = Path(root) / "surveys" / Path(era).name / Path(name).name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_survey(root: str | Path, survey: Survey, name: str) -> Path:
    d = _survey_dir(root, survey.era, name)
    path = d / "survey.json"
    path.write_text(json.dumps(survey.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_survey(root: str | Path, era: str, name: str) -> dict:
    return json.loads((_survey_dir(root, era, name) / "survey.json").read_text(encoding="utf-8"))


def _edge_score_map(network, state, out_lists, in_lists) -> dict[tuple[int, int], float]:
    scores = routing.score_edges(network, state, out_lists, in_lists)
    return {
        (int(network.station_ids[a]), int(network.station_ids[b])): float(v)
        for a, b, v in zip(network.edge_src, network.edge_dst, scores)
    }


def build_survey(
    network: Network,
    state: TrainingState,
    *,
    links: tuple[tuple[int, int], ...] = CROSS_SEASON_LINKS,
    threshold: float = routing.DEFAULT_THRESHOLD,
) -> Survey:
    """用给定图与参数建立候选清单（只读拓扑、只读参数）。"""
    out_lists, in_lists = model._build_adjacency(network)
    score_map = _edge_score_map(network, state, out_lists, in_lists)
    residents = set(int(k) for k in network.station_ids)

    entries = []
    for src, dst in links:
        edge_in_graph = (src, dst) in score_map
        missing_station = src not in residents or dst not in residents
        if not edge_in_graph:
            entries.append(
                SurveyEntry(
                    src_key=int(src),
                    dst_key=int(dst),
                    era=network.version,
                    edge_present=False,
                    score=None,
                    passable=False,
                    verdict="missing",
                    note=(
                        "站点不在本季"
                        if missing_station
                        else "本季无此路段（时序缺口，需人工核稿）"
                    ),
                )
            )
            continue
        score = score_map[(src, dst)]
        ok = routing.is_passable(score, threshold)
        entries.append(
            SurveyEntry(
                src_key=int(src),
                dst_key=int(dst),
                era=network.version,
                edge_present=True,
                score=float(score),
                passable=ok,
                verdict="passable" if ok else "impassable",
            )
        )
    return Survey(
        era=network.version,
        params_digest=state.params_digest(),
        topology_digest=network.digest(),
        created_at=time.time(),
        entries=entries,
    )


def replay_survey_from_checkpoint(
    root: str | Path,
    era: str,
    checkpoint: str,
    *,
    links: tuple[tuple[int, int], ...] = CROSS_SEASON_LINKS,
    threshold: float = routing.DEFAULT_THRESHOLD,
    save_as: str | None = None,
) -> Survey:
    """切回旧图：读旧存档点，用旧版拓扑与旧版参数重放清单。"""
    network = cp.load_network(root, era)
    state, _ = cp.load_checkpoint(root, era, checkpoint, network=network)
    survey = build_survey(network, state, links=links, threshold=threshold)
    if save_as:
        save_survey(root, survey, save_as)
    return survey


def resume_and_survey(
    root: str | Path,
    era: str,
    checkpoint: str,
    *,
    steps: int = 3,
    batch_size: int = 64,
    links: tuple[tuple[int, int], ...] = CROSS_SEASON_LINKS,
    threshold: float = routing.DEFAULT_THRESHOLD,
    save_as: str | None = None,
):
    """从旧存档点续训若干步，再用续训后的参数建立新版清单。"""
    from .engine import open_checkpoint, run_centralized

    session = open_checkpoint(root, era, checkpoint)
    run_centralized(session, steps, batch_size)
    survey = build_survey(
        session.network, session.state, links=links, threshold=threshold
    )
    if save_as:
        save_survey(root, survey, save_as)
    return survey, session


# ---------------------------------------------------------------------------
# 增量重算：两分区各推来一批修订，只重走受波及的路线
# ---------------------------------------------------------------------------


@dataclass
class RouteRevision:
    """一条路线的修订通知。"""

    route_id: int
    keys: list[int]     # 全局站号序列
    partition: int


def revision_supply(partition: int, n: int = REVISION_SUPPLY) -> np.ndarray:
    """确定性生成某分区的 2000 条修订记录。

    每条记录带一个 route_id；把 route_id 去重后剩下的就是"受波及路线"。
    修订本身只是数据量，不逐条参与打分。
    """
    rng = np.random.default_rng(3000 + partition)
    route_ids = rng.integers(0, TOTAL_ROUTES, size=n, dtype=np.int64)
    keys = np.array(sorted(_all_keys()), dtype=np.int64)
    src = keys[rng.integers(0, keys.shape[0], size=n)]
    dst = keys[rng.integers(0, keys.shape[0], size=n)]
    return np.stack([route_ids, src, dst], axis=1)


TOTAL_ROUTES = IMPACTED_ROUTES_PER_PARTITION * 2  # 两分区共 100 条路线


def _all_keys() -> list[int]:
    from .quarters import NAME_BY_KEY

    return list(NAME_BY_KEY.keys())


def build_impacted(
    raw_routes: list[list[int]],
    *,
    per_partition: int = IMPACTED_ROUTES_PER_PARTITION,
) -> tuple[list[RouteRevision], list[RouteRevision]]:
    """把两分区交付的修订落成受波及路线集合。

    每个分区 2000 条修订各自指向本分区一侧的 50 条路线，去重后两分区
    共 100 条路线需要重走。两分区互不相交。
    """
    partitions = ([], [])
    for p in range(2):
        supply = revision_supply(p, REVISION_SUPPLY)
        # 本分区只认领 route_id 落在 [p*50, p*50+50) 的修订
        lo, hi = p * per_partition, (p + 1) * per_partition
        affected = sorted(
            {int(r) for r in supply[:, 0] if lo <= int(r) < hi}
        )
        # 修订数不足以覆盖时按确定性顺序补齐到 50 条，保证数量口径稳定
        candidates = list(range(lo, hi))
        for rid in candidates:
            if rid not in affected:
                affected.append(rid)
        affected = sorted(affected)[:per_partition]
        for rid in affected:
            keys = [int(k) for k in raw_routes[rid % len(raw_routes)]]
            partitions[p].append(RouteRevision(route_id=rid, keys=keys, partition=p))
    return partitions[0], partitions[1]


def _replay_one(
    network: Network,
    state: TrainingState,
    out_lists,
    in_lists,
    rev: RouteRevision,
    threshold: float,
) -> dict:
    steps = routing.trace_steps(
        network, state, rev.keys, out_lists, in_lists, threshold
    )
    return {
        "route_id": rev.route_id,
        "partition": rev.partition,
        "steps": steps,
        "passable": routing.path_is_passable(steps),
    }


def replay_impacted(
    network: Network,
    state: TrainingState,
    revisions: list[RouteRevision],
    *,
    threshold: float = routing.DEFAULT_THRESHOLD,
) -> list[dict]:
    out_lists, in_lists = model._build_adjacency(network)
    return [
        _replay_one(network, state, out_lists, in_lists, rev, threshold)
        for rev in revisions
    ]


def recompute_two_partitions(
    network: Network,
    state: TrainingState,
    raw_routes: list[list[int]],
    *,
    threshold: float = routing.DEFAULT_THRESHOLD,
    workers: int = 2,
) -> dict:
    """双分区增量重算：两分区并行、按规范路线顺序拼回。

    返回耗时与受影响路线结果；两分区结果按 route_id 升序合并，保证与
    "串行跑完两分区" 逐条一致。
    """
    p0, p1 = build_impacted(raw_routes)
    out_lists, in_lists = model._build_adjacency(network)
    t0 = time.perf_counter()

    def run_partition(revs):
        return [
            _replay_one(network, state, out_lists, in_lists, rev, threshold)
            for rev in revs
        ]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        f0 = ex.submit(run_partition, p0)
        f1 = ex.submit(run_partition, p1)
        r0 = f0.result()
        r1 = f1.result()
    elapsed = time.perf_counter() - t0

    merged = sorted(r0 + r1, key=lambda x: x["route_id"])
    return {
        "elapsed_s": elapsed,
        "n_routes": len(merged),
        "affected_per_partition": (len(p0), len(p1)),
        "results": merged,
    }
