"""旧城导览册的复刻：历史导览签迁入、按当季图试走、核站、签发。

工作流
------
1. 编辑把旧册里的推荐路线作为一张 *导览签* 迁入（可批量）。
2. 每张签带一个 cover_era（封面所写历史年代）。若年代无法确定，直接
   转入 ``pending_review``（待核稿），绝不猜算。
3. 对年代明确的签，用 **当季历史图** 的模型给可通行边打分，沿规划路线
   逐段试走；逐段记录得分与是否通行。
4. 编辑沿途核对站点：试走时每个站点必须存在于当季图中，且落点与
   签面站点按全局站号一一对上。
5. 核站通过后签发：签发记录冻结当季参数快照摘要与逐段得分，封面年代
   必须与试走所用季度一致（严丝合缝）。
6. 签发后的册子只读：新图上的任何标签/权重改动都不会反向写回。

跨季识别一律按全局站号，不按站名：同名站（旧木桥与新桥都叫「新桥」）
是不同实体，避免把不同季度的同名站错认成同一个。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import checkpoints as cp
from . import quarters, routing
from .schema import TopologyError

# 季度签迁移与签发的落盘位置：独立于线网版本目录，属于"册子"域
CATALOG_DIR = "catalog"

STATUS_PENDING = "pending_review"      # 日期说不清，待核稿
STATUS_DRAFT = "draft"                 # 已迁入，尚未试走
STATUS_TRACED = "traced"               # 当季试走完成，待核站
STATUS_CHECKED = "checked"             # 沿途核站通过，待签发
STATUS_ISSUED = "issued"               # 已签发（只读）
STATUS_REJECTED = "rejected"           # 时段/路线无法在当季落地的旧件

# 确定性基线训练口径：导览册与验收共用同一套
GUIDE_STEPS = 12
GUIDE_BATCH = 64

_ERA_ALIASES: dict[str, str] = {
    # 封面常见写法 -> 标准季度码。只有能唯一落季的写法才登记；
    # 含糊写法（如「光绪年间」「1881 年」）不进此表，一律待核稿。
    "1880年第一季": "1880Q1",
    "1880年第二季": "1880Q2",
    "1880年第三季": "1880Q3",
    "1881年第一季": "1881Q1",
    "1881年第二季": "1881Q2",
    "1881年第三季": "1881Q3",
}


def _root(root: str | Path) -> Path:
    p = Path(root) / CATALOG_DIR
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_cover_era(cover_era: str | None) -> str | None:
    """封面年代 -> 标准季度码；无法唯一确定时返回 None（待核稿）。"""
    if not cover_era:
        return None
    text = str(cover_era).strip()
    if text in quarters.ERAS:
        return text
    return _ERA_ALIASES.get(text)


@dataclass
class GuideCard:
    """一张迁入的旧导览签。"""

    card_id: str
    title: str
    cover_era: str | None            # 封面所写历史年代（原始文本）
    era: str | None                  # 归一化季度码，None 表示待核稿
    route_keys: list[int]            # 签面路线的全局站号
    status: str
    source: str = "legacy-book"
    trace: list[dict] = field(default_factory=list)
    checked_stations: list[int] = field(default_factory=list)
    issued: dict | None = None
    note: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def _card_path(root: str | Path, card_id: str) -> Path:
    return _root(root) / Path(card_id).name / "card.json"


def _write_card(root: str | Path, card: GuideCard) -> None:
    p = _card_path(root, card.card_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(card.to_json(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_card(root: str | Path, card_id: str) -> GuideCard:
    raw = json.loads(_card_path(root, card_id).read_text(encoding="utf-8"))
    return GuideCard(**raw)


def list_cards(root: str | Path, status: str | None = None) -> list[GuideCard]:
    base = _root(root)
    cards = []
    for p in sorted(base.iterdir()) if base.exists() else []:
        f = p / "card.json"
        if f.exists():
            cards.append(GuideCard(**json.loads(f.read_text(encoding="utf-8"))))
    if status is not None:
        return [c for c in cards if c.status == status]
    return cards


def _normalize_route(route_keys) -> list[int] | None:
    """把签面路线规范成全局站号序列；空/单站视为无效，无法落地。"""
    if not route_keys:
        return None
    out = [int(k) for k in route_keys]
    if len(out) < 2:
        return None
    return out


def import_card(
    root: str | Path,
    *,
    card_id: str,
    title: str,
    cover_era: str | None,
    route_keys,
    note: str = "",
) -> GuideCard:
    """迁入一张旧导览签。

    * 路线为空/不足两站 -> rejected（旧件无法落地）。
    * 封面年代说不清 -> pending_review，不计算任何分数。
    * 年代明确但该季图缺少路线中的站点 -> rejected（年代与站点不符）。
    其余进入 draft，等待当季试走。
    """
    route = _normalize_route(route_keys)
    era = resolve_cover_era(cover_era)

    if route is None:
        return _persist(
            root,
            GuideCard(
                card_id=card_id,
                title=title,
                cover_era=cover_era,
                era=era,
                route_keys=[],
                status=STATUS_REJECTED,
                note=f"路线不足两站，无法落地；{note}".strip("；"),
            ),
        )

    if era is None:
        return _persist(
            root,
            GuideCard(
                card_id=card_id,
                title=title,
                cover_era=cover_era,
                era=None,
                route_keys=route,
                status=STATUS_PENDING,
                note=f"封面年代无法唯一确定，转待核稿，不猜算；{note}".strip("；"),
            ),
        )

    network = cp.load_network(root, era)
    missing = [k for k in route if k not in quarters.resident_keys(network)]
    if missing:
        return _persist(
            root,
            GuideCard(
                card_id=card_id,
                title=title,
                cover_era=cover_era,
                era=era,
                route_keys=route,
                status=STATUS_REJECTED,
                note=f"路线站点 {missing} 在 {era} 不存在，年代不符；{note}".strip("；"),
            ),
        )

    return _persist(
        root,
        GuideCard(
            card_id=card_id,
            title=title,
            cover_era=cover_era,
            era=era,
            route_keys=route,
            status=STATUS_DRAFT,
            note=note,
        ),
    )


def _persist(root: str | Path, card: GuideCard) -> GuideCard:
    """落盘一张卡；磁盘上已签发的同号旧册只读，任何迁入/改签都不得覆盖。"""
    path = _card_path(root, card.card_id)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("status") == STATUS_ISSUED:
            raise TopologyError("同号旧册已签发，拒绝反向覆盖")
    _write_card(root, card)
    return card


def _load_era_session(root: str | Path, era: str, checkpoint: str | None):
    """取当季图与训练状态：优先读存档点，否则用固定步数训练到可用状态。"""
    network = cp.load_network(root, era)
    if checkpoint:
        return _open_checkpoint_or_fail(root, era, checkpoint)
    return _train_fixed(root, network)


def _open_checkpoint_or_fail(root, era, name):
    from .engine import open_checkpoint

    return open_checkpoint(root, era, name)


def _train_fixed(root, network, steps: int | None = None, batch: int = GUIDE_BATCH):
    from .engine import open_fresh, run_centralized

    steps = GUIDE_STEPS if steps is None else steps
    trips = cp.load_trips(root, network.version)
    sess = open_fresh(root, network, trips)
    run_centralized(sess, steps, batch)
    return sess



def trace_card(
    root: str | Path,
    card_id: str,
    *,
    checkpoint: str | None = None,
    threshold: float = routing.DEFAULT_THRESHOLD,
) -> GuideCard:
    """按当季历史图给路线逐段试走，记录得分与沿途站点。"""
    card = load_card(root, card_id)
    if card.status in (STATUS_ISSUED,):
        raise TopologyError("已签发的导览签只读，不能重走")
    if card.status == STATUS_PENDING:
        raise TopologyError("待核稿的旧件年代不明，不能按季试走")
    if card.era is None:
        raise TopologyError("导览签缺少可用的季度")

    session = _load_era_session(root, card.era, checkpoint)
    network = session.network
    card.trace = routing.trace_steps(
        network,
        session.state,
        card.route_keys,
        session.out_lists,
        session.in_lists,
        threshold,
    )
    card.note = (
        f"{card.era} 当季试走，{len(card.trace)} 段，"
        f"阈值 {threshold:.4f}"
    )
    card.status = STATUS_TRACED
    _write_card(root, card)
    return card


def check_stations(root: str | Path, card_id: str, threshold: float = routing.DEFAULT_THRESHOLD) -> GuideCard:
    """沿途核对站点：每段必须命中当季图、且站点在当季存在、路径连续。"""
    card = load_card(root, card_id)
    if card.status not in (STATUS_TRACED, STATUS_CHECKED):
        raise TopologyError("需先完成当季试走，才能核站")
    if card.era is None:
        raise TopologyError("导览签缺少可用的季度")

    network = cp.load_network(root, card.era)
    residents = quarters.resident_keys(network)
    problems = []
    for step in card.trace:
        if step.get("reason") == "edge_missing_in_era":
            problems.append(f"{step['from_key']}->{step['to_key']} 在 {card.era} 无此路段")
            continue
        if step["from_key"] not in residents or step["to_key"] not in residents:
            problems.append(
                f"{step['from_key']}->{step['to_key']} 站点不在 {card.era}"
            )
    if problems:
        card.note = "核站未通过：" + "；".join(problems)
        card.status = STATUS_REJECTED
        _write_card(root, card)
        return card

    # 记录路径上实际经过的全部站点（按全局站号）
    visited = [card.trace[0]["from_key"]] + [s["to_key"] for s in card.trace]
    card.checked_stations = visited
    if routing.path_is_passable(card.trace):
        card.status = STATUS_CHECKED
        card.note = f"核站通过，{len(visited)} 站沿途可步行"
    else:
        card.status = STATUS_REJECTED
        card.note = "核站发现不可通行路段，退回"
    _write_card(root, card)
    return card


def issue_card(
    root: str | Path,
    card_id: str,
    *,
    signed_era: str,
    checkpoint: str | None = None,
    threshold: float = routing.DEFAULT_THRESHOLD,
) -> GuideCard:
    """签发。

    封面年代必须与试走所用季度一致（严丝合缝）；签约时把逐段得分与
    参数摘要冻结进签发记录，之后只读。
    """
    card = load_card(root, card_id)
    if card.status == STATUS_ISSUED:
        raise TopologyError("导览签已签发，不可重复签发")
    if card.status != STATUS_CHECKED:
        raise TopologyError(f"导览签状态为 {card.status}，未通过核站不能签发")

    signed = resolve_cover_era(signed_era)
    if signed is None or signed != card.era:
        raise TopologyError(
            f"封面年代 {signed_era!r} 与当季试走季度 {card.era} 不一致，拒绝签发"
        )
    if not card.checked_stations:
        raise TopologyError("缺少沿途核站记录，拒绝签发")

    session = _load_era_session(root, card.era, checkpoint)
    # 按同一得分与通行限制原样复演一遍，确保签发内容可复现
    replay = routing.trace_steps(
        session.network,
        session.state,
        card.route_keys,
        session.out_lists,
        session.in_lists,
        threshold,
    )
    if not routing.path_is_passable(replay):
        raise TopologyError("签发复演时路径不可通行，拒绝签发")

    card.trace = replay
    card.status = STATUS_ISSUED
    card.issued = {
        "era": card.era,
        "cover_era": card.cover_era,
        "signed_era": signed,
        "threshold": float(threshold),
        "route_keys": list(card.route_keys),
        "checked_stations": list(card.checked_stations),
        "steps": replay,
        "params_digest": session.state.params_digest(),
        "topology_digest": session.network.digest(),
        "issued_at": time.time(),
        "label": _label_fingerprint(session),
    }
    card.note = f"已签发：{signed}，共 {len(replay)} 段，封面年代与当季一致"
    _write_card(root, card)
    return card


def _label_fingerprint(session) -> str:
    """冻结签发时所用版本标签（行程目标）。仅作只读快照，不回写。"""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(session.trips.labels, dtype=np.float64).tobytes())
    return h.hexdigest()


def verify_issued(root: str | Path, card_id: str, checkpoint: str | None = None) -> dict:
    """用当季图与同一阈值复演签发路径，返回是否与原签发逐段一致。"""
    card = load_card(root, card_id)
    if card.status != STATUS_ISSUED or card.issued is None:
        raise TopologyError("该导览签尚未签发")

    session = _load_era_session(root, card.issued["era"], checkpoint)
    replay = routing.trace_steps(
        session.network,
        session.state,
        card.issued["route_keys"],
        session.out_lists,
        session.in_lists,
        card.issued["threshold"],
    )
    same_steps = len(replay) == len(card.issued["steps"]) and all(
        a["from_key"] == b["from_key"]
        and a["to_key"] == b["to_key"]
        and a["edge_id"] == b["edge_id"]
        and abs(a["score"] - b["score"]) < 1e-12
        and a["passable"] == b["passable"]
        for a, b in zip(replay, card.issued["steps"])
    )
    return {
        "card_id": card_id,
        "era": card.issued["era"],
        "same_steps": same_steps,
        "passable": routing.path_is_passable(replay),
        "steps": replay,
    }


def issued_guard(card: GuideCard) -> None:
    """已签发册子只读：任何试图改写其内含字段的调用都应拒绝。"""
    if card.status == STATUS_ISSUED:
        raise TopologyError("已签发导览签只读，禁止反向写入新图标签")


def verify_cover_matches_era(card: GuideCard) -> bool:
    cover = resolve_cover_era(card.cover_era)
    return cover is not None and cover == card.era
