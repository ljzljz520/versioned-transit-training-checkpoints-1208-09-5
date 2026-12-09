"""训练引擎：集中式与多席位分区式两条入口，共用同一个梯度内核。

不变量：任何一步更新只取决于 (state, 全局批次 [start,end))。

* 集中式：对整批调用 ``model.train_step(mask=None)``。
* 分布式：每个席位用自己的 0/1 掩码调用同一个 ``train_step``。被掩码
  行程的梯度严格为 0，``np.add.at`` 的累加项与顺序都不变；归一化分母
  固定为全局批大小 b。全部席位的更新依次落盘后，参数与集中式逐位
  相同，因此边界站换席位（换 layout_seed）读档续训也完全等价。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import checkpoints as cp
from . import model
from .partitions import assign_seats
from .schema import Network, TrainingState, TripSet


@dataclass
class Session:
    network: Network
    trips: TripSet
    state: TrainingState
    root: str
    out_lists: list
    in_lists: list

    def step_losses(self) -> list[dict]:
        return list(self.state.history)

    def save(self, name: str, note: str = "") -> dict:
        return cp.save_checkpoint(self.root, self.state, name, note)

    def held_out(self) -> dict[int, float]:
        return model.held_out_scores(self.network, self.state)


def open_fresh(root: str, network: Network, trips: TripSet, seed: int = 20261209) -> Session:
    state = model.init_state(network, trips, global_seed=seed)
    out_lists, in_lists = model._build_adjacency(network)
    return Session(network, trips, state, root, out_lists, in_lists)


def open_checkpoint(root: str, version: str, name: str) -> Session:
    network = cp.load_network(root, version)
    state, network = cp.load_checkpoint(root, version, name, network=network)
    trips = cp.load_trips(root, version)
    if trips.digest() != state.trip_digest:
        raise cp.TopologyError(f"行程表摘要与存档 {name} 不一致，拒绝读档")
    out_lists, in_lists = model._build_adjacency(network)
    return Session(network, trips, state, root, out_lists, in_lists)


def run_centralized(session: Session, steps: int, batch_size: int) -> list[dict]:
    """一口气的集中训练：连续消费全局行程流。"""
    return [
        model.train_step(
            session.network,
            session.trips,
            session.state,
            batch_size,
            session.out_lists,
            session.in_lists,
        )
        for _ in range(steps)
    ]


def run_distributed(
    session: Session,
    steps: int,
    batch_size: int,
    n_seats: int,
    layout_seed: int,
) -> list[dict]:
    """多席位协同训练，模拟多进程数据并行。

    每个全局批次先按当前布局生成席位掩码，再让各席位依次把分片更新
    应用到同一份共享参数。掩码只把非本席位行程的梯度置 0，内核的
    累加顺序与集中式完全一致。
    """
    net, trips, state = session.network, session.trips, session.state
    seat_map = assign_seats(net, n_seats, layout_seed)
    history = []
    for _ in range(steps):
        start = state.consumed
        end = min(start + batch_size, trips.n_trips)
        if start >= trips.n_trips:
            break
        src = trips.src[start:end]
        dst = trips.dst[start:end]
        labels = trips.labels[start:end]

        # 先在更新前的同一参数上算整批损失（口径与集中式一致）
        full_loss = model.batch_gradient(
            net, state, src, dst, labels,
            session.out_lists, session.in_lists,
        )[3]

        # 再逐席位算出分片梯度（只读参数、不更新），按固定席位顺序
        # 累加成总梯度后只做一次参数更新，避免多次小步 SGD 与整批
        # 单步 SGD 的数学差异。
        total_grad_node = np.zeros(net.n_stations, dtype=np.float64)
        total_grad_edge = np.zeros(net.n_edges, dtype=np.float64)
        total_grad_bias = 0.0
        seat_counts = []
        for seat in range(n_seats):
            mask = (seat_map[src] == seat).astype(np.float64)
            gn, ge, gb, _seat_loss, active = model.batch_gradient(
                net, state, src, dst, labels,
                session.out_lists, session.in_lists, mask=mask,
            )
            total_grad_node += gn
            total_grad_edge += ge
            total_grad_bias += gb
            seat_counts.append(active)

        model._apply(state, total_grad_node, total_grad_edge, total_grad_bias)
        state.step += 1
        state.consumed = end
        # history 只保留与集中式同构的字段；席位布局作为会话级元数据
        # 另行记录（它不影响数值，也不进入断点状态）
        batch_summary = {
            "step": state.step,
            "loss": full_loss,
            "trip_start": int(start),
            "trip_end": int(end),
            "batch": int(sum(seat_counts)),
        }
        state.history.append(batch_summary)
        history.append(batch_summary)
    return history
