"""进程席位分区。

分区只回答一个问题：全局批次里的哪些行程归本席位处理。模型的全部
聚合都按全局规范顺序进行，所以同一个全局批次无论由哪个席位消费，
产生的状态更新逐位相同。边界站归属可以在任意存档点重排（换席位），
续训结果仍与集中训练一致。
"""

from __future__ import annotations

import hashlib

import numpy as np

from .schema import Network, TripSet


def assign_seats(network: Network, n_seats: int, layout_seed: int) -> np.ndarray:
    """把每个边界站确定性地分配到 0..n_seats-1 号席位。

    非边界站按站点编号取模兜底。``layout_seed`` 改变即得到一套新的
    席位布局，用于模拟"边界站换到另一个进程席位"。
    """
    seats = np.empty(network.n_stations, dtype=np.int64)
    for s in range(network.n_stations):
        key = f"{network.version}|{layout_seed}|{s}".encode("utf-8")
        h = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        seats[s] = h % n_seats
    return seats


def trips_for_seat(trips: TripSet, seat_map: np.ndarray, seat: int) -> np.ndarray:
    """返回归本席位的全局行程下标（按规范顺序，保持升序）。"""
    owner = seat_map[trips.src]
    idx = np.nonzero(owner == seat)[0].astype(np.int64)
    return idx


def global_batch_slices(n_trips: int, batch_size: int) -> list[tuple[int, int]]:
    """全局行程流按固定批大小切出的 [start, end) 区间。"""
    return [(i, min(i + batch_size, n_trips)) for i in range(0, n_trips, batch_size)]
