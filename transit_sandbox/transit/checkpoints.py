"""按线网版本命名空间的存读档。

磁盘布局::

    data_root/
      versions/<version>/
        network.npz / trips.npz          线网与全量行程（每版本一份）
        checkpoints/<name>/
          meta.json                      小而全的存档点元数据
          node_w.npy edge_w.npy          原始二进制，加载可 mmap
          history.json

版本之间目录完全独立：新版线网多出的边只存在新版本目录里，物理上
不可能串进旧版。打开同一个存档点多次只是反复读取同一只读文件，
训练游标 (consumed) 固化在存档中，不会重复消费任何行程。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .schema import Network, TopologyError, TrainingState, TripSet


def version_dir(root: str | Path, version: str) -> Path:
    safe = Path(version).name  # 防路径穿越
    return Path(root) / "versions" / safe


def checkpoint_dir(root: str | Path, version: str, name: str) -> Path:
    return version_dir(root, version) / "checkpoints" / Path(name).name


def save_network(root: str | Path, network: Network) -> Path:
    d = version_dir(root, network.version)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / "network.npz",
        station_ids=network.station_ids,
        station_names=network.station_names,
        is_boundary=network.is_boundary,
        is_held_out=network.is_held_out,
        edge_src=network.edge_src,
        edge_dst=network.edge_dst,
        edge_weights=network.edge_weights,
    )
    (d / "VERSION").write_text(network.version, encoding="utf-8")
    return d / "network.npz"


def save_trips(root: str | Path, trips: TripSet) -> Path:
    d = version_dir(root, trips.version)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / "trips.npz",
        src=trips.src,
        dst=trips.dst,
        labels=trips.labels,
        trip_ids=trips.trip_ids,
    )
    return d / "trips.npz"


def load_network(root: str | Path, version: str) -> Network:
    with np.load(version_dir(root, version) / "network.npz") as z:
        return Network(
            version=version,
            station_ids=z["station_ids"].copy(),
            station_names=z["station_names"].copy(),
            is_boundary=z["is_boundary"].copy(),
            is_held_out=z["is_held_out"].copy(),
            edge_src=z["edge_src"].copy(),
            edge_dst=z["edge_dst"].copy(),
            edge_weights=z["edge_weights"].copy(),
        )


def load_trips(root: str | Path, version: str) -> TripSet:
    with np.load(version_dir(root, version) / "trips.npz") as z:
        return TripSet(
            version=version,
            src=z["src"].copy(),
            dst=z["dst"].copy(),
            labels=z["labels"].copy(),
            trip_ids=z["trip_ids"].copy(),
        )


def list_versions(root: str | Path) -> list[str]:
    base = Path(root) / "versions"
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir())


def list_checkpoints(root: str | Path, version: str) -> list[dict]:
    cdir = version_dir(root, version) / "checkpoints"
    if not cdir.exists():
        return []
    out = []
    for cp in sorted(cdir.iterdir()):
        meta_path = cp / "meta.json"
        if meta_path.exists():
            out.append(json.loads(meta_path.read_text(encoding="utf-8")))
    return out


def save_checkpoint(root: str | Path, state: TrainingState, name: str, note: str = "") -> dict:
    cp = checkpoint_dir(root, state.version, name)
    cp.mkdir(parents=True, exist_ok=True)
    np.save(cp / "node_w.npy", state.node_w)
    np.save(cp / "edge_w.npy", state.edge_w)
    meta = {
        "name": name,
        "version": state.version,
        "step": state.step,
        "consumed": state.consumed,
        "bias": state.bias,
        "topology_digest": state.topology_digest,
        "trip_digest": state.trip_digest,
        "global_seed": state.global_seed,
        "params_digest": state.params_digest(),
        "saved_at": time.time(),
        "note": note,
    }
    (cp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (cp / "history.json").write_text(
        json.dumps(state.history, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def load_checkpoint(
    root: str | Path,
    version: str,
    name: str,
    network: Network | None = None,
    mmap: bool = True,
) -> tuple[TrainingState, Network]:
    """读档。默认以 mmap 方式映射权重，大文件也不经过解压拷贝。

    会用线网文件重新计算拓扑摘要并与存档比对，拓扑对不上直接拒绝。
    """
    cp = checkpoint_dir(root, version, name)
    meta = json.loads((cp / "meta.json").read_text(encoding="utf-8"))
    if network is None:
        network = load_network(root, version)
    if network.digest() != meta["topology_digest"]:
        raise TopologyError(
            f"存档 {name} 的拓扑摘要与线网 {version} 当前文件不一致，拒绝读档"
        )
    mmap_mode = "r" if mmap else None
    node_w = np.load(cp / "node_w.npy", mmap_mode=mmap_mode)
    edge_w = np.load(cp / "edge_w.npy", mmap_mode=mmap_mode)
    # 训练会原地更新权重，mmap 只读视图需要在引擎层 copy；此处给可变副本
    node_w = np.array(node_w, dtype=np.float64)
    edge_w = np.array(edge_w, dtype=np.float64)
    history = json.loads((cp / "history.json").read_text(encoding="utf-8"))
    state = TrainingState(
        version=version,
        step=meta["step"],
        consumed=meta["consumed"],
        node_w=node_w,
        edge_w=edge_w,
        bias=float(meta["bias"]),
        topology_digest=meta["topology_digest"],
        trip_digest=meta["trip_digest"],
        global_seed=meta["global_seed"],
        history=history,
    )
    return state, network


def delete_checkpoint(root: str | Path, version: str, name: str) -> None:
    import shutil

    shutil.rmtree(checkpoint_dir(root, version, name))
