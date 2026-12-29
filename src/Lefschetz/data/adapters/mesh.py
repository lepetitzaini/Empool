"""MeshCNN classification releases. Preserve test IDs and record any retriangulation."""
from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ...Lifting import simplicial_complex
from ..cache import download_checked
from ..storage import ComplexStore, Data, DatasetInfo, _map, _pack, _unpack_all


@dataclass(frozen=True)
class Source:
    folder: str
    link: str
    archive_sha256: str
    classes: int
    train: int
    test: int
    validation_per_class: int
    protocol: str


SOURCES = {
    "shrec11": Source("shrec_16", "w16st84r6wc57u7",
                      "fed18e701e1d3b4e7882b6eaca8640421e23e3ef9443fa6058dfaf9d704f18ae",
                      30, 480, 120, 2, "split16"),
    "cube-engraving": Source("cubes", "2bxs5f9g60wa0wr",
                             "496211c57fd2fa18546bf4859f8cf8df8771831fbd5b46b12f685293f6d3bfe2",
                             22, 3722, 659, 17, "official"),
}


def _obj(raw):
    """Read positions and triangular vertex references only. OBJ indices start at one."""
    vertices, faces = [], []
    for line in raw.splitlines():
        fields = line.partition(b"#")[0].split()
        if not fields:
            continue
        if fields[0] == b"v":
            if len(fields) != 4:
                raise ValueError("expected three coordinates")
            vertices.append([float(t) for t in fields[1:]])
        elif fields[0] == b"f":
            if len(fields) != 4:
                raise ValueError("expected triangular OBJ faces")
            ids = [int(t.partition(b"/")[0]) for t in fields[1:]]
            if any(i == 0 or abs(i) > len(vertices) for i in ids):
                raise ValueError("invalid OBJ vertex index")
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in ids])
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _edge_features(pos, edges, triangles, incidence):
    """Five symmetric, similarity-invariant features in the complex's edge order."""
    face, edge = incidence.numpy()
    order = edge.argsort()
    if not np.all(np.bincount(edge, minlength=len(edges)) == 2):
        raise ValueError("expected exactly two triangles per edge")
    # For each edge, identify its two opposite vertices, independent of face winding.
    opposite = triangles[face[order]].sum(1).reshape(-1, 2) - edges.sum(1)[:, None]
    a, b = pos[edges.T]
    e = b - a
    length2 = (e * e).sum(1)[:, None]
    if np.any(length2 == 0):
        raise ValueError("zero-length edge")
    u = pos[opposite] - a[:, None]
    v = u - e[:, None]
    normal = np.cross(e[:, None], u)
    area2 = np.linalg.norm(normal, axis=2)
    if np.any(area2 == 0):
        raise ValueError("degenerate triangle")
    normal /= area2[:, :, None]
    cosine = (normal[:, 0] * normal[:, 1]).sum(1)
    dihedral = np.arccos(cosine.clip(-1, 1))
    angles = np.arctan2(area2, (u * v).sum(2))
    ratios = area2 / length2
    return np.column_stack((dihedral, np.sort(angles, axis=1), np.sort(ratios, axis=1)))


def _flat_faces(pos, tri):
    a, b, c = pos[tri].transpose(1, 0, 2)
    lengths = np.stack([((u - v) ** 2).sum(1) for u, v in ((b, c), (a, c), (a, b))], 1)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.flatnonzero(area2 <= 1e-12 * lengths.max(1)), lengths


def _repair_cubes(pos, tri):
    """Split the adjacent triangle at an existing collinear vertex in the pinned release."""
    tri = tri.copy()
    repairs = []
    flat, lengths = _flat_faces(pos, tri)
    # Longest first handles nested collinear intervals in brick_61.
    for i in sorted(flat, key=lambda k: -lengths[k].max()):
        middle, a, b = np.roll(tri[i], -int(lengths[i].argmax())).tolist()
        adjacent = np.flatnonzero((tri == a).any(1) & (tri == b).any(1))
        other = adjacent[adjacent != i]
        if len(other) != 1 or lengths[i].min() == 0:
            raise ValueError("invalid collinear face")
        j = other[0]
        tip, = set(tri[j].tolist()) - {a, b}
        if ((tri == middle).any(1) & (tri == tip).any(1)).any():
            raise ValueError("repair would duplicate an edge")
        tri[i], tri[j] = [a, middle, tip], [middle, b, tip]
        repairs.append([a, b, middle, tip])
    return tri, repairs


def _check_links(triangles, count):
    """Two incident faces per edge still allows two surfaces pinched at a vertex."""
    links = [{} for _ in range(count)]
    for a, b, c in triangles.tolist():
        for v, left, right in ((a, b, c), (b, c, a), (c, a, b)):
            links[v].setdefault(left, []).append(right)
            links[v].setdefault(right, []).append(left)
    # Each link is 2-regular by the edge check. Walk its first cycle.
    for link in links:
        start = next(iter(link))
        prev, cur = start, link[start][0]
        visited = 1
        while cur != start:
            a, b = link[cur]
            prev, cur = cur, a if b == prev else b
            visited += 1
        if visited != len(link):
            raise ValueError("disconnected vertex link")


def triangular_mesh(vertices, faces):
    """Return the signed complex, centered unit-radius positions and raw edge features."""
    pos = np.asarray(vertices, dtype=np.float64)
    tri = np.asarray(faces)
    if pos.ndim != 2 or pos.shape[1] != 3 or not len(pos) or not np.isfinite(pos).all():
        raise ValueError("expected finite 3D vertices")
    if tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "iu":
        raise ValueError("expected integer triangles")
    if tri.min() < 0 or tri.max() >= len(pos) or len(np.unique(tri)) != len(pos):
        raise ValueError("out-of-range index or unused vertex")
    pos = pos - pos.mean(0)
    radius = np.linalg.norm(pos, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("invalid mesh radius")
    pos /= radius
    cx, (_, edges, triangles) = simplicial_complex(tri)
    if len(tri) != len(triangles):
        raise ValueError("duplicate triangle")
    if len(_flat_faces(pos, triangles)[0]):
        raise ValueError("degenerate triangle")
    features = _edge_features(pos, edges, triangles, cx.mu_index[2]).astype(np.float32)
    _check_links(triangles, len(pos))
    if not np.isfinite(features).all():
        raise ValueError("nonfinite edge geometry")
    return cx, torch.from_numpy(pos).float(), torch.from_numpy(features)


def _item(job):
    name, raw, verify, cubes = job
    try:
        vertices, faces = _obj(raw)
        repairs = []
        if cubes:
            faces, repairs = _repair_cubes(vertices, faces)
        cx, pos, x = triangular_mesh(vertices, faces)
        if verify:
            cx.validate()
        return _pack(cx, [None, x, None]), pos.numpy(), repairs
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


def convert(spec, root, workers, verify):
    source = SOURCES[spec.name]
    filename = source.folder + ".tar.gz"
    url = f"https://dl.dropboxusercontent.com/s/{source.link}/{filename}"
    path = download_checked(Path(root, "mesh", filename), url, source.archive_sha256)
    # Read only regular OBJ members. Never extract archive paths to the filesystem.
    files = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.name.endswith(".obj"):
                continue
            folder, label, split, file = member.name.split("/")
            if folder != source.folder or split not in ("train", "test") or not member.isfile():
                raise ValueError(f"unexpected mesh member {member.name}")
            key = (label, file)
            if key in files:
                raise ValueError(f"duplicate mesh ID {key}")
            files[key] = (split, archive.extractfile(member).read())
    classes = sorted({label for label, _ in files})
    ids = sorted(files)
    test = [i for i, key in enumerate(ids) if files[key][0] == "test"]
    if (len(classes), len(ids) - len(test), len(test)) != (source.classes, source.train, source.test):
        raise ValueError("unexpected mesh release counts")
    jobs = [(f"{label}/{file}", files[label, file][1], verify < 0 or i < verify, spec.name == "cube-engraving")
            for i, (label, file) in enumerate(ids)]
    packed, positions, repairs = zip(*_map(_item, jobs, workers))
    y = torch.tensor([[classes.index(label)] for label, _ in ids], dtype=torch.long)
    store = ComplexStore.build(*_unpack_all(packed), y)
    store.pos = torch.from_numpy(np.concatenate(positions))
    options = dict(lifting="simplicial", features=spec.features, archive_sha256=source.archive_sha256,
                   mesh_ids=[job[0] for job in jobs], source_test=test,
                   edge_flips={j[0]: r for j, r in zip(jobs, repairs) if r})
    info = DatasetInfo(spec.name, 2, [0, 5, 0], len(classes), "multiclass", "ce", "accuracy", True,
                       classes=classes, options=options)
    return Data(store, {}, info)


def splits(spec, data, root):
    """Derive validation only from source training IDs. Raw cache stays split-independent."""
    store = data.store
    options = data.info.options
    source = SOURCES[spec.name]
    test = torch.tensor(options["source_test"], dtype=torch.long)
    available = torch.ones(len(store), dtype=torch.bool)
    available[test] = False
    rng = np.random.default_rng(spec.split_seed)
    val = []
    for label in range(source.classes):
        ids = torch.where(available & (store.y[:, 0] == label))[0].numpy()
        if len(ids) <= source.validation_per_class:
            raise ValueError("insufficient training meshes for validation")
        val.extend(rng.permutation(ids)[:source.validation_per_class].tolist())
    val = torch.tensor(sorted(val), dtype=torch.long)
    available[val] = False
    train = torch.where(available)[0]
    if spec.features == "geometry":
        x = store.x[1]
        mask = torch.repeat_interleave(available, store.num_cells[:, 1])
        std, mean = torch.std_mean(x[mask], dim=0, correction=0)
        scale = std.masked_fill(std == 0, 1)
        store.x[1] = (x - mean) / scale
        options.update(edge_mean=mean.tolist(), edge_scale=scale.tolist())
    else:
        store.x[1] = None
        data.info.in_channels = [0, 0, 0]
    return {"train": train, "val": val, "test": test}
