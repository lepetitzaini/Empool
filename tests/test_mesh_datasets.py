"""Offline mesh ingestion, invariants, leakage checks and a CPU training step."""
import hashlib
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from Lefschetz.Training import Config, Stats, build_model, train_step
from Lefschetz.data import ComplexStore, DatasetSpec, load_spec, manifest_path
from Lefschetz.data.adapters import mesh
from Lefschetz.data.cache import cache_path

pytestmark = pytest.mark.integration

POS = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
TRI = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def test_geometry_edge_order_similarity_and_winding():
    cx, pos, x = mesh.triangular_mesh(POS, TRI)
    cx.validate()
    assert cx.num_cells == [4, 6, 4]
    assert torch.allclose(pos.mean(0), torch.zeros(3), atol=1e-7)
    assert torch.isclose(pos.norm(dim=1).max(), torch.tensor(1.))
    torch.testing.assert_close(x[0], torch.tensor([np.pi/2, np.pi/4, np.pi/4, 1., 1.]))
    _, _, changed = mesh.triangular_mesh(3 * POS[:, [1, 2, 0]] + 7, TRI[::-1, ::-1])
    torch.testing.assert_close(x, changed)


def test_reject_bad_surfaces_and_obj_indices():
    for faces in (TRI[:3], TRI + 1, np.vstack([TRI, TRI[0, ::-1]]), TRI.astype(float),
                  np.array([[0, 0, 1], [1, 2, 3]])):
        with pytest.raises(ValueError):
            mesh.triangular_mesh(POS, faces)
    for row in ([np.nan, 0, 1], [0, 0, 0], [2, 0, 0]):
        with pytest.raises(ValueError):
            mesh.triangular_mesh(np.vstack([POS[:3], row]), TRI)
    with pytest.raises(ValueError, match="vertex link"):
        mesh.triangular_mesh(np.vstack([POS, -POS[1:]]), np.vstack([TRI, np.where(TRI, TRI + 3, 0)]))
    raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    for line in (b"f 0 1 2", b"f 1 2 4", b"f 1 2 3 4"):
        with pytest.raises(ValueError):
            mesh._obj(raw + line)
    assert mesh._obj(raw + b"f -3/1 -2/2 -1/3 # comment")[1].tolist() == [[0, 1, 2]]


def test_collinear_cube_repair_preserves_positions_and_cell_counts():
    # Split edge 0-1 on only one side of a tetrahedron and fill the gap with a flat face.
    pos = np.vstack([POS, [0.5, 0., 0.]])
    tri = np.vstack([TRI[1:], [0, 4, 2], [4, 1, 2], [0, 1, 4]])
    with pytest.raises(ValueError, match="degenerate"):
        mesh.triangular_mesh(pos, tri)
    fixed, flips = mesh._repair_cubes(pos, tri)
    assert flips == [[0, 1, 4, 3]]
    cx, _, x = mesh.triangular_mesh(pos, fixed)
    assert cx.num_cells == [5, 9, 6] and torch.isfinite(x).all()
    cx.validate()


def _fixture(name, root, monkeypatch, duplicate=False):
    source = mesh.SOURCES[name]
    path = root / "mesh" / (source.folder + ".tar.gz")
    path.parent.mkdir()
    with tarfile.open(path, "w:gz") as archive:
        for label in ("b", "a"):
            for i in reversed(range(6)):
                split = "test" if i == 5 else "train"
                file = 0 if duplicate and i == 5 else i
                header = tarfile.TarInfo(f"{source.folder}/{label}/{split}/{file}.obj")
                height = 20 if i == 5 else 1 + i / 5
                raw = (f"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 {height}\n"
                       "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n").encode()
                header.size = len(raw)
                archive.addfile(header, io.BytesIO(raw))
    monkeypatch.setitem(mesh.SOURCES, name, replace(
        source, classes=2, train=10, test=2, validation_per_class=1,
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    monkeypatch.setattr("urllib.request.urlretrieve", lambda *args: pytest.fail("unexpected download"))
    return path


@pytest.mark.parametrize("name", list(mesh.SOURCES))
def test_mesh_offline_preparation_training_and_split_views(name, tmp_path, monkeypatch):
    path = _fixture(name, tmp_path, monkeypatch)
    cfg = Config.from_file(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml",
                           ["device=cpu", "channels=8"])
    spec = cfg.dataset_spec()
    data = load_spec(spec, tmp_path, verify=-1)
    path.unlink()
    assert data.info.in_channels == [0, 5, 0] and data.info.classes == ["a", "b"]
    assert data.splits["test"].tolist() == [5, 11]
    assert data.store.y[data.splits["val"]].flatten().tolist() == [0, 1]
    record = json.loads(manifest_path(tmp_path, spec).read_text())
    assert record["mesh_ids"][5] == "a/5.obj" and record["classes"] == ["a", "b"]
    train = data.store.batch(data.splits["train"])
    assert train.x[1].mean(0).abs().max() < 1e-5
    torch.testing.assert_close(train.x[1].std(0, correction=0), torch.ones(5))
    batch = data.store.batch([11, 0, 11]).to("cpu")
    assert batch.pos.shape == (12, 3) and torch.equal(batch.pos[:4], batch.pos[-4:])
    assert batch.x[0] is None and batch.x[2] is None
    assert torch.equal(ComplexStore.concat([data.store] * 2).pos, data.store.pos.repeat(2, 1))
    model = build_model(cfg, data.info)
    loss = train_step(model, batch, cfg, data.info, Stats())
    assert torch.isfinite(loss)
    loss.backward()
    alternate = replace(spec, split_seed=7)
    second = load_spec(alternate, tmp_path)
    assert torch.equal(second.splits["test"], data.splits["test"])
    assert not torch.equal(second.splits["val"], data.splits["val"])
    assert not torch.equal(second.store.x[1], data.store.x[1])
    assert torch.equal(load_spec(spec, tmp_path).store.x[1], data.store.x[1])
    constant = replace(spec, features="constant")
    plain = load_spec(constant, tmp_path)
    assert plain.store.x == [None] * 3 and plain.info.in_channels == [0] * 3
    assert cache_path(tmp_path, spec) == cache_path(tmp_path, alternate) == cache_path(tmp_path, constant)
    assert plain.info.options["split_sha256"] == data.info.options["split_sha256"]
    assert second.info.options["split_sha256"] != data.info.options["split_sha256"]


def test_reject_duplicate_ids_and_changed_source(tmp_path, monkeypatch):
    path = _fixture("shrec11", tmp_path, monkeypatch, duplicate=True)
    with pytest.raises(ValueError, match="duplicate mesh"):
        load_spec(DatasetSpec("shrec11"), tmp_path)
    path.write_bytes(b"unknown release")
    with pytest.raises(ValueError, match="checksum"):
        load_spec(DatasetSpec("shrec11"), tmp_path)


@pytest.mark.parametrize("kwargs", [dict(features="degree"), dict(subdivide_test=True),
                                    dict(lifting="graph"), dict(split_protocol="stratified")])
def test_invalid_mesh_policy(kwargs):
    with pytest.raises(ValueError):
        DatasetSpec("shrec11", **kwargs)
