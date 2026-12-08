"""Small, local reference complexes shared by the topology and training tests."""
import gzip
import json

import pytest
import torch

from Lefschetz.Lifting import simplicial_complex


# The boundary of a tetrahedron and a six-vertex triangulation of RP².
SPHERE = [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4)]
PROJECTIVE = [(1, 2, 3), (1, 2, 4), (1, 3, 5), (1, 4, 6), (1, 5, 6),
              (2, 3, 6), (2, 4, 5), (2, 5, 6), (3, 4, 5), (3, 4, 6)]


@pytest.fixture(scope="session", autouse=True)
def small_cpu_kernels():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def projective_plane():
    return simplicial_complex(PROJECTIVE)[0]


@pytest.fixture
def mantra_root(tmp_path, monkeypatch):
    """A local MANTRA-format file with two known homology types and nonempty splits."""
    def unexpected_download(*args, **kwargs):
        pytest.fail("the test dataset must be read from its local fixture")

    monkeypatch.setattr("urllib.request.urlretrieve", unexpected_download)
    path = tmp_path / "mantra" / "latest" / "2_manifolds.json.gz"
    path.parent.mkdir(parents=True)
    entries = []
    for name, facets, ranks, torsion in [
        ("S2", SPHERE, [1, 0, 1], ["", "", ""]),
        ("RP2", PROJECTIVE, [1, 0, 0], ["", "Z_2", ""]),
    ]:
        for i in range(5):
            entries.append(dict(id=f"{name}-{i}", name=name, triangulation=facets,
                                betti_numbers=ranks, torsion_coefficients=torsion))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(entries, f)
    return tmp_path
