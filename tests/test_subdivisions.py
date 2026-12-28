"""Independent checks on the topology and pairing of shifted MANTRA inputs."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from Lefschetz.Generalization import paired_metrics
from Lefschetz.Homology import homology_z
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.data.subdivisions import default_variants, select_parents, subdivide

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("dim", [2, 3])
def test_subdivision_of_sphere(dim):
    facets = list(combinations(range(dim + 2), dim + 1))
    parent, _ = simplicial_complex(facets)
    original = homology_z(parent)
    for variant in default_variants(dim):
        cx, x = subdivide(parent, variant, parent_id="example", features="degree")
        assert homology_z(cx) == original
        assert [len(t) for t in x] == cx.num_cells
        if variant.startswith("v"):
            assert cx.num_cells[0] == int(variant[1:])
        elif variant == "barycentric":
            assert cx.num_cells[0] == sum(parent.num_cells)
        else:
            n = round(len(facets) * (0.75 if variant == "stellar75" else 1))
            assert cx.num_cells[0] == dim + 2 + n


def test_stellar_seed_and_target():
    parent, _ = simplicial_complex(list(combinations(range(5), 4)))

    def facets(seed):
        cx, _ = subdivide(parent, "v8", parent_id="sphere", seed=seed)
        return cx.vertex_support(3)

    assert torch.equal(facets(8), facets(8))
    assert not torch.equal(facets(8), facets(9))
    for bad in ("v5", "v4", "stellar50", "x"):
        with pytest.raises(ValueError):
            subdivide(parent, bad, parent_id="sphere")


def test_barycentric_uses_largest_held_out_per_type_in_test_order():
    data = SimpleNamespace(splits={"test": torch.tensor([4, 2, 1, 3])},
                           store=SimpleNamespace(num_cells=torch.tensor([[100], [6], [8], [6], [7]])),
                           info=SimpleNamespace(options={"type_ids": [0, 0, 1, 0, 1],
                                                         "cohort": {"ids": ["a", "c", "d", "b", "e"]}}))
    assert select_parents(data, "barycentric", 1) == [2, 3]
    assert select_parents(data, "barycentric", 100) == [4, 2, 1, 3]
    assert select_parents(data, "v9") == [4, 2, 1, 3]


def test_drop_is_balanced_and_signed():
    truth = np.array([0, 0, 0, 1])
    result = paired_metrics(truth, truth, np.zeros(4))
    assert result["drop_pp"] == 50 and result["agreement"] == 0.75
