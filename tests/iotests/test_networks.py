"""Test the built-in networks."""

import numpy as np
import pytest
from astropy import units as u

from freckll.io.loader import ace_equil_chemistry_loader, default_network_loader, default_photonetwork_loader


@pytest.fixture(scope="module")
def sulfur_network():
    return default_network_loader("veillet-2026")


def test_sulfur_network_size(sulfur_network):
    assert len(sulfur_network.species) == 231
    assert len(sulfur_network.reaction_calls) == 1689


def test_sulfur_photolysis(sulfur_network):
    """All reactions load and keep the atoms, also those with products such as S1D."""
    photochemistry = default_photonetwork_loader("veillet-2026-photo", sulfur_network.species)
    reactions = photochemistry.photo_reaction_calls
    assert len(reactions) == 83

    atoms = np.array([
        [s.composition_dict.get(e, (0,))[0] for s in sulfur_network.species] for e in ("H", "C", "N", "O", "S")
    ])
    for r in reactions:
        np.testing.assert_array_equal(atoms[:, r.reactant_index], atoms[:, r.product_indices].sum(axis=1))
    assert any(sulfur_network.species[i] == "S1D" for r in reactions for i in r.product_indices)


def test_sulfur_equilibrium(sulfur_network):
    """The built-in thermochemistry has all sulfur species, and solar gas holds its sulfur in H2S."""
    pytest.importorskip("acepython")
    setup = {"species": sulfur_network.species, "temperature": [1000] * u.K, "pressure": [1] * u.bar}

    vmr = ace_equil_chemistry_loader(
        **setup, elements=("H", "He", "C", "N", "O", "S"), abundances=(12, 10.93, 8.39, 7.86, 8.73, 7.14)
    )
    sulfur = np.array([s.composition_dict.get("S", (0,))[0] for s in sulfur_network.species])
    hydrogen = np.array([s.composition_dict.get("H", (0,))[0] for s in sulfur_network.species])
    np.testing.assert_allclose((sulfur @ vmr) / (hydrogen @ vmr), 10**-4.86, rtol=1e-3)
    np.testing.assert_allclose(vmr[sulfur_network.species.index("H2S")], sulfur @ vmr, rtol=1e-2)

    with pytest.raises(ValueError, match="abundance for S"):
        ace_equil_chemistry_loader(**setup)


def test_equilibrium_ignores_unused_elements():
    """An abundance for an element that the network does not have changes nothing."""
    pytest.importorskip("acepython")
    species = default_network_loader("venot-methanol-2020-reduced").species
    setup = {"species": species, "temperature": [1000] * u.K, "pressure": [1] * u.bar}

    expected = ace_equil_chemistry_loader(
        **setup, elements=("H", "He", "C", "N", "O"), abundances=(12, 10.93, 8.39, 7.86, 8.73)
    )
    vmr = ace_equil_chemistry_loader(
        **setup, elements=("H", "He", "C", "N", "O", "S"), abundances=(12, 10.93, 8.39, 7.86, 8.73, 7.14)
    )
    np.testing.assert_array_equal(vmr, expected)
