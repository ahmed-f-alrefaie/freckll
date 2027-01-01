"""Test the array form of the chemistry against adding up one reaction at a time."""

import math

import numpy as np
import pytest
from astropy import units as u

from freckll.distill import compensated_product
from freckll.network import ChemicalNetwork, map_production_loss
from freckll.ode import Stoichiometry, construct_jacobian_reaction_terms_sparse, construct_reaction_terms
from freckll.reactions.data import Reaction, ReactionCall
from freckll.solver.solver import evaluate_atmosphere, remember_stoichiometry
from freckll.species import SpeciesFormula

SPECIES = [SpeciesFormula(s) for s in ("H2", "H", "O", "OH", "H2O", "He")]
LAYERS = 4
RNG = np.random.default_rng(0)
DENSITY = RNG.uniform(1, 10, (len(SPECIES), LAYERS))


def _reaction(reactants, products):
    indices = [np.array([SPECIES.index(s) for s in names]) for names in (reactants, products)]
    reaction = Reaction(
        [SPECIES[i] for i in indices[0]], [SPECIES[i] for i in indices[1]], *indices, RNG.uniform(1, 10, LAYERS), []
    )
    reaction.calculate_density_krate(DENSITY)
    return reaction


def _reactions():
    return [
        _reaction(["H2", "O"], ["OH", "H"]),
        # The same species twice, as product and as reactant
        _reaction(["H2"], ["H", "H"]),
        _reaction(["H", "H"], ["H2"]),
        _reaction(["OH", "OH"], ["H2O", "O"]),
        # He and one H come out unchanged
        _reaction(["H", "H", "He"], ["H2", "He"]),
        _reaction(["H", "H2O"], ["H", "H", "OH"]),
    ]


def test_matches_one_reaction_at_a_time():
    reactions = _reactions()
    rates = np.array([r.dens_krate for r in reactions])
    stoichiometry = Stoichiometry(reactions, len(SPECIES))
    production, loss = map_production_loss(reactions)

    expected = construct_reaction_terms(production, loss, SPECIES, LAYERS)
    np.testing.assert_allclose(stoichiometry.reaction_terms(rates), expected, rtol=1e-13)

    expected = construct_jacobian_reaction_terms_sparse(loss, SPECIES, DENSITY)
    actual = stoichiometry.jacobian(rates, DENSITY)
    np.testing.assert_allclose(actual.toarray(), expected.toarray(), rtol=1e-13, atol=1e-13)


def test_nearly_cancelling_rates_stay_accurate():
    """Production and loss can cancel to one part in 1e10, where a plain sum is wrong."""
    rates = np.concatenate([RNG.uniform(1, 2, 500), [0.0]])
    rates[-1] = math.fsum(rates) * (1 - 1e-10)
    signs = np.append(np.ones(500, dtype=np.int64), -1)
    zeros = np.zeros(501, dtype=np.int64)

    total = compensated_product(zeros, np.arange(501), signs, rates[:, None], 1)[0, 0]

    np.testing.assert_allclose(total, math.fsum(signs * rates), rtol=1e-13)


def test_stoichiometry_is_reused_until_the_reactions_change():
    get_stoichiometry = remember_stoichiometry(len(SPECIES))
    reactions = _reactions()
    first = get_stoichiometry(reactions)

    assert get_stoichiometry(list(reactions)) is first
    assert get_stoichiometry(reactions[:-1]) is not first
    # Same number of reactions, in another order
    assert get_stoichiometry(reactions[1:]) is not get_stoichiometry(reactions[:-1])


class DoubledReaction(ReactionCall):
    """A custom class that changes the result of its reaction."""

    def __call__(self, concentration):
        reactions = super().__call__(concentration)
        for reaction in reactions:
            reaction.dens_krate = 2 * reaction.dens_krate
        return reactions


@pytest.mark.parametrize(("reaction_class", "factor"), [(ReactionCall, 1), (DoubledReaction, 2)])
def test_new_reaction_type_only_needs_a_rate_function(reaction_class, factor):
    """A reaction type made as in the porting guide works in the solver without touching the arrays."""

    def rate_with_catalyst(temperature, pressure, thermo_reactants, thermo_products):
        """H2 -> 2H, helped by He, in a form that no built-in reaction has."""
        constant = 1e-20 * np.sqrt(temperature)
        return lambda concentration: [constant * concentration[5] ** 1.5]

    call = reaction_class(SPECIES, SPECIES[:1], [SPECIES[1]] * 2, ["catalysed"], False, rate_with_catalyst)
    thermo = {s: lambda temperature: (temperature * 0, temperature * 0) for s in SPECIES}
    network = ChemicalNetwork(SPECIES, thermo, [call])
    temperature, pressure = np.full(LAYERS, 1500.0) * u.K, np.logspace(0, -3, LAYERS) * u.bar
    network.compile_reactions(temperature, pressure)
    density = network.compiled_density
    # The same in every layer, so there is no vertical transport
    vmr = np.tile([[0.7], [0.1], [0.01], [0.01], [0.01], [0.17]], LAYERS)

    state = evaluate_atmosphere(
        vmr,
        density=density / u.cm**3,
        temperature=temperature,
        pressure=pressure,
        kzz=np.full(LAYERS, 1e8) * u.cm**2 / u.s,
        planet_radius=1 * u.Rjup,
        planet_mass=1 * u.Mjup,
        masses=network.masses,
        network=network,
        get_stoichiometry=remember_stoichiometry(len(SPECIES)),
        enable_diffusion=False,
        enable_settling=False,
    )

    rate = factor * 1e-20 * np.sqrt(1500.0) * (0.17 * density) ** 1.5 * 0.7
    expected = np.zeros_like(vmr)
    expected[0], expected[1] = -rate, 2 * rate
    np.testing.assert_allclose(state.dvmr_dt, expected, rtol=1e-12)


def test_conserves_finds_unbalanced_elements():
    """An element that any reaction creates or destroys cannot be used as a conserved sum."""
    atoms = np.array([[s.composition_dict.get(e, (0,))[0] for s in SPECIES] for e in ("H", "O", "He")])
    assert Stoichiometry(_reactions(), len(SPECIES)).conserves(atoms).all()

    unbalanced = [*_reactions(), _reaction(["OH"], ["H"])]
    np.testing.assert_array_equal(Stoichiometry(unbalanced, len(SPECIES)).conserves(atoms), [True, False, True])
