"""Test photodisocciation module."""

import numpy as np
from astropy import units as u

from freckll.network import PhotoChemistry
from freckll.reactions.photo import (
    CrossSection,
    PhotoMolecule,
    PhotoReactionCall,
    QuantumYield,
    StarSpectra,
    optical_depth,
    radiative_transfer,
)
from freckll.species import SpeciesFormula

SPECIES = [SpeciesFormula(s) for s in ("H2O", "OH", "H", "CO2", "CO", "O")]
ALTITUDE = np.array([0.0, 100.0, 250.0]) * u.km
NUMBER_DENSITY = np.linspace(1, 3, 18).reshape(6, 3) * 1e13 / u.cm**3


def test_photomolecule_no_yield():
    """Test the PhotoMolecule class."""
    # Create a mock cross-section
    molecule = "H2O"
    wavelengths = [200, 210, 220] * u.nm
    cross_section_values = [1.0, 2.0, 3.0] * u.cm**2 / u.mol
    cross_section = CrossSection(molecule, wavelengths, cross_section_values)

    # Create a mock molecule

    photo_molecule = PhotoMolecule(molecule, cross_section)

    # Check if the molecule and cross-section are set correctly
    assert photo_molecule.molecule == molecule
    assert photo_molecule.cross_section == cross_section

    # Check if the quantum yields dictionary is initialized correctly
    np.testing.assert_allclose(photo_molecule.get_quantum_yield(0).qy, 1.0)


def test_photomolecule_with_yield():
    """Test the PhotoMolecule class with quantum yields."""
    # Create a mock cross-section
    molecule = "H2O"
    wavelengths = [200, 210, 220] * u.nm
    cross_section_values = [1.0, 2.0, 3.0] * u.cm**2
    cross_section = CrossSection(molecule, wavelengths, cross_section_values)

    # Create a mock quantum yield
    branch_id = 1
    qy_values = np.array([0.5, 0.6, 0.7])
    quantum_yield = QuantumYield(molecule, branch_id, wavelengths, qy_values)

    # Create a PhotoMolecule and add the quantum yield
    photo_molecule = PhotoMolecule(molecule, cross_section)
    photo_molecule.add_quantum_yield(branch_id, quantum_yield)

    # Check if the quantum yield is set correctly
    np.testing.assert_allclose(photo_molecule.get_quantum_yield(branch_id).qy, [0.5, 0.6, 0.7])


def test_photomolecule_interpolation():
    """Test the interpolation of cross-section and quantum yields."""
    # Create a mock cross-section
    molecule = "H2O"
    wavelengths = [200, 210, 220] * u.nm
    cross_section_values = [1.0, 2.0, 3.0] * u.cm**2
    cross_section = CrossSection(molecule, wavelengths, cross_section_values)

    # Create a mock quantum yield
    branch_id = 1
    qy_values = np.array([0.5, 0.6, 0.7])
    quantum_yield = QuantumYield(molecule, branch_id, wavelengths, qy_values)

    # Create a PhotoMolecule and add the quantum yield
    photo_molecule = PhotoMolecule(molecule, cross_section)
    photo_molecule.add_quantum_yield(branch_id, quantum_yield)

    # Interpolate to a new wavelength
    new_wavelengths = [205, 215] * u.nm
    interpolated_photo_molecule = photo_molecule.interp_to(new_wavelengths, 1000 * u.K, 1 * u.bar)

    # Check if the interpolated values are correct
    np.testing.assert_allclose(interpolated_photo_molecule.cross_section.wavelength.value, [205.0, 215.0])


def test_photomolecule_reaction_rate_unit():
    molecule = "H2O"
    wavelengths = [200, 210, 220] * u.nm
    cross_section_values = [1.0, 2.0, 3.0] * u.cm**2
    cross_section = CrossSection(molecule, wavelengths, cross_section_values)

    # Create a mock quantum yield
    branch_id = 1
    qy_values = np.array([0.5, 0.6, 0.7])
    quantum_yield = QuantumYield(molecule, branch_id, wavelengths, qy_values)

    # Create a PhotoMolecule and add the quantum yield
    photo_molecule = PhotoMolecule(molecule, cross_section)
    photo_molecule.add_quantum_yield(branch_id, quantum_yield)

    # Define a mock flux
    flux = np.array([1.0, 2.0, 3.0]) * u.photon / u.cm**2 / u.s / u.nm
    # Calculate the reaction rate
    reaction_rate = photo_molecule.reaction_rate(branch_id, flux)

    # Trapezoid of yield * cross-section * flux = [0.5, 2.4, 6.3] over 10 nm steps, in 1/s
    np.testing.assert_allclose(reaction_rate, 58.0)

    # Energy flux units are converted to photons
    energy_flux = flux.to(u.W / u.m**2 / u.nm, equivalencies=u.spectral_density(wavelengths))
    np.testing.assert_allclose(photo_molecule.reaction_rate(branch_id, energy_flux), 58.0)


def test_rayleigh():
    from freckll.reactions.photo import rayleigh_species

    wavelength = np.array([200, 210, 220]) * u.nm

    check_cross = rayleigh_species["N2"](wavelength)

    check_cross.cross_section.to(u.cm**2)


def _photo_molecule(name, cross_section, cls=PhotoMolecule):
    wavelengths = np.array([100.0, 200.0, 300.0]) * u.nm
    molecule = cls(name, CrossSection(name, wavelengths, np.array(cross_section) * 1e-20 * u.cm**2))
    molecule.add_quantum_yield(1, QuantumYield(name, 1, wavelengths, np.array([0.2, 0.5, 0.9])))
    return molecule


def _compute(calls):
    """Compile the reactions for a star given in energy units and compute them."""
    photochemistry = PhotoChemistry(SPECIES, calls)
    # Uneven grid that does not match the cross-sections
    wavelengths = np.array([90.0, 120.0, 170.0, 180.0, 250.0, 290.0, 320.0]) * u.nm
    photochemistry.set_spectra(StarSpectra(wavelengths, np.arange(1.0, 8.0) * u.W / u.m**2 / u.nm, 1 * u.AU), 1 * u.AU)
    photochemistry.compile_chemistry(np.full(3, 1000.0) * u.K, np.ones(3) * u.bar)
    return photochemistry, photochemistry.compute_reactions(NUMBER_DENSITY, ALTITUDE)


def test_rates_match_each_reaction_on_its_own():
    """Computing all rates together gives the same as integrating one reaction at a time."""
    water, co2 = _photo_molecule(SPECIES[0], [3, 2, 1]), _photo_molecule(SPECIES[3], [1, 5, 2])
    calls = [
        PhotoReactionCall(water, SPECIES[1:3], 1, SPECIES),
        PhotoReactionCall(co2, SPECIES[4:], 1, SPECIES),
        # No yield for this branch, so it is one
        PhotoReactionCall(co2, SPECIES[4:], 2, SPECIES),
    ]
    photochemistry, reactions = _compute(calls)

    tau = optical_depth(
        ALTITUDE, NUMBER_DENSITY, photochemistry.cross_section_array, photochemistry.cross_section_indices
    )
    flux = radiative_transfer(photochemistry.incident_flux, tau, photochemistry.incident_angle)

    assert len(reactions) == len(calls)
    for call, actual in zip(photochemistry.working_reaction_calls, reactions):
        (expected,) = call(flux, NUMBER_DENSITY)
        assert (actual.reaction_rate > 0).all()
        np.testing.assert_allclose(actual.reaction_rate, expected.reaction_rate, rtol=1e-12)
        np.testing.assert_allclose(actual.dens_krate, expected.dens_krate, rtol=1e-12)
        assert actual.products == expected.products


def test_custom_photo_reactions_are_not_bypassed():
    """Subclasses with their own rate are used, next to ordinary reactions and in the same order."""

    class FixedRateMolecule(PhotoMolecule):
        def reaction_rate(self, branch_id, flux):
            return np.full(flux.shape[0], 7.0)

    class DoubledReaction(PhotoReactionCall):
        def __call__(self, flux, number_density):
            (reaction,) = super().__call__(flux, number_density)
            reaction.reaction_rate = reaction.reaction_rate * 2
            return [reaction]

    water = _photo_molecule(SPECIES[0], [3, 2, 1])
    fixed = _photo_molecule(SPECIES[3], [1, 5, 2], FixedRateMolecule)
    _, (doubled, ordinary, constant) = _compute([
        DoubledReaction(water, SPECIES[1:3], 1, SPECIES),
        PhotoReactionCall(water, SPECIES[1:3], 1, SPECIES),
        PhotoReactionCall(fixed, SPECIES[4:], 1, SPECIES),
    ])

    np.testing.assert_allclose(doubled.reaction_rate, 2 * ordinary.reaction_rate)
    np.testing.assert_array_equal(constant.reaction_rate, 7.0)
    np.testing.assert_allclose(constant.dens_krate, 7.0 * NUMBER_DENSITY[3].value)


def test_optical_depth():
    """Each layer adds density * thickness * cross-section of every absorber."""
    cross_sections = np.array([[1.0, 2.0], [3.0, 0.0]]) * 1e-20 * u.cm**2
    tau = optical_depth(ALTITUDE, NUMBER_DENSITY, cross_sections, np.array([0, 3]))

    # The top layer is as thick as the one below it
    thickness = np.array([100.0, 150.0, 150.0]) * 1e5
    density = NUMBER_DENSITY.value
    expected = np.array([(1 * density[0] + 3 * density[3]) * thickness, 2 * density[0] * thickness]).T * 1e-20
    np.testing.assert_allclose(tau.to_value(u.dimensionless_unscaled), expected)
