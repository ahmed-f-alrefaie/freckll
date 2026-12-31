"""Computation of diffusion coefficients."""

import numpy as np
from astropy import units as u

from .species import SpeciesDict, SpeciesFormula

_diffusion_volumes = SpeciesDict({
    SpeciesFormula("C"): 15.9,
    SpeciesFormula("H"): 2.31,
    SpeciesFormula("O"): 6.11,
    SpeciesFormula("N"): 4.54,
    SpeciesFormula("S"): 22.9,
    SpeciesFormula("F"): 14.7,
    SpeciesFormula("Cl"): 21.0,
    SpeciesFormula("Br"): 21.9,
    SpeciesFormula("I"): 29.8,
    SpeciesFormula("He"): 2.67,
    SpeciesFormula("Ne"): 5.98,
    SpeciesFormula("Ar"): 16.2,
    SpeciesFormula("Kr"): 24.5,
    SpeciesFormula("Xe"): 32.7,
    SpeciesFormula("H2"): 6.12,
    SpeciesFormula("D2"): 6.84,
    SpeciesFormula("N2"): 18.5,
    SpeciesFormula("O2"): 16.3,
    SpeciesFormula("CO"): 18.0,
    SpeciesFormula("CO2"): 26.9,
    SpeciesFormula("NH3"): 20.7,
    SpeciesFormula("H2O"): 13.1,
    SpeciesFormula("SF6"): 71.3,
    SpeciesFormula("SO2"): 41.8,
    SpeciesFormula("Cl2"): 38.4,
    SpeciesFormula("Br2"): 69.0,
    SpeciesFormula("N2O"): 35.9,
})


def diffusion_volume(species: SpeciesFormula) -> float:
    """Compute the diffusion volume of a species.

    Uses empirical values for common species. If the species is not found
    we compute the Fuller diffusion volume for a species based on its constituent atoms.

    Args:
        species: The species to compute the diffusion volume

    Returns:
        The diffusion volume of the species.
    """
    if species in _diffusion_volumes:
        return _diffusion_volumes[species]

    # Compute it from constituent atoms
    volume = 0.0
    composition = species.composition().asdict()
    for key, (count, _, _) in composition.items():
        volume += count * _diffusion_volumes.get(key, 0.0)

    return volume


def molecular_diffusion(
    species: list[SpeciesFormula],
    number_density: u.Quantity,
    temperature: u.Quantity,
    pressure: u.Quantity,
) -> u.Quantity:
    """Compute the molecular diffusion term for a species using the
    Fuller diffusion model.


    Args:
        species: The species to compute the molecular diffusion term.
        number_density: The number density of the atmosphere.
        temperature: The temperature of the species.
        pressure: The pressure of the species.

    Returns:
        The molecular diffusion term along atmosphere.

    """
    from .utils import n_largest_index

    y = (number_density / np.sum(number_density, axis=0)).decompose().value
    sigma = np.array([s.diffusion_volume for s in species])
    mole_masses = np.array([s.monoisotopic_mass for s in species])

    index_1, index_2 = n_largest_index(y, 2, axis=0)

    mass_over_one = 1 / np.maximum(mole_masses, 1.0)

    mass_ab_one = 2.0 / (mass_over_one[:, None] + mass_over_one[None, index_1])
    mass_ab_two = 2.0 / (mass_over_one[:, None] + mass_over_one[None, index_2])

    pressure_bar = pressure.to(u.bar).value
    temperature = temperature.to(u.K).value
    diff_1 = (0.00143 * temperature[None, :] ** 1.75) / (
        pressure_bar[None,] * np.sqrt(mass_ab_one) * (sigma[:, None] ** (1 / 3) + sigma[None, index_1] ** (1 / 3)) ** 2
    )

    diff_2 = (0.00143 * temperature[None, :] ** 1.75) / (
        pressure_bar[None,] * np.sqrt(mass_ab_two) * (sigma[:, None] ** (1 / 3) + sigma[None, index_2] ** (1 / 3)) ** 2
    )

    layer_idx = np.arange(number_density.shape[1], dtype=np.int64)

    y_diff_1 = y[index_1, layer_idx]
    y_diff_2 = y[index_2, layer_idx]

    diff_mol = 1.0 / (y_diff_1[None, :] / diff_1 + y_diff_2[None, :] / diff_2)
    diff_mol[index_2, layer_idx] = diff_1[index_2, layer_idx]
    diff_mol[index_1, layer_idx] = 0.0

    return diff_mol << u.cm**2 / u.s


def diffusion_matrix(species: list[SpeciesFormula], temperature: u.Quantity, pressure: u.Quantity) -> u.Quantity:
    r"""Compute the diffusion matrix using the Fuller equation."""
    sigmas = np.array([s.diffusion_volume for s in species])
    masses = np.array([s.monoisotopic_mass for s in species])

    # 1 / M_AB, where M_AB = 2 / (1/M_A + 1/M_B) is the mean mass the 0.00143 constant assumes
    mass_matrix = 0.5 * (1 / masses[:, None] + 1 / masses[None, :])
    cbrt_sigmas = np.cbrt(sigmas)
    sigma_matrix = (cbrt_sigmas[:, None] + cbrt_sigmas[None, :]) ** 2

    pressure_bar = pressure.to(u.bar).value
    temperature_K = temperature.to(u.K).value
    # Fuller equation with correct constant and unit-aware broadcasting
    diffusion_matrix = (0.00143 * (temperature_K**1.75) * np.sqrt(mass_matrix[..., None])) / (
        pressure_bar * sigma_matrix[..., None]
    )

    return diffusion_matrix << u.cm**2 / u.s


def molecular_diffusion_fuller(
    species: list[SpeciesFormula],
    number_density: u.Quantity,
    temperature: u.Quantity,
    pressure: u.Quantity,
) -> u.Quantity:
    r"""Compute effective diffusivity using Blanc's law."""
    diff_matrix = diffusion_matrix(species, temperature, pressure)
    species_index = np.arange(len(species))

    # Compute mole fractions (ensure unitless)
    y = number_density / np.sum(number_density, axis=0)  # Unitless

    # Compute y[B]/D_AB for all pairs (A, B)
    y_over_d = y[:, None, :] / diff_matrix  # Shape: (A, B, ...)

    # Exclude B=A terms
    y_over_d[species_index, species_index, :] = 0.0

    # Sum over B (axis=1) for each A
    sum_species = np.sum(y_over_d, axis=0)

    # Blanc's law: D_eff,A = 1 / sum(y[B]/D_AB)
    effective_diffusion = (1) / sum_species

    return effective_diffusion.to(u.cm**2 / u.s)


def molecular_diffusion_II(
    species: list[SpeciesFormula],
    number_density: u.Quantity,
    temperature: u.Quantity,
    pressure: u.Quantity,
) -> u.Quantity:
    """Compute the molecular diffusion term for a species."""

    y = (number_density / np.sum(number_density, axis=0)).decompose().value
    sigma = np.array([diffusion_volume(s) for s in species])  # Use your diffusion_volume function
    mole_masses = np.array([s.monoisotopic_mass for s in species])

    pressure_bar = pressure.to(u.bar).value
    temperature_K = temperature.to(u.K).value

    # Pre-calculate binary diffusion coefficients for all pairs
    n_species = len(species)
    n_layers = number_density.shape[1]
    D = np.zeros((n_species, n_species, n_layers))

    for i in range(n_species):
        for j in range(n_species):
            if i != j:
                mass_ij = 2.0 / (1 / mole_masses[i] + 1 / mole_masses[j])
                sigma_ij = (sigma[i] ** (1 / 3) + sigma[j] ** (1 / 3)) ** 2
                D[i, j, :] = (0.00143 * temperature_K**1.75) / (pressure_bar * np.sqrt(mass_ij) * sigma_ij)

    # Apply Blanc's law for mixture diffusion coefficients
    D_mix = np.zeros((n_species, n_layers))
    for i in range(n_species):
        # For each species i, sum over all other species j != i
        sum_term = 0.0
        for j in range(n_species):
            if j != i:
                sum_term += y[j, :] / D[i, j, :]

        if np.any(sum_term == 0):
            # Handle case where species i is the only one present
            D_mix[i, sum_term == 0] = 0.0
        D_mix[i, :] = (1 - y[i, :]) / np.where(sum_term != 0, sum_term, np.inf)

    return D_mix << (u.cm**2 / u.s)
