"""The Python side of the "Try FRECKLL" page, which runs in the browser with Pyodide.

Pyodide has no numba, so this replaces the functions that need it by NumPy versions with the same results.
"""

import json
import sys
import types
from functools import cache

import numpy as np
from astropy import constants as const
from astropy import units as u

try:
    import numba  # noqa: F401
except ImportError:
    HAS_NUMBA = False
    sys.modules["numba"] = types.ModuleType("numba")
    sys.modules["numba"].njit = lambda *args, **kwargs: lambda function: function
else:
    HAS_NUMBA = True

from freckll import distill, ode
from freckll.constants import ATM_BAR
from freckll.io.loader import default_network_loader, default_photonetwork_loader, default_stellar_spectra_loader
from freckll.reactions.common import compile_thermodynamic_properties
from freckll.solver import Rosenbrock, linear, rosenbrock

SPECIES = ["H2O", "CH4", "CO", "NH3", "CO2", "HCN", "N2", "H"]

# In seconds. Cool planets hardly change in the first tiny steps, which looks like a steady state
EARLIEST_STEADY_STATE = 1e4
# About 3,000 years. Much longer runs of hot planets build up rounding errors
END_TIME = 1e11

# Mass, radius, distance and star. GJ 1214 has no spectrum in FRECKLL, so it uses that of a similar star
PLANETS = {
    "gj1214b": (0.02646, 0.24382, 0.01505, "gj436"),
    "gj436b": (0.07, 0.372, 0.0291, "gj436"),
    "wasp39b": (0.281, 1.279, 0.04828, "wasp39"),
    "hd189733b": (1.13, 1.13, 0.03126, "hd189733"),
    "hd209458b": (0.73, 1.39, 0.04707, "hd209458"),
}


def distill_array(array):
    """Replaces the distill_jit functions."""
    for i in range(1, len(array)):
        x = array[i] + array[i - 1]
        z = x - array[i]
        array[i - 1] = (array[i] - (x - z)) + (array[i - 1] - z)
        array[i] = x
    return array


def compensated_product(targets, sources, factors, values, num_targets):
    """Replaces the function in freckll.distill. Adds the first term of every target at once, then the second..."""
    counts = np.bincount(targets, minlength=num_targets)
    # With the longest sums first, those that still have terms are always at the start
    by_length = np.argsort(-counts, kind="stable")
    rank = np.empty(num_targets, dtype=int)
    rank[by_length] = np.arange(num_targets)

    order = np.argsort(targets, kind="stable")
    term = np.empty(len(targets), dtype=int)
    term[order] = np.arange(len(targets)) - np.repeat(np.cumsum(counts) - counts, counts)
    order = np.lexsort((rank[targets], term))
    terms = factors[order, None] * values[sources[order]]

    total = np.zeros((num_targets, values.shape[1]))
    error = np.zeros_like(total)
    start = 0
    for size in np.bincount(term):
        x = terms[start : start + size]
        old = total[:size]
        new = old + x
        z = new - old
        error[:size] += (old - (new - z)) + (x - z)
        total[:size] = new
        start += size
    return (total + error)[rank]


def extract_layers(data, indices, indptr, scale, num_species):
    """Replaces the function in freckll.solver.linear."""
    size = len(indptr) - 1
    num_layers = size // num_species
    blocks = np.zeros((num_layers, num_species, num_species))
    before = np.zeros((num_layers, num_species))
    after = np.zeros((num_layers, num_species))
    blocks[:] = np.eye(num_species)

    layer, species = np.divmod(np.repeat(np.arange(size), np.diff(indptr)), num_species)
    row_layer, row_species = np.divmod(indices, num_species)
    values = -scale * data
    step = row_layer - layer

    inside = step == 0
    position = np.ravel_multi_index((layer[inside], row_species[inside], species[inside]), blocks.shape)
    blocks += np.bincount(position, values[inside], blocks.size).reshape(blocks.shape)
    for coupling, distance in ((before, 1), (after, -1)):
        chosen = (step == distance) & (row_species == species)
        np.add.at(coupling, (row_layer[chosen], species[chosen]), values[chosen])
    other = ~inside & (values != 0) & ((row_species != species) | (np.abs(step) != 1))
    return not other.any(), blocks, before, after


if not HAS_NUMBA:
    distill.distill_jit_1d = distill.distill_jit_2d = distill.distill_jit_3d = distill_array
    distill.compensated_product = ode.compensated_product = compensated_product
    linear._extract_layers = extract_layers


@cache
def load_solver(network_name, starlight):
    """Create the solver, with photochemistry if there is starlight."""
    network = default_network_loader(network_name)
    photochemistry = None
    if starlight:
        photochemistry = default_photonetwork_loader(f"{network_name}-photo", network.species)
    return Rosenbrock(network, photochemistry)


def temperature_profile(pressure, gravity, equilibrium):
    """Analytic temperature of an irradiated planet, from Guillot (2010), with 200 K of internal heat."""
    tau = (1e-2 * u.cm**2 / u.g * pressure / gravity).to_value(u.one)
    gamma, root3 = 0.4, np.sqrt(3)
    from_star = 2 / 3 + 1 / (gamma * root3) + (gamma / root3 - 1 / (gamma * root3)) * np.exp(-gamma * tau * root3)
    return (0.75 * 200**4 * (2 / 3 + tau) + 0.75 * equilibrium**4 * from_star) ** 0.25 * u.K


def equilibrium(network, temperature, pressure, metallicity, co_ratio):
    """Mixing ratios in chemical equilibrium, as ACE does not run in the browser.

    This minimises the Gibbs energy of every layer at once, with the method of Gordon and McBride (1994). The unknowns
    are the amounts of the species, but each step only solves for one multiplier per element and the total amount.

    The thermodynamic data is for 1 atm, as in FRECKLL's reverse reactions. ACE uses 1 bar, so it differs by a few percent
    for some species.
    """
    oxygen = metallicity * 10 ** (8.73 - 12)
    elements = {
        "H": 1,
        "He": 10 ** (10.925 - 12),
        "C": oxygen * co_ratio,
        "N": metallicity * 10 ** (7.86 - 12),
        "O": oxygen,
    }
    target = np.array(list(elements.values()))
    atoms = np.array([[spec.element_makeup.get(name, 0) for name in elements] for spec in network.species])
    enthalpy, entropy = np.moveaxis(
        compile_thermodynamic_properties(network.species, network.nasa_coeffs, temperature.to_value(u.K)), 1, 0
    )
    potential = (enthalpy - entropy + np.log(pressure.to_value(u.bar) / ATM_BAR)).T

    amount = np.full(potential.shape, np.log(target.sum() / len(atoms)))
    total = np.full(len(potential), np.log(target.sum()))
    matrix = np.zeros((len(potential), len(target) + 1, len(target) + 1))
    residual = np.zeros(matrix.shape[:2])
    for _ in range(1000):
        n = np.exp(amount)
        mu = potential + amount - total[:, None]
        inside = n @ atoms
        matrix[:, :-1, :-1] = np.einsum("ls,se,sf->lef", n, atoms, atoms)
        matrix[:, :-1, -1] = matrix[:, -1, :-1] = inside
        matrix[:, -1, -1] = n.sum(axis=1) - np.exp(total)
        residual[:, :-1] = target - inside + (n * mu) @ atoms
        residual[:, -1] = np.exp(total) - n.sum(axis=1) + (n * mu).sum(axis=1)

        multipliers = np.linalg.solve(matrix, residual[..., None])[..., 0]
        total_change = multipliers[:, -1]
        change = total_change[:, None] + multipliers[:, :-1] @ atoms.T - mu

        # Large steps are limited for species that matter, or may come to matter
        limited = np.where((amount - total[:, None] > -18) | (change > 0), np.abs(change), 0).max(axis=1)
        step = np.minimum(1, 2 / np.maximum(np.maximum(limited, 5 * np.abs(total_change)), 1e-300))
        amount += step[:, None] * change
        total += step * total_change
        if np.abs(change).max() < 1e-8:
            vmr = np.exp(amount - total[:, None]).T
            return np.maximum(vmr / vmr.sum(axis=0), 1e-50)
    raise RuntimeError("The chemical equilibrium was not found")  # noqa: TRY003


def run(settings, report, num_layers=40):
    """Solve an atmosphere and report every step.

    Args:
        settings: JSON with planet, temperature (K), kzz (cm2/s), metallicity, co_ratio and starlight.
        report: Called with JSON for the start, every step and the end.
        num_layers: The number of layers.
    """
    settings = json.loads(settings)
    mass, radius, distance, star = PLANETS[settings["planet"]]
    mass, radius = mass * u.M_jup, radius * u.R_jup
    starlight = settings["starlight"]

    solver = load_solver("venot-methanol-2020" if starlight else "venot-methanol-2020-reduced", starlight)
    species = solver.network.species
    if starlight:
        spectrum = default_stellar_spectra_loader(star)
        solver.photochemistry.set_spectra(spectrum, distance=distance * u.AU, incident_angle=45 * u.deg)

    pressure = np.logspace(2, -6, num_layers) * u.bar
    temperature = temperature_profile(pressure, const.G * mass / radius**2, settings["temperature"])
    solver.set_system_parameters(
        temperature=temperature,
        pressure=pressure,
        kzz=np.full(num_layers, settings["kzz"]) * u.cm**2 / u.s,
        planet_mass=mass,
        planet_radius=radius,
    )
    shown = [species.index(name) for name in SPECIES]

    def report_step(time, vmr):
        report(json.dumps({"type": "step", "time": float(time), "vmr": vmr[shown].tolist()}))

    start = equilibrium(solver.network, temperature, pressure, settings["metallicity"], settings["co_ratio"])
    report(
        json.dumps({
            "type": "start",
            "species": SPECIES,
            "pressure": pressure.value.tolist(),
            "temperature": temperature.value.tolist(),
        })
    )
    report_step(0, start)

    # The solver calls this after every step, which makes it a good place to follow it
    convergence_test = rosenbrock.convergence_test

    def follow(ys, times, *args, **kwargs):
        report_step(times[-1], ode.convert_y_to_fm(ys[-1], len(species), num_layers))
        return times[-1] > EARLIEST_STEADY_STATE and convergence_test(ys, times, *args, **kwargs)

    rosenbrock.convergence_test = follow
    try:
        solution = solver.solve(start, t_span=(0.0, END_TIME), enable_diffusion=True, dfdt_criteria=1e-6)
    finally:
        rosenbrock.convergence_test = convergence_test
    end = solution["times"][-1]
    report_step(end, solution["vmr"][-1])
    report(json.dumps({"type": "end", "success": bool(solution["success"]), "steady": bool(end < END_TIME)}))
