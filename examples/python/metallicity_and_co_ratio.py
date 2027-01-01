"""Map how the metallicity and the C/O ratio change the composition at 10 mbar, where spectra are sensitive."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u

from freckll.io.loader import ace_equil_chemistry_loader, default_network_loader, tp_profile_loader
from freckll.solver import Rosenbrock

SPECIES = ["H2O", "CH4", "CO2", "HCN"]
METALLICITIES = [1, 3, 10, 30, 100]
CO_RATIOS = [0.25, 0.5, 0.75, 0.9, 1.1, 1.5]

network = default_network_loader("venot-methanol-2020-reduced")
pressure, temperature = tp_profile_loader(
    filename=Path(__file__).parent.parent / "planets" / "wasp39b.csv",
    pressure_column=0,
    temperature_column=1,
    pressure_unit=u.bar,
    temperature_unit=u.K,
)
solver = Rosenbrock(network)
solver.set_system_parameters(
    temperature=temperature,
    pressure=pressure,
    kzz=np.full(pressure.shape, 1e9) * u.cm**2 / u.s,
    planet_mass=0.281 * u.M_jup,
    planet_radius=1.279 * u.R_jup,
)
layer = np.argmin(np.abs(pressure - 10 * u.mbar))

result = np.empty((len(SPECIES), len(METALLICITIES), len(CO_RATIOS)))
for i, metallicity in enumerate(METALLICITIES):
    for j, co_ratio in enumerate(CO_RATIOS):
        # Keep oxygen at its value for the metallicity, and change carbon
        oxygen = 8.73 + np.log10(metallicity)
        equilibrium = ace_equil_chemistry_loader(
            species=network.species,
            temperature=temperature,
            pressure=pressure,
            elements=["H", "He", "C", "N", "O"],
            abundances=[12.0, 10.925, oxygen + np.log10(co_ratio), 7.86 + np.log10(metallicity), oxygen],
        )
        solution = solver.solve(equilibrium, t_span=(0.0, 1e10), enable_diffusion=True)
        if not solution["success"]:
            print(f"No steady state for metallicity {metallicity} and C/O {co_ratio}")
        result[:, i, j] = [solution["vmr"][-1][network.species.index(s), layer] for s in SPECIES]
    print(f"Metallicity {metallicity} done")

figure, axes = plt.subplots(1, len(SPECIES), figsize=(14, 3.5), sharey=True, layout="constrained")
for species, vmr, axis in zip(SPECIES, result, axes):
    image = axis.imshow(np.log10(vmr), origin="lower", aspect="auto", cmap="viridis")
    axis.set(title=species, xlabel="C/O", xticks=range(len(CO_RATIOS)), xticklabels=CO_RATIOS)
    axis.set_yticks(range(len(METALLICITIES)), METALLICITIES)
    figure.colorbar(image, ax=axis, label="log$_{10}$ mixing ratio")
axes[0].set_ylabel("Metallicity (times solar)")
figure.savefig("metallicity_and_co_ratio.png", dpi=150)
