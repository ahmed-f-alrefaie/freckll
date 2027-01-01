"""Show how vertical mixing keeps abundances from deep layers, where reactions are fast enough.

The reduced network solves in seconds, which makes it a good choice to explore many atmospheres.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u

from freckll.io.loader import ace_equil_chemistry_loader, default_network_loader, tp_profile_loader
from freckll.solver import Rosenbrock

SPECIES = ["CH4", "NH3", "CO", "HCN"]

network = default_network_loader("venot-methanol-2020-reduced")
pressure, temperature = tp_profile_loader(
    filename=Path(__file__).parent.parent / "planets" / "hd189733b.csv",
    pressure_column=0,
    temperature_column=1,
    pressure_unit=u.bar,
    temperature_unit=u.K,
)
equilibrium = ace_equil_chemistry_loader(
    species=network.species,
    temperature=temperature,
    pressure=pressure,
    elements=["H", "He", "C", "N", "O"],
    abundances=[12.0, 10.925, 8.39, 7.86, 8.73],
)

solver = Rosenbrock(network)
figure, axes = plt.subplots(1, len(SPECIES), figsize=(14, 4), sharey=True, layout="constrained")
for species, axis in zip(SPECIES, axes):
    axis.loglog(equilibrium[network.species.index(species)], pressure, "k--", label="Equilibrium")
    axis.set(title=species, xlabel="Volume mixing ratio")

for kzz in (1e6, 1e8, 1e10, 1e12):
    solver.set_system_parameters(
        temperature=temperature,
        pressure=pressure,
        kzz=np.full(pressure.shape, kzz) * u.cm**2 / u.s,
        planet_mass=1.13 * u.M_jup,
        planet_radius=1.13 * u.R_jup,
    )
    solution = solver.solve(equilibrium, t_span=(0.0, 1e12), enable_diffusion=True)
    print(f"Kzz = {kzz:.0e} cm2/s, steady state: {solution['success']}")

    for species, axis in zip(SPECIES, axes):
        axis.loglog(
            solution["vmr"][-1][network.species.index(species)], pressure, label=f"$K_{{zz}}$ = {kzz:.0e} cm$^2$/s"
        )

axes[0].set_ylabel("Pressure (bar)")
axes[0].invert_yaxis()
axes[0].legend(fontsize="small")
figure.savefig("vertical_mixing.png", dpi=150)
