"""Solve the same hot Jupiter with every built-in network.

The deep atmosphere agrees well. The differences higher up show how much the results depend on the network.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from astropy import units as u

from freckll.io.dispatcher import dispatch_input
from freckll.io.yaml import load_yaml_from_file

PLANETS = Path(__file__).parent.parent / "planets"
NETWORKS = ["venot-methanol-2020-reduced", "venot-methanol-2020", "veillet-2024", "veillet-2026"]
SPECIES = ["CH4", "NH3", "HCN", "CO2"]

figure, axes = plt.subplots(1, len(SPECIES), figsize=(14, 4), sharey=True, layout="constrained")

for network in NETWORKS:
    settings = load_yaml_from_file(PLANETS / "hd189733b.yml")
    for profile in ("tp_profile", "kzz"):
        settings["atmosphere"][profile]["filename"] = PLANETS / "hd189733b.csv"

    settings["network"] = network
    settings["photochemistry"] = f"{network}-photo"
    if network == "venot-methanol-2020-reduced":
        del settings["photochemistry"]  # It has no photochemistry
    if network == "veillet-2024":
        settings["thermochemistry"]["abundances"][-1] = 3.21  # It has no reactions for sulfur

    solver, arguments = dispatch_input(settings)
    solution = solver.solve(**arguments)
    print(f"{network}: {len(solution['species'])} species, steady state: {solution['success']}")

    for species, axis in zip(SPECIES, axes):
        vmr = solution["vmr"][-1][solution["species"].index(species)]
        axis.loglog(vmr, solution["pressure"].to(u.bar), label=network)
        axis.set(title=species, xlabel="Volume mixing ratio", xlim=(1e-14, 1e-2))

axes[0].set_ylabel("Pressure (bar)")
axes[0].invert_yaxis()
axes[0].legend(fontsize="small")
figure.savefig("compare_networks.png", dpi=150)
