"""Plot the sulfur molecules from a saved solution.

freckll wasp39b.yml -o wasp39b.h5    (in the planets folder)
python plot_sulfur.py ../planets/wasp39b.h5
"""

import sys

import matplotlib.pyplot as plt
from astropy import units as u

from freckll.io.output import read_h5py_solution

solution = read_h5py_solution(sys.argv[1])
species = [str(s) for s in solution["species"]]
pressure = solution["pressure"].to(u.bar)

figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
for color, name in enumerate(("H2S", "SO2", "SO", "S2", "S")):
    index = species.index(name)
    axis.loglog(solution["vmr"][-1][index], pressure, color=f"C{color}", label=name)
    axis.loglog(solution["initial_vmr"][index], pressure, "--", color=f"C{color}", alpha=0.5)
axis.set(title="Dashed: equilibrium", xlabel="Volume mixing ratio", ylabel="Pressure (bar)", xlim=(1e-14, 1e-2))
axis.invert_yaxis()
axis.legend()
figure.savefig("sulfur.png", dpi=150)
