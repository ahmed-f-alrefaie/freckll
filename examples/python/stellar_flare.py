"""Follow the atmosphere for some hours after the star suddenly emits 100 times more ultraviolet light.

This starts from a steady state and then needs the evolution in time, so the second run uses a small
`rtol` and does not stop at a steady state.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u

from freckll.io.dispatcher import dispatch_input
from freckll.io.loader import default_stellar_spectra_loader
from freckll.io.yaml import load_yaml_from_file

PLANETS = Path(__file__).parent.parent / "planets"
SPECIES = ["H", "OH", "CH4", "NH3", "HCN"]

settings = load_yaml_from_file(PLANETS / "hd189733b.yml")
for profile in ("tp_profile", "kzz"):
    settings["atmosphere"][profile]["filename"] = PLANETS / "hd189733b.csv"
settings["network"] = "venot-methanol-2020"
settings["photochemistry"] = "venot-methanol-2020-photo"
settings["thermochemistry"] = {
    "format": "ace",
    "elements": ["H", "He", "C", "N", "O"],
    "abundances": [12.0, 10.925, 8.39, 7.86, 8.73],
}

solver, arguments = dispatch_input(settings)
quiet = solver.solve(**arguments)
print(f"Before the flare, steady state: {quiet['success']}")

star = default_stellar_spectra_loader("hd189733")
star.flux[star.wavelength < 200 * u.nm] *= 100
solver.photochemistry.set_spectra(star, distance=0.03126 * u.AU, incident_angle=45 * u.deg)
solver.set_system_parameters()  # Calculates the photochemistry again

flare = solver.solve(
    quiet["vmr"][-1], t_span=(0.0, 1e4), enable_diffusion=True, rtol=0.05, df_criteria=0, dfdt_criteria=0
)
print(f"Followed the flare for {flare['times'][-1]:.0f} s")

layer = np.argmin(np.abs(flare["pressure"] - 1e-5 * u.bar))
figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name in SPECIES:
    index = flare["species"].index(name)
    axis.loglog(flare["times"], flare["vmr"][:, index, layer] / quiet["vmr"][-1][index, layer], label=name)
axis.set(
    title="HD 189733 b at 10 µbar",
    xlabel="Time since the start of the flare (s)",
    ylabel="Abundance compared to before",
    xlim=(1e-2, 1e4),
)
axis.legend()
figure.savefig("stellar_flare.png", dpi=150)
