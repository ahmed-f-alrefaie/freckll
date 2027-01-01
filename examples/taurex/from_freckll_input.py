"""Emission spectrum of a planet that is described in a FRECKLL input file.

    python from_freckll_input.py --opacities path/to/opacities --cia path/to/cia

The planet, temperature, pressure, Kzz and all chemistry settings come from the file. Only the star
has to be given again, as the file has its spectrum but not its size.
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from taurex.binning import FluxBinner
from taurex.cache import CIACache, OpacityCache
from taurex.contributions import AbsorptionContribution, CIAContribution
from taurex.model import EmissionModel
from taurex.stellar import BlackbodyStar

from freckll.taurex import create_taurex_objects_from_file

parser = argparse.ArgumentParser()
parser.add_argument("--opacities", required=True, help="Folder with molecular opacities")
parser.add_argument("--cia", required=True, help="Folder with collision-induced absorption")
options = parser.parse_args()

OpacityCache().set_opacity_path(options.opacities)
CIACache().set_cia_path(options.cia)

# The input file refers to its profile relative to its own folder
output = Path.cwd() / "emission_spectrum.png"
os.chdir(Path(__file__).parent.parent / "planets")
chemistry, planet, temperature, pressure = create_taurex_objects_from_file("wasp12b.yml")

model = EmissionModel(
    planet=planet,
    star=BlackbodyStar(temperature=6265, radius=1.69),
    temperature_profile=temperature,
    pressure_profile=pressure,
    chemistry=chemistry,
)
model.add_contribution(AbsorptionContribution())
model.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
model.build()

binner = FluxBinner(wngrid=np.sort(1e4 / np.geomspace(1, 12, 250)))
wavenumber, flux_ratio, _, _ = binner.bin_model(model.model())

figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
axis.plot(1e4 / wavenumber, flux_ratio * 1e6)
axis.set(title="WASP-12 b with C/O = 1.2", xlabel="Wavelength (µm)", ylabel="Planet flux / star flux (ppm)")
figure.savefig(output, dpi=150)
