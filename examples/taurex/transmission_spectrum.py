"""Transmission spectrum of HD 189733 b with FRECKLL chemistry, for weak and strong vertical mixing.

    python transmission_spectrum.py --opacities path/to/opacities --cia path/to/cia

TauREx only includes the molecules that have a file in the opacity folder.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from taurex.binning import FluxBinner
from taurex.cache import CIACache, OpacityCache
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.model import TransmissionModel
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Guillot2010

from freckll.taurex import FreckllChemistryInput

parser = argparse.ArgumentParser()
parser.add_argument("--opacities", required=True, help="Folder with molecular opacities")
parser.add_argument("--cia", required=True, help="Folder with collision-induced absorption")
options = parser.parse_args()

# Do this first, as the chemistry looks up which molecules have opacities when it is created
OpacityCache().set_opacity_path(options.opacities)
CIACache().set_cia_path(options.cia)

chemistry = FreckllChemistryInput(
    network="venot-methanol-2020",
    photochemistry="auto",  # Uses the photochemistry of the network
    star_method="from-star",
    star_arg="hd189733",
    kzz=1e7,
    enable_diffusion=True,
)
model = TransmissionModel(
    planet=Planet(planet_mass=1.13, planet_radius=1.13, planet_distance=0.03126),
    star=BlackbodyStar(temperature=5052, radius=0.75),
    temperature_profile=Guillot2010(T_irr=1200, kappa_irr=1e-3, kappa_v1=4e-4, kappa_v2=4e-4, alpha=0.5, T_int=200),
    chemistry=chemistry,
    atm_min_pressure=1e-1,
    atm_max_pressure=1e7,
    nlayers=100,
)
model.add_contribution(AbsorptionContribution())
model.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
model.add_contribution(RayleighContribution())
model.build()

binner = FluxBinner(wngrid=np.sort(1e4 / np.geomspace(0.6, 12, 300)))

figure, (profiles, spectrum) = plt.subplots(1, 2, figsize=(13, 4.5), width_ratios=(1, 2), layout="constrained")
for kzz, style in ((1e7, "--"), (1e11, "-")):
    model["Kzz"] = kzz  # All fitting parameters can be set like this
    wavenumber, depth, _, _ = binner.bin_model(model.model())

    spectrum.plot(1e4 / wavenumber, depth * 100, style, color="k", label=f"$K_{{zz}}$ = {kzz:.0e} cm$^2$/s")
    for color, gas in enumerate(("H2O", "CO", "CH4", "NH3")):
        vmr = chemistry.get_gas_mix_profile(gas)
        profiles.loglog(vmr, model.pressureProfile / 1e5, style, color=f"C{color}", label=gas if style == "-" else None)

profiles.set(xlabel="Volume mixing ratio", ylabel="Pressure (bar)", xlim=(1e-12, 1e-2))
profiles.invert_yaxis()
profiles.legend()
spectrum.set(xlabel="Wavelength (µm)", ylabel="Transit depth (%)", xscale="log")
spectrum.set_xticks([0.6, 1, 2, 3, 5, 8, 12], [0.6, 1, 2, 3, 5, 8, 12])
spectrum.minorticks_off()
spectrum.legend()
figure.savefig("transmission_spectrum.png", dpi=150)
