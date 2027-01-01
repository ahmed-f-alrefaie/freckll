import importlib.resources
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

pytest.importorskip("taurex")

DATA = Path(__file__).parent / "data" / "hd209458_reduced"


def test_taurex3_detect():
    """Tests taurex3 to see if it runs."""
    from taurex.parameter.classfactory import ClassFactory

    from freckll.taurex import FreckllChemistryFile, FreckllChemistryInput

    cf = ClassFactory()

    assert FreckllChemistryInput in cf.chemistryKlasses
    assert FreckllChemistryFile in cf.chemistryKlasses


def test_taurex3_full():
    """Tests taurex3 to see if it runs."""
    from taurex.planet import Planet
    from taurex.stellar import BlackbodyStar

    from freckll.taurex import FreckllChemistryInput

    star = BlackbodyStar(temperature=5778, radius=1)
    planet = Planet(planet_mass=1, planet_radius=1)

    temperature = np.linspace(3000, 1000, 100)
    pressure = np.logspace(6, -2, 100)

    tau = FreckllChemistryInput()
    tau.set_star_planet(star, planet)
    tau.initialize_chemistry(temperature_profile=temperature, pressure_profile=pressure)
    assert tau.photochemistry is not None
    assert tau.mixProfile.shape[-1] == pressure.shape[-1]
    assert tau.muProfile.shape[-1] == pressure.shape[-1]


def test_taurex3_reduced():
    """Tests taurex3 to see if it runs."""
    from taurex.planet import Planet
    from taurex.stellar import BlackbodyStar

    from freckll.taurex import FreckllChemistryInput

    star = BlackbodyStar(temperature=5778, radius=1)
    planet = Planet(planet_mass=1, planet_radius=1)

    temperature = np.linspace(3000, 1000, 100)
    pressure = np.logspace(6, -2, 100)

    tau = FreckllChemistryInput(network="venot-methanol-2020-reduced", max_solve_time_hour=0.5)
    assert tau.photochemistry is None
    assert tau.solver_args["max_solve_time"].to_value("min") == 30
    tau.set_star_planet(star, planet)
    tau.initialize_chemistry(temperature_profile=temperature, pressure_profile=pressure)

    assert tau.mixProfile.shape[-1] == pressure.shape[-1]
    assert tau.muProfile.shape[-1] == pressure.shape[-1]


def test_taurex3_c_ratio():
    """Tests taurex3 to see if it runs."""
    from freckll.taurex import FreckllChemistryInput

    tau = FreckllChemistryInput()
    assert "C_O_ratio" in tau.fitting_parameters()


T_GRID = np.linspace(3000, 1000, 30)
P_GRID = np.logspace(6, -1, 30)


def _run(chemistry, pressure=P_GRID):
    """Set up everything as TauREx does, but integrate only briefly."""
    from taurex.planet import Planet
    from taurex.stellar import BlackbodyStar

    chemistry.solver_args["t_span"] = (0.0, 1e-3)
    chemistry.set_star_planet(BlackbodyStar(temperature=5778, radius=1), Planet(planet_mass=1, planet_radius=1))
    chemistry.initialize_chemistry(temperature_profile=T_GRID, pressure_profile=pressure)
    np.testing.assert_allclose(chemistry.mixProfile.sum(axis=0), 1.0)
    return chemistry


def test_base_defaults():
    from freckll.taurex import BaseFreckllChemistry

    chemistry = _run(BaseFreckllChemistry())
    # The default network has no sulphur species
    assert set(chemistry._elements) == {"H", "He", "C", "N", "O"}


def test_star_from_taurex_matches_solar_spectrum():
    """The TauREx star must give a photon flux close to the measured one in the visible."""
    from freckll.io.loader import default_stellar_spectra_loader
    from freckll.taurex import FreckllChemistryInput

    chemistry = _run(FreckllChemistryInput(network="venot-methanol-2020", star_method="from-taurex"))
    spectra = chemistry.photochemistry.spectra
    unit = u.photon / u.cm**2 / u.s / u.nm
    flux = chemistry.photochemistry.incident_flux.to(unit, equivalencies=u.spectral_density(spectra.wavelength))

    sun = default_stellar_spectra_loader("sun")
    for wavelength in (500, 600, 800):
        value = np.interp(wavelength, spectra.wavelength.to_value("nm"), flux.value)
        expected = np.interp(wavelength, sun.wavelength.value, sun.incident_flux(1 * u.AU).value)
        np.testing.assert_allclose(value, expected, rtol=0.15)


def test_star_from_file_matches_builtin():
    from freckll.io.dispatcher import dispatch_star
    from freckll.taurex import build_star_config

    path = importlib.resources.files("freckll.data") / "Stars" / "stellarflux_sun.dat"
    from_file = dispatch_star(build_star_config("from-file", str(path))).spectra
    builtin = dispatch_star(build_star_config("from-star", "sun")).spectra
    assert np.all(from_file.flux == builtin.flux)
    assert np.all(from_file.wavelength == builtin.wavelength)


def test_unknown_star_and_solver_raise():
    from freckll.taurex import FreckllChemistryInput, build_star_config

    with pytest.raises(ValueError):
        build_star_config("from-nowhere")
    with pytest.raises(ValueError):
        FreckllChemistryInput(network="venot-methanol-2020-reduced", solve_method="nope")


@pytest.mark.parametrize("star_method", ["from-star", "from-taurex"])
def test_incident_angle(star_method):
    from freckll.taurex import FreckllChemistryInput

    chemistry = _run(FreckllChemistryInput(network="venot-methanol-2020", star_method=star_method, incident_angle=60))
    assert chemistry.photochemistry.incident_angle == 60 * u.deg


def test_solve_method_is_used():
    from freckll.solver import Vode
    from freckll.taurex import FreckllChemistryInput

    chemistry = _run(FreckllChemistryInput(network="venot-methanol-2020-reduced", solve_method="vode"))
    assert isinstance(chemistry.solver, Vode)


def test_file_from_parameter_file(monkeypatch):
    """A TauREx input file only gives the path, and its grid can go beyond that of the file."""
    from taurex.parameter.factory import create_chemistry

    monkeypatch.chdir(DATA)
    chemistry = _run(
        create_chemistry({"chemistry_type": "freckll-file", "input_file": "input.yml"}), pressure=np.logspace(8, -4, 30)
    )
    kzz = chemistry._file_atmosphere.kzz
    assert chemistry.kzz_arr.shape == P_GRID.shape
    assert chemistry.kzz_arr[0] == kzz[0]
    assert chemistry.kzz_arr[-1] == kzz[-1]


def test_objects_from_file_match_native_run(monkeypatch):
    """A TauREx model built from an input file gives the same chemistry as FRECKLL itself."""
    from taurex.model import TransmissionModel

    from freckll.io.dispatcher import load_freckll_input
    from freckll.taurex import create_taurex_objects_from_file

    monkeypatch.chdir(DATA)
    chemistry, planet, temperature, pressure = create_taurex_objects_from_file("input.yml")
    chemistry.solver_args["t_span"] = (0.0, 1e3)
    model = TransmissionModel(
        planet=planet, temperature_profile=temperature, pressure_profile=pressure, chemistry=chemistry
    )
    model.build()
    model.initialize_profiles()

    solver, kwargs = load_freckll_input("input.yml")
    native = solver.solve(**{**kwargs, "t_span": (0.0, 1e3)})["vmr"][-1]
    np.testing.assert_allclose(chemistry.mixProfile, native, rtol=1e-2, atol=1e-12)


def test_taurex3_sulfur_network():
    """The sulfur network gets its photolysis and solar sulfur without further settings."""
    from freckll.taurex import FreckllChemistryInput

    tau = FreckllChemistryInput(network="veillet-2026")
    assert len(tau.photochemistry.photo_reaction_calls) == 83
    assert dict(zip(tau._elements, tau._abundances))["S"] == 7.14
