# TauREx

FRECKLL is a plugin for [TauREx](https://taurex.space) 3.3 and above, which calculates spectra of exoplanets and fits them to observations. TauREx finds the plugin by itself once both are installed:

```bash
pip install "freckll[recommended]" "taurex>=3.3"
```

You also need molecular opacities and collision-induced absorption files, which the TauREx documentation explains how to get. TauREx only includes the molecules that it has an opacity for, so check that you have the ones you care about.

The files on this page are in [`examples/taurex`](https://github.com/ahmed-f-alrefaie/FRECKLL/tree/master/examples/taurex).

## From a parameter file

Set `chemistry_type` to `freckll`:

```ini
[Chemistry]
chemistry_type = freckll
network = veillet-2026
star_method = from-star
star_arg = wasp39
kzz = 1e9
metallicity = 10
enable_diffusion = True
```

`wasp39b.par` is a complete file. Set the two paths at its top, then run:

```bash
taurex -i wasp39b.par -o wasp39b_spectrum.h5
```

The main options are:

| Option                          | Meaning                                                                 | Default          |
| ------------------------------- | ----------------------------------------------------------------------- | ---------------- |
| `network`                       | One of the [built-in networks](cli/inputfile.md#network)                | `veillet-2024`   |
| `photochemistry`                | `auto` uses the photochemistry of the network, if it has any            | `auto`           |
| `star_method`, `star_arg`       | Where the stellar spectrum for the photochemistry comes from, see below | `rescale`, `sun` |
| `kzz`                           | Vertical mixing in cm²/s                                                | `1e10`           |
| `metallicity`                   | Compared to solar                                                       | `1`              |
| `C_ratio`, `N_ratio`, `S_ratio` | Ratio of the element to oxygen                                          | Solar            |
| `enable_diffusion`              | Include molecular diffusion                                             | `False`          |
| `max_solve_time_hour`           | Longest time to solve for                                               | `1`              |

The choices for `star_method` are:

- `from-star`: the built-in star named in `star_arg`.
- `rescale`: the built-in star named in `star_arg`, scaled to the temperature and radius of the TauREx star.
- `from-file`: the file named in `star_arg`.
- `from-taurex`: the spectrum of the TauREx star. Be careful with a blackbody, as real stars can emit much more ultraviolet light.

The temperature, pressure and planet come from TauREx.

## From a FRECKLL input file

Use `freckll-file` to take the chemistry settings from a [FRECKLL input file](cli/inputfile.md):

```ini
[Chemistry]
chemistry_type = freckll-file
input_file = wasp12b.yml
```

This takes $K_{zz}$ from the file but the temperature, pressure and planet from TauREx. In Python, `create_taurex_objects_from_file` makes all of them from the file:

```python
from freckll.taurex import create_taurex_objects_from_file

chemistry, planet, temperature, pressure = create_taurex_objects_from_file("wasp12b.yml")
```

`from_freckll_input.py` uses this for an emission spectrum of WASP-12 b with more carbon than oxygen, in about 15 seconds:

```bash
python from_freckll_input.py --opacities path/to/opacities --cia path/to/cia
```

![Emission spectrum of WASP-12 b](examples/emission_spectrum.png)

## From Python

`FreckllChemistryInput` takes the same options as the parameter file:

```python
from freckll.taurex import FreckllChemistryInput

chemistry = FreckllChemistryInput(
    network="venot-methanol-2020",
    star_method="from-star",
    star_arg="hd189733",
    kzz=1e7,
    enable_diffusion=True,
)
```

Use it as the `chemistry` of any TauREx model. Set the opacity path before you create it, as it then looks up which molecules have opacities.

`transmission_spectrum.py` compares weak and strong mixing in HD 189733 b, in about 40 seconds:

```bash
python transmission_spectrum.py --opacities path/to/opacities --cia path/to/cia
```

![Transmission spectrum of HD 189733 b](examples/transmission_spectrum.png)

Strong mixing brings up CH4 from the deep atmosphere, which adds its bands at 3.3 and 7.7 µm. This spectrum has opacities for H2O, CO, CO2 and CH4 only, so NH3 is missing from it.

## Retrievals

These parameters can be fitted:

| Parameter                             | Meaning                                                        |
| ------------------------------------- | -------------------------------------------------------------- |
| `metallicity`                         | Metallicity compared to solar                                  |
| `Kzz`                                 | Vertical mixing in cm²/s, when it is the same at all pressures |
| `C_O_ratio`, `N_O_ratio`, `S_O_ratio` | Ratio of the element to oxygen                                 |

`retrieval.par` fits some of them, together with the temperature and radius, to a simulated observation:

```bash
taurex -i retrieval.par -R -o retrieval.h5
```

Every spectrum needs its own chemistry. In this example that takes about 3 seconds, and a retrieval needs thousands of spectra, so expect it to run for hours. To keep this short, use the reduced network and few layers. The other networks take 10 seconds or more for every spectrum.
