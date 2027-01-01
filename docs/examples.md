# Examples

All examples are in the [`examples`](https://github.com/ahmed-f-alrefaie/FRECKLL/tree/master/examples) folder of the repository. They need the `recommended` extras:

```bash
pip install "freckll[recommended]"
```

The times below are for one core of a laptop.

## Planets

The input files in `examples/planets` cover a range of planets and networks. Each solves to steady state.

| File            | Planet            | Network               | Composition             | Time |
| --------------- | ----------------- | --------------------- | ----------------------- | ---- |
| `gj1214b.yml`   | Cool sub-Neptune  | `veillet-2024`        | 100 times solar         | 50 s |
| `gj436b.yml`    | Warm Neptune      | `veillet-2024`        | 10 times solar          | 50 s |
| `wasp39b.yml`   | Hot Saturn        | `veillet-2026`        | 10 times solar          | 90 s |
| `hd189733b.yml` | Hot Jupiter       | `veillet-2026`        | Solar                   | 90 s |
| `wasp12b.yml`   | Ultra-hot Jupiter | `venot-methanol-2020` | More carbon than oxygen | 10 s |

Run them from their own folder, as they refer to their profile by name:

```bash
cd examples/planets
freckll wasp39b.yml -o wasp39b.h5 --plot --plot-prefix wasp39b
```

In WASP-39 b, photochemistry turns H2S into SO2, which is why this planet needs the `veillet-2026` network. SO2 reaches about 5 × 10⁻⁶ around 0.03 mbar, more than 10,000 times its equilibrium abundance:

![Sulfur molecules in WASP-39 b](examples/sulfur.png)

`python/plot_sulfur.py` makes this figure from the saved `wasp39b.h5`.

To make an input file for another planet, start from the closest one and change `planet`, `star`, `thermochemistry` and the profile. `gj1214b.yml` shows what to do when there is no built-in spectrum of the star.

!!! warning
The temperature profiles come from a simple analytic model ([Guillot 2010](https://doi.org/10.1051/0004-6361/200913396)) in `make_profiles.py`, and $K_{zz}$ is a rough estimate. Use your own profiles for research. The networks are made for temperatures up to 2500 K, and the deep atmosphere of WASP-12 b is hotter.

## Comparing networks

`python/compare_networks.py` solves HD 189733 b with every built-in network, in about 3 minutes.

![Abundances with each network](examples/compare_networks.png)

Use this to choose a network:

- `venot-methanol-2020-reduced` solves in seconds and agrees with the others for CH4 and NH3 below the 1 mbar level. It has no photochemistry, so it does not apply higher up.
- `venot-methanol-2020` and `veillet-2024` have photochemistry, but no sulfur chemistry.
- `veillet-2026` adds sulfur. This also affects other molecules: CH4 is destroyed deeper in the atmosphere.

## Vertical mixing

`python/vertical_mixing.py` changes $K_{zz}$ with the reduced network, in about 30 seconds.

![Abundances for different mixing](examples/vertical_mixing.png)

Deep in the atmosphere, reactions are fast and the abundances follow equilibrium. Higher up mixing is faster than the reactions, so the abundances stay as they were in the deeper layer. Stronger mixing moves this point deeper.

## Metallicity and C/O ratio

`python/metallicity_and_co_ratio.py` solves a grid of 30 atmospheres for WASP-39 b with the reduced network, in about 2 minutes.

![Abundances for different metallicities and C/O ratios](examples/metallicity_and_co_ratio.png)

When there is more carbon than oxygen, CO takes up most of the oxygen. H2O and CO2 then drop, while CH4 and HCN increase.

## Stellar flare

`python/stellar_flare.py` makes the ultraviolet light of HD 189733 100 times stronger and follows the planet for about 3 hours, in about a minute.

![Abundances after a flare](examples/stellar_flare.png)

This example needs the evolution in time and not only the steady state. Two settings matter for that:

- `rtol=0.05` instead of the usual `0.5`, so that the steps in time are accurate.
- `df_criteria=0` and `dfdt_criteria=0`, so that the solver does not stop early. In an input file these are `dn_crit` and `dndt_crit`.

## Spectra

See [TauREx](taurex.md) for transmission and emission spectra and retrievals.
