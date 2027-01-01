# Examples

| Folder    | What is in it                                                                    |
| --------- | -------------------------------------------------------------------------------- |
| `planets` | Input files for five planets, from a cool sub-Neptune to an ultra-hot Jupiter    |
| `python`  | Scripts that compare networks and explore mixing, composition and stellar flares |
| `taurex`  | Spectra and a retrieval with TauREx                                              |
| `inputs`  | The HD 209458 b files used in the command line quickstart                        |

Run an input file from its own folder:

```bash
cd planets
freckll wasp39b.yml -o wasp39b.h5 --plot --plot-prefix wasp39b
```

The scripts save their figure in the current folder:

```bash
python python/vertical_mixing.py
```

The documentation [explains each example](https://ahmed-f-alrefaie.github.io/FRECKLL/examples/).
