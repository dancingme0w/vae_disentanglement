# What regularization changes in a Gaussian ellipse VAE

Strong reconstruction and selective factor control are different outcomes. In the ordinary VAE, nonlinear probes can recover the factors from posterior samples with high accuracy, while a single latent walk changes several of them. Moderate regularization can organize the code into more selective directions. Stronger compression can remove actual image variation.

| Experiment | Ordinary VAE | Moderate regularization | Stronger bottleneck |
| --- | --- | --- | --- |
| Axis-aligned ellipses | Position and shape are highly readable, with useful information in the fifth fitted direction. | Extra TC can yield an orthogonally aligned code with a near-prior spare coordinate. Another seed encodes position and shape in a horseshoe. | Position survives while the decoder largely loses aspect-ratio variation. |
| Rotated ellipses | The full Gaussian code preserves the major-axis angle accurately, with information spread beyond its best native pair. | A two-coordinate swap transfers the angle with little center drift. | With both penalties high, the longer local axis stays readable and fine rotation within either shape branch is largely lost. |

The loss weights full posterior KL by $\beta$ and extra aggregate total correlation by $\gamma$. The former changes the information bottleneck as well as prior matching. The latter directly changes the cost of aggregate dependence. The experiments evaluate both readout from **posterior samples** and **decoder control** through walks and swaps.

## Read the results

The web report puts the formulation and results in independently scrollable columns. It includes the full derivation, figures, and interactive seed grid. [Open the report](index.html)

We define MIG-R by applying MIG after fitting an orthogonal alignment on a separate split. It is motivated by Gaussian codes that can attain the same optimum in rotated coordinates. Sampled probes and interventions assess what the code retains and how the decoder uses it. [Metric definition and references](FORMULATION.md#mig-mig-r-and-latent-walks)

- [Formulation](FORMULATION.md)
- [Results and figures](RESULTS.md)
- [Axis-aligned sweep data](data/axis-grid.csv)
- [Orientation scores](data/orientation.csv)

The axis-aligned sweep covers $\alpha\in\{0,10\}$, $\beta\in\{1,13.5,26,38.5,51\}$, and $\gamma\in\{0,12.5,25,37.5,50\}$ for seeds 0–2. The rotation study is Gaussian-only, fixes the local X radius, and evaluates elongated ellipses with major/minor radius ratio of at least 1.5.

## Reproduce the experiments

Run the commands from this directory. Training generates the synthetic images directly and requires no downloaded dataset. The published checkpoints were trained with PyTorch on Apple MPS. Install the dependencies in a Python environment.

```bash
python -m pip install -r requirements.txt
```

Train one axis-aligned checkpoint and one orientation checkpoint.

```bash
python -m reproduction.train axis --alpha 0 --beta 1 --gamma 0 --seed 0
python -m reproduction.train orientation --alpha 0 --beta 1 --gamma 10
```

Train the full grids with `python -m reproduction.train axis --grid` and `python -m reproduction.train orientation --grid`. The default is 20,000 updates per checkpoint. Pass `--resume` to continue an interrupted run. The output roots are `runs/axis` and `runs/orientation`. CPU, CUDA, and MPS selection is available through `--device`.

Generate checkpoint-level analyses, grid scores, and site data.

```bash
python -m reproduction.examples all
python -m reproduction.grid
python -m reproduction.publish
```

These commands write to `build/`. The axis grid consumes the checkpoints and their held-out evaluations. To retain already published RBF measurements while extending the sweep, pass `--reuse-rbf data/axis-grid.csv` to the grid command. The case analyses regenerate the geometry probes, prior replacements, walks, fixed-area ratio sweep, angle-only swaps, and orientation reconstructions. The figures and numbers in `data/` and `figures/` are exports from the observed checkpoints. Retraining reproduces the protocol and can yield different learned coordinates or scores on another device.

To analyze existing runs, set `VAE_AXIS_RUNS` and `VAE_ORIENTATION_RUNS` to their roots. `VAE_BUILD` changes the generated-artifact directory. The archived analysis tables are in [data/analysis](data/analysis).

## Rebuild the website

```bash
python -m pip install -r requirements-web.txt
python -m reproduction.site
```

The report is generated from the Markdown sources and can be served from a static hosting root. Once all axis-aligned runs have finished, `python -m reproduction.finalize --runs runs/axis` refreshes the score export, heatmaps, and report.
