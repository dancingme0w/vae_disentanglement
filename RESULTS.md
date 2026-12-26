# Ellipse representation results

Start with the ordinary VAE, then raise extra TC to test how factor control changes or raise full KL to test which information survives. The rotated ellipses repeat this comparison for orientation. [Model and evaluation definitions](FORMULATION.md)

## Axis-aligned ellipses

### Unsupervised runs ($\alpha=0$)

Log aspect ratio and log area express the difference and sum of the two log radii. The table reports held-out RBF $R^2$ on posterior samples.

| Case | $(\alpha,\beta,\gamma)$ | Seed | Recon NLL ↓ | TC | MIG | MIG-R | Aspect-ratio RBF $R^2$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary VAE | $(0,1,0)$ | 0 | 10.19 | 14.028 | 0.107 | 0.327 | 0.991 |
| Linearly readable factors | $(0,1,25)$ | 0 | 90.47 | 2.332 | 0.089 | 0.579 | 0.786 |
| Horseshoe | $(0,1,25)$ | 1 | 94.94 | 2.212 | 0.176 | 0.215 | 0.767 |
| Aspect-ratio loss | $(0,51,0)$ | 0 | 214.57 | 0.294 | 0.174 | 0.319 | −0.016 |

The horseshoe still carries aspect ratio with a low MIG-R, while the high-$\beta$ run has a higher MIG-R and loses aspect-ratio control. The sampled readouts and decoder interventions resolve the difference. [MIG-R definition](FORMULATION.md#mig-mig-r-and-latent-walks)

#### The ordinary VAE retains the factors in a distributed code

At $(0,1,0)$, seed 0, nonlinear probes recover both positions and both shape factors with $R^2$ of $0.99$ or higher. The decoded ellipses are sharp, and a walk along a single native coordinate can change several factors at once. In the left $z_2$ row, the ellipse moves about 7 pixels horizontally while its horizontal radius changes by a factor of 1.78.

![Native-coordinate walks for the ordinary VAE and the extra-TC checkpoint, using the same input](figures/gamma0-vs-gamma25-native-walks.png)

The scatter plot compares how X position and log aspect ratio vary in a two-dimensional plane. The orthogonal case shows roughly straight color gradients, and the horseshoe shows angular and radial gradients. The ordinary VAE has a similar curved pattern in projection. For each model, we also fit a plane to the two factors' local decoder sensitivities, weighting the factors equally. On held-out codes, the fitted planes capture 74% of the squared sensitivity in the ordinary VAE, 98% in the orthogonal case, and 99% in the horseshoe. In the ordinary VAE, an RBF probe for aspect ratio reaches $R^2=0.86$ on that plane and $0.99$ on the full code.

![Posterior draws for the same held-out images, colored by X position and log aspect ratio across the three models](figures/gamma0-vs-horseshoe-factor-coloring.png)

In the three-dimensional complement, Y position and log area can each be read from a fitted direction. The individual directions give $R^2$ of $0.914$ for Y position and $0.977$ for log area, with cross-readout $R^2$ no higher than $0.023$.

![Y position and log area colored on two fitted directions in the ordinary VAE's remaining subspace](figures/default-y-position-area-coloring.png)

**The fifth fitted direction is active.** Its mean KL to the projected prior is 4.03 nats. Its standalone $R^2$ is below $0.06$ for every factor, yet dropping it from the full probe reduces Y-position $R^2$ from $0.996$ to $0.958$ and aspect-ratio $R^2$ from $0.990$ to $0.943$. With the four fitted directions held fixed, walking the fifth moves Y position by a median range of 14.6 pixels over 24 held-out anchors. The direction of motion depends on the input, and shape can change along the same walk.

![Decoder walk along the fifth fitted direction of the ordinary VAE, with the other four directions held fixed](figures/default-fifth-direction-walk.png)

#### Linearly readable factors

Raising $\gamma$ from 0 to 25 at fixed $\alpha=0,\beta=1$ and seed 0 lowers TC from 14.03 to 2.33 nats and raises MIG-R from 0.327 to 0.579. After orthogonal alignment, walking along one fitted direction primarily translates the center or changes one radius. Position readout remains near $R^2=0.99$. The tradeoff in this run is higher reconstruction NLL and a decline in sampled aspect-ratio readout from $0.991$ to $0.786$.

![Latent walks in the linearly readable unsupervised model](figures/alpha0-linear-factor-walks.png)

**Spare-coordinate collapse.** The four factors remain linearly readable from $z_1,\ldots,z_4$. Omitting $z_0$ changes each held-out $R^2$ by less than $0.001$. Its mean conditional KL to the prior is $0.011$ nats. On 1,024 held-out posterior draws, replacing $z_0$ with an independent prior draw changes reconstruction NLL by $+0.09\pm0.11$ nats per image (mean $\pm$ standard error). Replacing any of the other coordinates raises NLL by more than 150 nats per image.

#### The horseshoe encodes position and aspect ratio

At $(0,1,25)$, seed 1, posterior draws in the $(z_2,z_3)$ plane form a horseshoe. X position changes **along the arc**, with opposite horizontal offsets on the two arms. Log aspect ratio changes **across the arc**, with wide ellipses closer to the fitted origin and tall ellipses farther out. In the separate $(z_1,z_4)$ plane, Y position changes along $z_1$ and log area along $z_4$.

![Posterior draws colored by ground-truth X position, aspect ratio, Y position, and area. The upper panels show the polar walk paths.](figures/horseshoe-sampled-factors.png)

The table gives held-out $R^2$ for cubic readouts from one variable at a time. The polar origin and readouts were fitted on 4,096 images and evaluated on 4,096 independent images, with one posterior draw per image.

| Readout input | X position | Log aspect ratio | Y position | Log area |
| --- | ---: | ---: | ---: | ---: |
| Polar angle | **0.974** | 0.006 | −0.001 | 0.000 |
| Polar radius | 0.004 | **0.665** | 0.000 | 0.004 |
| $z_1$ | −0.001 | 0.001 | **0.989** | −0.001 |
| $z_4$ | −0.002 | 0.003 | −0.001 | **0.900** |

**Decoder walks.** Each row uses the same posterior draw as its baseline. Sweep one variable from its 10th to its 90th percentile and hold the others fixed. The upper scatter panels show the angular and radial paths.

![Angle sweeps move X, radius sweeps change shape, and separate z1 and z4 walks change Y position and area](figures/horseshoe-polar-walks.png)

Across 24 central posterior draws, the angular walk moved X by a median of 16.9 pixels, with some shape change along the arc (0.28 in log aspect ratio from minimum to maximum). Increasing radius reduced log aspect ratio by 0.65 with just 0.56 pixels of horizontal drift. The $z_1$ walk moved Y by 16.0 pixels and changed log area by 0.03. The $z_4$ walk nearly doubled area with 0.24 pixels of vertical drift.

#### Partial posterior collapse

Raising $\beta$ from 1 to 51 at fixed $\alpha=\gamma=0$ and seed 0 lowers the evaluated KL from 20.94 to 3.69 nats. Both positions remain readable from posterior samples, with RBF $R^2$ near 0.96. Sampled scale readout falls from about 0.99 to 0.27. In the $\beta=51$ model, $z_0,z_4$ carry position and $z_2$ tracks area. The average conditional KL of $z_1$ and $z_3$ is about 0.002 and 0.001 nats. Replacing either coordinate by a prior draw changes reconstruction NLL by less than 0.5 nats per image.

The missing control is aspect ratio. When input width divided by height goes from 0.55 to 1.82 at fixed area and center, mean decodes stay between 1.005 and 1.007 on average. Sample decodes also stay near 1. The matched $\beta=1$ checkpoint follows the sweep.

![Fixed-area ratio sweep for the collapsed model and its matched control](figures/beta51-ratio-sweep-recon.png)

<details>
<summary>Latent scatter plots at β = 51</summary>

![Active coordinates colored by position and shape](figures/beta51-active-coloring.png)

![Aspect ratio on the near-prior coordinates in posterior means and samples](figures/beta51-z1-z3-aspect-ratio.png)

</details>

### The representation is a posterior

The encoder models $q_\phi(z\mid x)$, and the decoder trains on draws from that distribution. In the $\beta=51$ run, posterior means still vary systematically with aspect ratio and give nonlinear readout $R^2=0.77$. That signal is small relative to posterior noise, leaving sampled readout near zero. The fixed-area sweep shows the resulting loss of aspect-ratio control.

### What $\beta$ and $\gamma$ change

After dropping the fixed data entropy, the loss decomposes as

$$
\mathcal K_x+\alpha\mathcal D_y+(\beta-1)I_q(X;Z)
+(\beta+\gamma)\mathcal T+\beta\mathcal R_{\mathrm{marg}}.
$$

**Extra TC $\gamma$** increases the cost of aggregate dependence. At $\beta=1$ the explicit input-information term cancels, and moderate extra TC can yield simpler controls and leave a spare coordinate near the prior. The two seeds at $\gamma=25$ show how much this geometry can vary. Two independent standard Gaussians have independent polar angle and radius, so a decoder can use a curved code while paying little dependence cost between its Cartesian coordinates.

**Full KL $\beta$** also raises the explicit cost of retaining input information and increases the marginal prior penalty. At high $\beta$ the model can save rate by dropping shape variation. The sampled probes and decoder sweeps distinguish this loss of a factor from the spare-coordinate collapse in the linearly readable checkpoint.

### Adding Y-scale supervision ($\alpha=10$)

The supervised grid has higher average MIG, MIG-R, and sampled shape readout. The table averages the evaluated checkpoints in each group.

| Label weight | Evaluated runs | MIG ↑ | MIG-R ↑ | Y-scale RBF $R^2$ ↑ | Aspect-ratio RBF $R^2$ ↑ | Recon NLL ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 75 | 0.197 | 0.439 | 0.535 | 0.345 | 157.37 |
| 10 | 75 | 0.402 | 0.512 | 0.704 | 0.524 | 149.92 |

The readout gains are clearest for the supervised Y scale and for aspect ratio. X- and Y-position readout both average about 0.97–0.98 in either group.

The three behaviours persist with supervision.

- **Linear readout.** At $(10,1,12.5)$, seed 0, linear probes on samples reach $R^2$ of about 0.99 for both positions, 0.99 for Y scale, and 0.95 for X scale.
- **Nonlinear code.** At $(10,1,50)$, seed 2, linear X-position readout from posterior means gives $R^2=0.687$. A nonlinear readout on the $(z_2,z_3)$ pair gives 0.976. X position varies with angle, and the radius tracks X scale more closely than aspect ratio.
- **Partial collapse.** At $(10,51,50)$, seed 1, $z_2$ and $z_4$ have mean conditional KL of about 0.001 nats each. Replacing either with a prior draw changes reconstruction NLL by less than 0.5 nats per image. The sampled aspect-ratio probe gives $R^2=0.020$, while both position scores are around 0.94.

<details>
<summary>Latent walks and factor coloring with supervision</summary>

![Latent walks in the supervised linear checkpoint](figures/linear-factor-walks.png)

![Angular position and radial shape in the unsupervised and supervised γ = 50 checkpoints](figures/latent-g50-polar-comparison.png)

</details>

## Orientation in rotated ellipses

The second experiment keeps five Gaussian coordinates and fixes the local X radius. Orientation is the physical angle of the major axis, measured modulo $\pi$. The probes and swaps use posterior samples from ellipses with a major-to-minor radius ratio of at least 1.5. The illustrated swaps use a ratio of 1.8.

### The ordinary VAE preserves orientation in a distributed code

At $(0,1,0)$, reconstruction follows the major-axis angle with $1.14^\circ$ MAE. The full-code RBF probe gives $0.96^\circ$ MAE. The best native pair $(z_1,z_2)$ gives $8.41^\circ$, with overlapping angle colors in its scatter. Readout improves as more coordinates are included, reaching $2.49^\circ$ with the best four.

![Posterior draws colored by physical major-axis angle in each checkpoint's best native coordinate pair](figures/orientation-best-pairs-by-weight.png)

The angle-only swap tests how the decoder uses those coordinates. The receiver and donor share both radii and their center, with renderer angles drawn from opposite thirds of the interval. We use common posterior noise within each pair and compare both swap directions. Swapping the best pair at $(0,1,0)$ gives a donor-angle MAE of $7.44^\circ$ and moves the center by a median of 1.79 pixels relative to the decoded receiver. The full donor code gives $1.07^\circ$ MAE and 0.17 pixels of center drift.

![Angle-only swaps for the four unsupervised models on the same pair of ellipses with axis ratio 1.8](figures/orientation-transfer-by-weight.png)

The swap MAEs below use the same 481 of 512 directions where all compared outputs have a clear major axis. Reconstruction MAE is measured on a separate set of 1,024 elongated inputs. The eigenvalue-gap threshold retains all 1,024 reconstructions for the first three conditions and 988 for $(11,10)$.

| $(\beta,\gamma)$ | Recon MAE | Full-code probe MAE | Best-pair probe MAE | Pair swap MAE |
| --- | ---: | ---: | ---: | ---: |
| $(1,0)$ | 1.14° | 0.96° | 8.41° | 7.44° |
| $(1,10)$ | 3.72° | 3.54° | 3.64° | 4.07° |
| $(11,0)$ | 4.07° | 3.92° | 4.45° | 4.51° |
| $(11,10)$ | 22.60° | 22.39° | 22.33° | 29.68° |

### Extra TC concentrates orientation in a pair

At $(0,1,10)$, the sampled $(z_1,z_3)$ plane has two branches. The sign of $z_1$ separates which local radius is longer, and angle changes along each branch. The two coordinates together reach nearly the same angular accuracy as the full code. Swapping them transfers orientation with $4.07^\circ$ MAE and median center drift of 0.41 pixels. Swapping the other three coordinates leaves the orientation near the receiver, with $57.38^\circ$ error to the donor.

Raising $\gamma$ at fixed $\beta=1$ therefore gives cleaner two-coordinate control in this seed, with some loss in full-code angular precision. At $\beta=1$ the explicit input-information coefficient in the decomposed objective vanishes, so extra TC acts directly on aggregate dependence.

### Stronger full KL can remove continuous rotation

At fixed $\gamma=0$, increasing $\beta$ to 11 also yields a usable pair. Swapping $(z_0,z_1)$ transfers the angle with $4.51^\circ$ MAE. When both weights are high at $(0,11,10)$, reconstruction and readout lose fine angular accuracy. Even decoding the entire donor code gives $29.38^\circ$ error on the common swap set.

Full KL also charges for retaining input information. In the high-KL, high-TC checkpoint, the code still identifies which local radius is longer on all 2,048 probe test images. The continuous renderer angle $\theta$ is poorly recovered within each branch, with $22.45^\circ$ MAE. A reference that knows the branch and predicts its median angle gives $22.32^\circ$. At axis ratio 1.8, fixing the radii and varying only $\theta$ leaves the decoded angle close to the middle of its branch.

### Adding Y-scale supervision

At $(\beta,\gamma)=(11,10)$, the within-branch renderer-angle MAE falls from $22.45^\circ$ to $7.63^\circ$ with Y-scale supervision in seed 0. The supervised model follows the rotation again in the fixed-radius sweep, with greater compression near the endpoints when local X is the longer axis.

![Decoded angle against input rotation at fixed axis ratio 1.8, for both choices of the longer local axis](figures/orientation-within-shape-branch.png)

## Axis-aligned grid heatmaps

The TC heatmap uses a logarithmic color scale.

![MIG across full KL and extra TC weights, by seed and label weight](figures/mig.png)

![MIG-R across full KL and extra TC weights, by seed and label weight](figures/mig_r.png)

![Reconstruction NLL across full KL and extra TC weights, by seed and label weight](figures/reconstruction_nll.png)

![Total correlation across full KL and extra TC weights, by seed and label weight](figures/tc.png)

![Held-out log aspect-ratio RBF R² on posterior samples across the grid](figures/log_aspect_ratio.png)
