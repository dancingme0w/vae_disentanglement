# Conditional Correlation VAE

We study how label supervision, full KL, and total correlation affect what a Gaussian VAE encodes and what its decoder can control.

## Joint likelihood

Let $x$ be an image and $y$ its observed factor, with data distribution $p_d(x,y)$. Write $z=(z_y,z_1,\ldots,z_d)$ for the full code, with supervised block $z_y$ and $d$ remaining units. The encoder models the full code through $q_\phi(z\mid x)$. Its marginal on $z_y$, evaluated at the observed label $y$, defines $p_\phi(y\mid x)$. With Gaussian encoder outputs this is the joint density $\mathcal N(y;\mu_{\phi,y}(x),\Sigma_{\phi,y}(x))$.

The joint model and image marginal are

$$
p_{\theta,\phi}(x,y)=p_\theta(x)\,p_\phi(y\mid x),
\qquad
p_\theta(x)=\mathbb E_{p(z)}[p_\theta(x\mid z)].
$$

Bayes' rule gives $p_\theta(z\mid x)p_\theta(x)=p(z)p_\theta(x\mid z)$. Substitute for $\log p_\theta(x)$ in the joint log likelihood, add and subtract $\log q_\phi(z\mid x)$, then take the expectation under $q_\phi(z\mid x)$.

$$
\log p_{\theta,\phi}(x,y)
=\mathbb E_{q_\phi(z\mid x)}\left[
\log p_\theta(x\mid z)+\log p_\phi(y\mid x)
-\log\frac{q_\phi(z\mid x)}{p(z)}
+\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}
\right].
$$

The expected last log ratio is $D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))\ge0$. Taking the negative and averaging over $p_d(x,y)$ gives the joint bound by applying the standard VAE bound to the image marginal. [Kingma and Welling (2014)](https://arxiv.org/abs/1312.6114)

$$
\begin{aligned}
-\mathbb E_{p_d(x,y)}[\log p_{\theta,\phi}(x,y)]
&=\mathcal D_x+\mathcal D_y+\mathcal R
-\mathbb E_{p_d(x)}D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))\\
&\le \mathcal D_x+\mathcal D_y+\mathcal R.
\end{aligned}
$$

Here

$$
\begin{aligned}
\mathcal D_x
&=\mathbb E_{p_d(x)q_\phi(z\mid x)}[-\log p_\theta(x\mid z)],\\
\mathcal D_y
&=\mathbb E_{p_d(x,y)}[-\log p_\phi(y\mid x)],\\
\mathcal R
&=\mathbb E_{p_d(x)}D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z)).
\end{aligned}
$$

## Training objective

Write $q_y$ for the joint marginal of $Z_y$ under the aggregate posterior $q_\phi(z)=\mathbb E_{p_d(x)}[q_\phi(z\mid x)]$. The prior factors across blocks, and TC compares the aggregate posterior with the product of its block marginals.

$$
\begin{aligned}
p(z)&=p_y(z_y)\prod_{j=1}^{d}p_j(z_j),\\
\mathcal T
&=D_{\mathrm{KL}}\!\left(
q_\phi(z)\middle\|q_y(z_y)\prod_{j=1}^{d}q_\phi(z_j)
\right).
\end{aligned}
$$

Both $q_y$ and $p_y$ can model dependence within the supervised block.

Starting from the negative joint bound, weight the label NLL by $\alpha$, the full KL by $\beta$ as in $\beta$-VAE, and the extra TC by $\gamma$. [Higgins et al. (2017)](https://openreview.net/forum?id=Sy2fzU9gl)

$$
\boxed{\mathcal J
=\mathcal D_x+\alpha\mathcal D_y+\beta\mathcal R+\gamma\mathcal T},
\qquad \alpha,\beta,\gamma\ge0.
$$

## Loss decomposition

The negative joint bound is the case $(\alpha,\beta,\gamma)=(1,1,0)$. Insert the aggregate posterior into the full KL log ratio. This applies the decomposition of the VAE rate to the block prior. [Chen et al. (2018)](https://arxiv.org/abs/1802.04942)

$$
\begin{aligned}
\mathcal R
&=\mathbb E_{p_d(x)q_\phi(z\mid x)}
\left[\log\frac{q_\phi(z\mid x)}{q_\phi(z)}
+\log\frac{q_\phi(z)}{p(z)}\right]\\
&=I_q(X;Z)+D_{\mathrm{KL}}(q_\phi(z)\|p(z)).
\end{aligned}
$$

The first expectation is mutual information under $p_d(x)q_\phi(z\mid x)$. The second depends only on $z$, whose marginal under that joint is $q_\phi(z)$. Now expand that second log ratio using the product of the block marginals:

$$
\begin{aligned}
D_{\mathrm{KL}}(q_\phi(z)\|p(z))
&=\mathbb E_{q_\phi(z)}\left[
\log\frac{q_\phi(z)}{q_y(z_y)\prod_{j=1}^{d}q_\phi(z_j)}
+\log\frac{q_y(z_y)}{p_y(z_y)}
+\sum_{j=1}^{d}\log\frac{q_\phi(z_j)}{p_j(z_j)}
\right]\\
&=\mathcal T
+\underbrace{\left[
D_{\mathrm{KL}}(q_y\|p_y)
+\sum_{j=1}^{d}D_{\mathrm{KL}}(q_\phi(z_j)\|p_j)
\right]}_{\mathcal R_{\mathrm{marg}}}.
\end{aligned}
$$

To expand $\mathcal D_x$, use the conditional $q(x\mid z)=p_d(x)q_\phi(z\mid x)/q_\phi(z)$ induced by the data and the encoder. Add and subtract $\log q(x\mid z)$ inside the reconstruction expectation.

$$
\begin{aligned}
\mathcal D_x
&=\mathbb E_{p_d(x)q_\phi(z\mid x)}
\left[-\log q(x\mid z)+\log\frac{q(x\mid z)}{p_\theta(x\mid z)}\right]\\
&=H_q(X\mid Z)+
\underbrace{\mathbb E_{q_\phi(z)}
D_{\mathrm{KL}}\!\left(q(x\mid z)\middle\|p_\theta(x\mid z)\right)}_{\mathcal K_x}.
\end{aligned}
$$

Conditional entropy is data entropy minus $I_q(X;Z)$. After dropping the fixed data entropy, minimizing $\mathcal J$ is equivalent to minimizing

$$
\mathcal K_x+\alpha\mathcal D_y+(\beta-1)I_q(X;Z)
+(\beta+\gamma)\mathcal T+\beta\mathcal R_{\mathrm{marg}}.
$$

At $\beta=1$, the two mutual information contributions cancel. For $\beta>1$, retaining image information carries an explicit cost. [Burgess et al. (2018)](https://arxiv.org/abs/1804.03599)

## Collapse at a global optimum

Consider a unit $Z_j$ with $1\le j\le d$ and write $Z_{-j}$ for the remaining code. Keep $q_\phi(z_{-j}\mid x)$ fixed and replace $q_\phi(z_j\mid z_{-j},x)$ by its prior $p_j(z_j)$. The label NLL stays fixed. The KL chain rule gives the reduction in full KL:

$$
R_j=\mathbb E_{p_d(x)q_\phi(z_{-j}\mid x)}
D_{\mathrm{KL}}(q_\phi(z_j\mid z_{-j},x)\|p_j(z_j)).
$$

Since $\mathcal T(Z)=\mathcal T(Z_{-j})+I_q(Z_j;Z_{-j})$, making $Z_j$ independent of the remaining code also removes exactly that mutual information from the extra TC term. If $\Delta_x$ is the increase in reconstruction NLL under this replacement and a decoder using only $Z_{-j}$, the change in objective is

$$
\mathcal J_{\mathrm{collapsed}}-\mathcal J
=\Delta_x-\beta R_j-\gamma I_q(Z_j;Z_{-j}).
$$

If the encoder admits this replacement and the decoder can match its original reconstruction NLL using $Z_{-j}$, then $\Delta_x\le 0$. At a global optimum the change in objective must be nonnegative. With $\beta>0$ and $\gamma\ge0$, this forces $R_j=0$, hence $q_\phi(z_j\mid z_{-j},x)=p_j(z_j)$ almost surely.

## Experimental setup

### Axis-aligned ellipses

Generate $64\times64$ binary axis-aligned ellipses from four independent standard normal factors $(s_y,s_x,t_y,t_x)$. On axis $a\in\{x,y\}$, use radius $r_a=10\exp(0.2s_a)$ and center $c_a=32+6.4t_a$. The supplied label is $y=s_y$. The convolutional VAE uses five Gaussian coordinates, a diagonal Gaussian encoder, a standard normal prior, and a Bernoulli image decoder. The first coordinate is $z_y$. Train for 20,000 updates with batch size 128 and Adam at $4\times10^{-4}$. The grid crosses $\alpha\in\{0,10\}$, $\beta\in\{1,13.5,26,38.5,51\}$, and $\gamma\in\{0,12.5,25,37.5,50\}$ with seeds 0, 1, and 2.

### Rotated ellipses

Fix the local X radius at $r_x=10$ pixels, keep $r_y=10\exp(0.2s_y)$, and rotate the ellipse about its center by $\theta\sim\mathrm{Unif}[0,\pi/2)$, independently of scale and position. The physical axis is an undirected line, so the target major-axis angle is

$$
\varphi=\left(\theta+\frac{\pi}{2}\mathbf 1_{r_y>r_x}\right)\bmod\pi.
$$

Keep the five Gaussian coordinates, optimizer, batch size, update count, and $s_y$ label. The rotation grid crosses $\alpha\in\{0,10\}$, $\beta\in\{1,11\}$, and $\gamma\in\{0,10\}$ at seed 0. All angle evaluations use elongated ellipses with $\max(r_x,r_y)/\min(r_x,r_y)\geq1.5$. The controlled sweeps use ratio $1.8$.

## Evaluation

### Reconstruction and aggregate dependence

For a held-out image $x_i$, draw $z^{(i)}\sim q_\phi(z\mid x_i)$. The reported Bernoulli NLL is the mean of $-\log p_\theta(x_i\mid z^{(i)})$ in nats per image. Reconstruction figures decode the posterior mean.

For each evaluation batch of size $B=128$, let $\widehat q_B(z)=B^{-1}\sum_{i=1}^B q_\phi(z\mid x_i)$, with scalar marginals $\widehat q_{B,j}$. The TC estimate is

$$
\widehat{\mathcal T}_B
=\frac1B\sum_{i=1}^B
\log\frac{\widehat q_B(z^{(i)})}{\prod_j\widehat q_{B,j}(z_j^{(i)})}.
$$

Both reported scores average over the same 4,096 images.

### MIG, MIG-R, and latent walks

MIG measures how much more information the best single coordinate carries about a factor than the runner-up. [Chen et al. (2018)](https://arxiv.org/abs/1802.04942)

Let $h(x)=\mathbb E_{q_\phi(z\mid x)}[z]$. For each factor $V_k$, bin its values using quantiles from the fit set and bin each coordinate of $h$ using equal-width bins. Both use 20 bins. On the evaluation set, let $I_{(1),k}$ and $I_{(2),k}$ be the two largest mutual informations between a coordinate and the binned factor.

$$
\operatorname{MIG}(h)=\frac14\sum_{k=1}^4
\frac{I_{(1),k}-I_{(2),k}}{H(V_k)},
$$

where the mutual informations and factor entropies use the binned variables.

**We define MIG-R to assess factor separation up to an orthogonal change of coordinates.** Suppose a factor-aligned optimum admits a rotation on an isotropic conditional Gaussian plane. The rotation preserves full KL to the isotropic prior. If the aggregate on the plane is isotropic Gaussian and independent of the remaining coordinates, it preserves TC as well. A decoder that undoes the rotation preserves reconstruction. With $\alpha=0$, or with the supervised coordinate fixed, this gives another optimum. For example, mixing independent Gaussian factors $V_1,V_2$ as $(V_1+V_2)/\sqrt{2}$ and $(V_1-V_2)/\sqrt{2}$ gives equal information about each factor in both coordinates. Each factor then contributes zero native MIG in the ideal symmetric case.

Fit the alignment on 4,096 independent fit images. If $C$ is the matrix of centered posterior means and $F$ contains the four standardized factors, solve the orthogonal Procrustes problem below. [Schönemann (1966)](https://doi.org/10.1007/BF02289451)

$$
\widehat Q=\underset{Q^\top Q=I_5}{\mathrm{arg\,min}}\|CQ-[F,\mathbf 0]\|_F^2.
$$

On 8,192 separate evaluation images, apply the same gap calculation after alignment.

$$
\mathrm{MIG\! -\! R}(h)=\operatorname{MIG}\!\left((h-\bar h)\widehat Q\right).
$$

MIG-R measures factor separation attainable by the fitted rotation or reflection. A curved code can retain factor information that this alignment leaves distributed. For a latent walk, change one aligned coordinate of an anchor through the 5th to 95th percentiles of the fit codes, apply the inverse alignment, and decode each point.

### RBF factor readout

Fit the readout on posterior draws $z\sim q_\phi(z\mid x)$. Standardize the codes using the fit split and choose 384 centers $c_\ell$ from that split. In standardized coordinates $u$, predict each factor with Gaussian radial features and a ridge fit:

$$
\begin{aligned}
f_{b,w}(u)&=b+\sum_{\ell=1}^{384}w_\ell
\exp\!\left(-\frac{\|u-c_\ell\|^2}{2\sigma^2}\right),\\
(\widehat b,\widehat w)&=\underset{b,w}{\mathrm{arg\,min}}\ 
\frac{1}{n_{\mathrm{fit}}}\sum_{\mathrm{fit}}(v_i-f_{b,w}(u_i))^2+\lambda\|w\|^2,\\
R^2&=1-\frac{\sum_{\mathrm{eval}}(v_i-f_{\widehat b,\widehat w}(u_i))^2}
{\sum_{\mathrm{eval}}(v_i-\bar v_{\mathrm{eval}})^2}.
\end{aligned}
$$

The fit and evaluation sets each contain 2,048 images. Select the bandwidth and ridge penalty within the fit set, then average held-out $R^2$ over two independent draw repeats. The targets are $(s_y,s_x,t_y,t_x)$, log area relative to the reference ellipse $0.2(s_x+s_y)$, and log aspect ratio $0.2(s_x-s_y)$.

### Coordinate use and aspect ratio

For the diagonal Gaussian encoder, $R_j$ from the collapse argument is the mean scalar KL between $q_\phi(z_j\mid x)$ and $p_j(z_j)$. To check decoder use, take a posterior draw or the posterior mean as a reference code. Replace coordinate $j$ with an independent prior draw, hold the rest of the code fixed, and measure the reconstruction NLL change relative to decoding the reference code.

For a fitted direction $a=v^\top(z-c)$, project both the Gaussian posterior and the prior onto the same direction before measuring KL. With the standard normal prior, this gives

$$
q_\phi(a\mid x)=\mathcal N\!\left(v^\top(\mu_\phi(x)-c),\,v^\top\Sigma_\phi(x)v\right),
\qquad
p(a)=\mathcal N\!\left(-v^\top c,\,v^\top v\right).
$$

To test shape at fixed area and center, vary the input log aspect ratio $\rho$ using $r_x=10e^{\rho/2}$ and $r_y=10e^{-\rho/2}$. For a decoded probability image thresholded at 0.5, let $v_x$ and $v_y$ be the horizontal and vertical second central moments of the foreground. Measure

$$
\widehat\rho=\tfrac12\log\!\left(\frac{v_x}{v_y}\right).
$$

Report the slope of decoded $\widehat\rho$ against input $\rho$ for posterior means and samples. In the paired swap, replace selected coordinates of one endpoint code with those from the opposite endpoint and measure how far the decoded $\widehat\rho$ moves toward the donor.

### How much a latent plane captures

For the two-factor analysis, differentiate the decoded X position and log aspect ratio with respect to the standardized latent code around posterior draws. Stack the sensitivity rows in a matrix $G$ and scale the rows so the two factors have equal total squared sensitivity on the fit set. The two leading right singular vectors on the fit set form the columns of $P$. The held-out share of squared decoder sensitivity in this plane is

$$
\frac{\|G_{\mathrm{eval}}P\|_F^2}{\|G_{\mathrm{eval}}\|_F^2}.
$$

The remaining directions are fitted to Y position and log area in the orthogonal complement. The fifth-direction walk varies the last direction while keeping the four fitted coordinates fixed.

### Orientation readout and transfer

Train a readout on posterior draws to predict the doubled-angle vector $(\cos 2\varphi,\sin 2\varphi)$. Recover the physical angle by taking half the phase of the predicted vector. Select subsets of native coordinates on an independent validation set and evaluate them on held-out inputs with the same angular error as the full code:

$$
d_\pi(\widehat\varphi,\varphi)=\min_{k\in\mathbb Z}|\widehat\varphi-\varphi+k\pi|.
$$

In a decoded foreground mask, measure $\widehat\varphi$ from the leading covariance eigenvector. Score only outputs whose normalized eigenvalue gap is at least $0.15$. For a swap, fix both radii and the center, vary only the renderer angle between receiver and donor, and draw the two posterior codes with shared Gaussian noise. Replace a selected subset of receiver coordinates with the donor's values. Compare donor-angle error and center drift with those of the entire donor code. Keep the same eligible pairs across the compared conditions.

To check fine rotation separately from the longer local axis, read out $\theta$ within each branch of $\mathbf 1_{r_y>r_x}$. A reference that predicts the median training angle for each branch measures what branch identity alone provides. The controlled sweep holds the radii, center, and posterior noise fixed while varying $\theta$.

## References

- Diederik P. Kingma and Max Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
- Irina Higgins et al. (2017). [β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl).
- Christopher P. Burgess et al. (2018). [Understanding disentangling in β-VAE](https://arxiv.org/abs/1804.03599).
- Ricky T. Q. Chen, Xuechen Li, Roger Grosse, and David Duvenaud (2018). [Isolating Sources of Disentanglement in Variational Autoencoders](https://arxiv.org/abs/1802.04942).
- Peter H. Schönemann (1966). [A Generalized Solution of the Orthogonal Procrustes Problem](https://doi.org/10.1007/BF02289451).
