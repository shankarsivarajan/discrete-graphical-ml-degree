# Discrete Graphical ML Degree

Companion code for:

> Shankar Sivarajan, *Maximum likelihood degrees of discrete graphical models: slicing at vertices of higher degree*, [hexagon:2612.04051](https://hexagonmath.org/2612.04051) (2026).

This repository contains the laws of the paper and a command-line tool that evaluates them. It also re-runs, in exact arithmetic, every computation used in the proofs, and runs the independent checks (point counts over finite fields, random tensors) that the paper describes.

By the slice theorem (Theorem 3.2), slicing a graph $G$ at a vertex $v$ with $X_v$ states gives

$$
\mathrm{mldeg}(G) = \pm \sum_s \omega(s)\, s^{X_v}, \qquad \omega(s) = \chi\{\varphi \in \Phi'_H : \gamma(T(\varphi)) = s\},
$$

where $\gamma$ is the integrand of the slice and $\omega$ its *law*. The paper computes the law in three cases:

- $K_{2,N}$ with a binary hub (Section 5, Table 1).
- $K_{2,3}$ with hubs of sizes $3$ and $d$ and binary middles (Theorem 8.1).
- $K_4$ with vertex sizes $(X;2,2,2)$ and $(X;3,2,2)$ (Theorems 9.3 and 9.4).

## Installation

Requires Python 3.10 or later. To install the package and its dependencies (`numpy`, `sympy`, `python-flint`), run:

```bash
pip install -e .
```

## Computing degrees

Once installed, use `discrete-graphical-mldeg` (or `python -m discrete_graphical_mldeg`):

```console
$ discrete-graphical-mldeg hub3
mldeg K_2,3(3,d) = 16458*6^d - 52728*5^d + 57408*4^d - 19704*3^d - 4296*2^d + 2965   (d >= 1; Theorem 8.1)

$ discrete-graphical-mldeg k4 3 5
mldeg K_4(5;3,2,2) = 6366547   (Theorem 9.4)

$ discrete-graphical-mldeg hub2 2,2,3
mldeg K_2,3(2,d; 2,2,3) = 264*10^d - 672*9^d + 612*8^d - 240*7^d - 78*6^d + 240*5^d - 168*4^d + 108*2^d - 83   (d >= 1)

$ discrete-graphical-mldeg table 1 6
```

- `discrete-graphical-mldeg hub2 X1,...,XN [d]` gives $K_{2,N}(2,d;X_1,\dots,X_N)$: a binary hub, a hub of size $d$, and middle vertices of sizes $X_i$. The rows of Table 1 are stored. For other middles the law is computed by Propositions 5.1 and 7.3, which is practical only for small $N$ and $X_i$.
- `discrete-graphical-mldeg hub3 [d]` gives $K_{2,3}(3,d)$ with three binary middles (Theorem 8.1).
- `discrete-graphical-mldeg k4 e [X]` gives $K_4(X;e,2,2)$ for $e=2,3$ (Theorems 9.3, 9.4).
- `discrete-graphical-mldeg table [d1 d2]` prints all of these for $d$ (or $X$) from $d_1$ to $d_2$; the default range is $1,\dots,6$.

Each command prints the formula in $d$ or $X$ when the last argument is omitted. These lookups read [`data/laws.json`](data/laws.json).

## Formulas

**Table 1** ($K_{2,N}$ with hubs of sizes $2$ and $d$; Proposition 5.1):

$$
\begin{aligned}
(2,2):&\quad 6\cdot2^d-11\\
(2,3):&\quad 24\cdot3^d-54\cdot2^d+37\\
(2,2,2):&\quad 38\cdot6^d-80\cdot5^d+56\cdot4^d-16\cdot3^d-16\cdot2^d+29\\
(2,2,3):&\quad 264\cdot10^d-672\cdot9^d+612\cdot8^d-240\cdot7^d-78\cdot6^d+240\cdot5^d-168\cdot4^d+108\cdot2^d-83\\
(2,2,2,2):&\quad 770\cdot18^d-2464\cdot17^d+2960\cdot16^d-1600\cdot15^d+352\cdot14^d-32\cdot13^d+16\cdot12^d\\
&\qquad-2\cdot10^d-152\cdot6^d+320\cdot5^d-224\cdot4^d+64\cdot3^d+28\cdot2^d-55
\end{aligned}
$$

**Theorem 8.1** ($K_{2,3}$ with hubs of sizes $3$ and $d$, binary middles):

$$
\mathrm{mldeg}\,K_{2,3}(3,d)=16458\cdot6^d-52728\cdot5^d+57408\cdot4^d-19704\cdot3^d-4296\cdot2^d+2965.
$$

**Theorems 9.3 and 9.4** ($K_4$):

$$
\begin{aligned}
\mathrm{mldeg}\,K_4(X;2,2,2)&=5\cdot6^X-4\cdot5^X-3\cdot4^X+3\cdot2^X-1,\\
\mathrm{mldeg}\,K_4(X;3,2,2)&=260\cdot12^X-468\cdot11^X+84\cdot10^X+160\cdot9^X-18\cdot8^X-24\cdot7^X\\
&\quad+31\cdot6^X-12\cdot5^X-15\cdot4^X-4\cdot3^X+7\cdot2^X-1.
\end{aligned}
$$

### Small values

The output of `discrete-graphical-mldeg table 1 5`, for $d$ (or $X$) from $1$ to $5$:

| Model | $1$ | $2$ | $3$ | $4$ | $5$ |
|---|---:|---:|---:|---:|---:|
| $K_{2,2}(2,d;2,2)$ | 1 | 13 | 37 | 85 | 181 |
| $K_{2,2}(2,d;2,3)$ | 1 | 37 | 253 | 1117 | 4141 |
| $K_{2,3}(2,d;2,2,2)$ | 1 | 85 | 1261 | 12061 | 98461 |
| $K_{2,3}(2,d;2,2,3)$ | 1 | 229 | 8317 | 169069 | 2714221 |
| $K_{2,4}(2,d;2,2,2,2)$ | 1 | 409 | 25129 | 893833 | 26043721 |
| $K_{2,3}(3,d)$ | 1 | 1261 | 74629 | 1409221 | 17065621 |
| $K_4(X;2,2,2)$ | 3 | 43 | 411 | 3259 | 23403 |
| $K_4(X;3,2,2)$ | 7 | 411 | 13747 | 326403 | 6366547 |

## Verifying the laws

```bash
discrete-graphical-mldeg verify            # run all verification targets
discrete-graphical-mldeg verify hub3       # run a single target
discrete-graphical-mldeg list              # list all verify and check targets
```

`verify` recomputes each law by the method its proof uses and compares the result with [`data/laws.json`](data/laws.json) and with the numbers printed in the paper. Each statement is reported as `ok` or `FAIL`, and the run ends with a count (`n/n statements passed`). All targets together take about ten minutes on one core.

| Target    | Statements covered | Method |
| --------- | ------------------ | ------ |
| `engines` | Propositions 7.2, 7.3, 7.4 | The three engines compared with sums over all subsets on random arrangements |
| `hub2`    | Proposition 5.1, Table 1 | Möbius function of the lattice of flats at each torsion point (Proposition 7.3) |
| `hub3`    | Propositions 8.3–8.6, Table 2, Theorem 8.1 | The 343 toric and 27 affine boundary cases of the main pieces, the models of the remaining patterns, $\Lambda_2$, the type-$A$ patterns by inclusion and exclusion, the Hadamard bound that makes Proposition 7.4 exact, and the assembly |
| `k4`      | Theorems 9.3, 9.4, Lemma 9.5 | The arithmetic of the proofs: fibers over $c$, the incidences that determine $TGG_0$ and $GGG_0$, and the laws $W_2$, $W_3$ |
| `n3`      | Lemma 9.6 | Exact factorizations over $\mathbb Q(u)$, the twelve removed points, Gröbner-basis elimination of the singular locus in the four affine charts, and the fibers $u=2,\tfrac12$ |

Everything is computed from scratch; nothing is read from stored intermediate results. The toric engine performs all linear algebra over $\mathbb Z$ using `python-flint`. The affine engine works over $\mathbb F_\varpi$ with $\varpi=536870909$. The `hub3` target records every affine arrangement it passes to that engine and checks the Hadamard bound of Section 7, which guarantees that the result over $\mathbb F_\varpi$ equals the one over $\mathbb Q$. The flat-lattice engine and the computations for Section 9 use `sympy` and exact rationals.

## Independent checks

```bash
discrete-graphical-mldeg check             # run all independent checks
discrete-graphical-mldeg check fp-fits     # run a single check target
```

`check` runs the confirmations that the paper describes as independent. They are not part of the proofs. A polynomial fit of point counts recovers an Euler characteristic only for strata that are polynomial-count, which is not proved here, so the point-count checks are evidence only.

| Target      | Statements covered |
| ----------- | ------------------ |
| `boundary`  | Section 8.5: Lemmas 6.2 and 6.3 compared with a direct computation of $\gamma$ over $\mathbb F_{1009}$ on several thousand random configurations |
| `fp-models` | Section 8.5: for $p=7,11$, the models of Propositions 8.4 and 8.5(1)–(5) have the same number of points over $\mathbb F_p$ as their strata, value by value of $\gamma$ |
| `fp-fits`   | Section 8.5: the laws of the twelve orbits other than $(D,D,D)$ and $(D,D,P_{12})$, fitted from point counts for $7\le p\le31$ |
| `lambda2`   | Proposition 8.5(6): $\Lambda_2$ recomputed by Proposition 7.3 as the hub slice of $K_{2,3}(2,d;2,2,2)$ restricted to $m_i=2$ |
| `k4-counts` | Remark 9.7: the point counts of $TTT_0$ (and $TTG_0$) for $17\le p\le409$ against the fits involving the CM curve $y^2=x^3+1$ |
| `values`    | Sections 5, 8, 9: the special values stated as consistency checks, and the rows of Table 1 compared with the four-cycle formula and Cor. 7.8 of the series-parallel paper |

By default, `fp-fits` reads the point counts stored in [`data/strata_counts.json`](data/strata_counts.json). Pass `--recount` to recompute them first, which takes about 15 minutes. The numerical monodromy runs mentioned in Theorem 8.1 and Remark 9.7 are not part of this repository.

## Repository layout

### Data (`data/`)

| File | Contents |
| --- | --- |
| [`data/laws.json`](data/laws.json) | The laws of Table 1, the pieces of Table 2, $\Lambda_2$, the law of Theorem 8.1, the strata of Lemma 9.5, $W_2$, $W_3$, and the values printed in the paper |
| [`data/strata_counts.json`](data/strata_counts.json) | Point counts over $\mathbb F_p$, $7\le p\le31$, of the twelve coincidence orbits used by `check fp-fits` |

### Code (`discrete_graphical_mldeg/`)

| Module | Contents |
| --- | --- |
| [`discrete_graphical_mldeg/engines/`](discrete_graphical_mldeg/engines) | Section 7: central toric arrangements (`toric.py`, Proposition 7.2), the lattice of flats (`flats.py`, Proposition 7.3), and affine arrangements (`affine.py`, Proposition 7.4) |
| [`discrete_graphical_mldeg/hub2.py`](discrete_graphical_mldeg/hub2.py) | Section 5: the integrand of Proposition 5.1 and the laws of Table 1 |
| [`discrete_graphical_mldeg/hub3/`](discrete_graphical_mldeg/hub3) | Section 8: the main pieces (`main.py`, Proposition 8.3), pattern $(D,D,P_{12})$ (`classa.py`, Proposition 8.4), the remaining patterns and $\Lambda_2$ (`low.py`, Proposition 8.5), type $A$ (`typea.py`, Proposition 8.6), the assembly (`assemble.py`), and point counts of the strata (`strata.py`, checks only) |
| [`discrete_graphical_mldeg/k4.py`](discrete_graphical_mldeg/k4.py) | Section 9: Theorems 9.3, 9.4 and Lemma 9.5 |
| [`discrete_graphical_mldeg/n3.py`](discrete_graphical_mldeg/n3.py) | Lemma 9.6: the curves $\bar E_u$ |
| [`discrete_graphical_mldeg/gamma222.py`](discrete_graphical_mldeg/gamma222.py) | $\gamma$ of a $2\times2\times2$ tensor over $\mathbb F_p$, used only by the checks |
| [`discrete_graphical_mldeg/checks.py`](discrete_graphical_mldeg/checks.py) | The independent checks |

## Related

- Cycles and series-parallel graphs, sliced at vertices of degree two, are in *Maximum likelihood degrees of discrete graphical models on cycles and series-parallel graphs* ([hexagon:2612.04035](https://hexagonmath.org/2612.04035)), with companion repository `series-parallel-ml-degree`.
- The slice theorem for no-three-way interaction models, and the Euler-characteristic integral used here, are in [hexagon:2611.00734](https://hexagonmath.org/2611.00734), with companion repository `ntwi-ml-degree`.
