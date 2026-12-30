# Style guide

The book's visual and pedagogical conventions. All definitions are in
`preamble/style.tex`; chapters use only the environments listed here and
define no boxes of their own.

## Structure of a chapter

```latex
\begin{notechapter}
\chapter{Title}\label{ch:slug}
\chaptersubtitle{One-line subtitle}

\begin{chapterintro}
  One paragraph of motivation, then "You will learn" + itemize of goals.
  \prerequisites{chapters or topics the reader needs}
\end{chapterintro}

\section{...}   % sections of explanation, derivation, worked examples

\begin{chaptersummary} itemize of the key results \end{chaptersummary}

\section*{Further reading}      % optional
\addcontentsline{toc}{section}{Further reading}

\section*{Exercises}
\addcontentsline{toc}{section}{Exercises}
\begin{exercise} ... \hint{...} \end{exercise}
\end{notechapter}
```

Every exercise has a label `slug:exr:N` and ends with `\solutionlink{slug:exr:N}`.
Its solution goes in `backmatter/solutions.tex`, in the section of its chapter,
introduced by `\solution{slug:exr:N}` (which links back to the statement).

Labels are prefixed with the chapter slug: `slug:sec:...`, `slug:thm:...`,
`slug:eq:...`, `slug:fig:...`. Cross-references use `\cref`.

## Environments

| Environment | Use | Look |
|---|---|---|
| `theorem`, `proposition`, `lemma`, `corollary` | results that are proved | blue left bar |
| `definition`, `assumption` | definitions | green left bar |
| `example` | worked examples with numbers | orange left bar |
| `remark` | side comments | unboxed |
| `intuition` | the idea behind a result, before or after the formal version | blue titled box |
| `keyidea` | the one thing to remember from a section | purple titled box |
| `pitfall` | common mistakes and misreadings | red titled box |
| `chapterintro`, `chaptersummary` | chapter frame | shaded / grey box |
| `exercise` (+ `\hint`, `\solutionlink{label}`) | exercises, numbered per chapter; each ends with a link to its solution | plain |

Boxes take an optional title: `\begin{pitfall}[Zero counts]`.

## Notation

The symbols of the first table have the same meaning in the whole book.

| Symbol | Meaning |
|---|---|
| `X, Y` / `x, y` | random variables / their values |
| `\Xs`, `\Ys` | input and output spaces |
| `P` | distribution of `(X, Y)`; `\Prob`, `\E`, `\Var`, `\Cov` |
| `D_n`, `d_n` | random sample / observed dataset of size `n` |
| `\ell(\hat y, y)` | loss |
| `\Risk(f)` = `R(f)` | population risk |
| `\ERisk(f)` = `\widehat R_n(f)` | empirical risk on `n` points |
| `f^*`, `R^*` | Bayes predictor, Bayes risk |
| `\Hs` = `\mathcal F`, `f_\Hs`, `\hat f_n` | hypothesis class, best in class, ERM solution |
| `\eta(x)` | `P(Y = 1 | X = x)`; `\eta_k(x)` in the multiclass case |
| `\bbone[A]` | indicator of the statement `A` |
| `(3, 1)` | a vector or a point given by its coordinates: a tuple, never a transposed tuple nor a displayed column |
| `\begin{bmatrix}...\end{bmatrix}` | matrices, rows and columns included: square brackets, no commas |
| `\log` | natural logarithm |
| `\varepsilon` | a noise or a small positive number (`\epsilon` prints the same letter) |
| `\norm{x}`, `\inner{x}{y}`, `x^\top y` | norm (Euclidean without index), inner product |
| `A^\top` | transpose of a matrix |
| `\tr`, `\diag`, `\argmin`, `\argmax`, `\softmax` | operators, always with these macros |
| `\mathcal N(\mu, \sigma^2)`, `\mathcal N(\mu, \Sigma)` | normal distributions, with the variance or the covariance matrix |
| `\mathrm{KL}(p\Vert q)` | Kullback--Leibler divergence |
| `\nabla` | gradient (a vector); a matrix of partial derivatives is called a Jacobian |
| `\odot` | coordinatewise product |

The letters of the second table have one main meaning and a few others. Every chapter
says which one it uses; a chapter that changes a letter of an earlier chapter announces it.

| Symbol | Main meaning | Other meanings |
|---|---|---|
| `n`; `x_i`, `y_i` | number of examples; input and target of example `i` | `n`: size of a matrix, a layer, a sequence; number of nodes in Part XI (`N` in ch. 62, 63) |
| `X` | random variable | matrix of the features of the nodes in Part XI |
| `d` | number of features, dimension | `D` in ch. 5, 7 and `p` in ch. 3, 10, 17 for the number of features; degree `d_i` of a node in Part XI |
| `K` | number of classes | kernel in ch. 20 (written `k` in ch. 26, 27, 30), clusters, negative samples |
| `\theta` | parameters of a model | angle, phase |
| `W`, `w`, `b` | weights and bias | `w`: a word in Part IX |
| `\sigma` | standard deviation | sigmoid, singular value `\sigma_i`, activation function in Part XI |
| `\eta` | learning rate | `\eta(x)` above, natural parameter |
| `\lambda` | weight of a penalty | eigenvalue, multiplier |
| `\mu` | mean | multiplier in ch. 26, 27; smallest curvature in ch. 38; eigenvalue in ch. 19 and Part XI |
| `L` | number of layers | smoothness constant in ch. 38 (`\beta` in ch. 6); Laplacian `L = D - A` in Part XI |
| `P` | distribution | transition matrix `D^{-1}A` in Part XI |
| `V` | size of the vocabulary (Part IX) | right singular vectors, covariance matrix in ch. 17, set of nodes in Part XI |
| `x_j` | coordinate `j` of `x`, when `x` is one point | example `j`: the text says it |

Matrices are plain capitals and vectors plain letters. Data matrices are bold
(`\mathbf X`) in Parts I to III, so that they are not read as random
variables; vectors are bold in ch. 61, 63, 64, 66 and 67, where a plain letter
is a node or an entry.

A vector has a column, it is not one: write "the columns of $V$ are those of
the vectors $v_1, v_2$", and "the vectors $v_i$ are orthogonal", not "the
columns are orthogonal vectors". In `Ax` and `x^\top y` the letter stands for the
column of the vector.

## Writing

- Explain before formalizing: motivation, then definition, then result and
  proof, then a worked example with numbers.
- Prose over bullet lists; lists only for genuinely parallel items.
- Every claim is either proved, derived, or attributed to a reference.
- Figures are drawn in TikZ/pgfplots; data for plots are computed, not
  sketched by hand, when they are meant to be read quantitatively.
- Network architectures are drawn with the macros of `preamble/nndraw.tex`:
  `\nnbox{name}{x}{w}{h}{d}{colour}{label}` draws a feature map as a box
  (thickness for channels, height and depth for the spatial size) and
  `\nnarrow{from}{to}` connects two boxes.
