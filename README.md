# Notes on Machine Learning

A book-length collection of notes written while studying machine learning:
derivations worked out in full, concepts examined from several angles, and
worked examples with numbers — from the statistical foundations of learning to
graph neural networks.

The notes started as about 100 standalone LaTeX documents, Markdown files and
notebooks. They are organised here as a single LaTeX book (11 parts,
67 chapters and three appendices, about 1150 pages, with the solutions of all the exercises), with
the accompanying programs and notebooks, and a companion *Essentials* volume (about 545 pages)
that sums up each chapter.

**[📕 Download the PDF](https://github.com/CL-BZH/ml-notes-book/releases/download/latest/Notes_on_Machine_Learning.pdf)**
· **[📗 Download the Essentials](https://github.com/CL-BZH/ml-notes-book/releases/download/latest/Notes_on_Machine_Learning_Essentials.pdf)**

Both PDFs are rebuilt at every push to `main`.

## Contents

**Part I — Foundations of Statistical Learning**

1. The Statistical Learning Problem
2. Bayes Decision Theory
3. Empirical Risk Minimization
4. Uniform Convergence and the Symmetrization Lemma
5. Generative and Discriminative Models
6. Lipschitz Continuity
7. Measuring Performance

**Part II — Estimation, Inference and Sampling**

8. Estimators and Sampling Distributions
9. Limit Theorems and Statistical Inference
10. Covariance and Its Estimation
11. Convergence of Events and Probabilities
12. Bayesian Reasoning
13. Monte Carlo Methods
14. The EM Algorithm

**Part III — Linear Algebra, Geometry and Calculus**

15. Adjoints, Projections and Least Squares
16. The Singular Value Decomposition
17. Principal Component Analysis
18. Matrix Factorization
19. The Geometry of the Gradient
20. Reproducing Kernel Hilbert Spaces

**Part IV — Loss Functions, Likelihood and Output Units**

21. Entropy, Cross-Entropy and Maximum Likelihood
22. Output Distributions and Their Losses
23. Sigmoid and Softmax Output Units
24. Surrogate Losses for Classification

**Part V — Classical Models**

25. The Perceptron
26. Support Vector Machines
27. Support Vector Methods for Regression and Novelty Detection
28. Decision Trees
29. Ensembles: Bagging, Random Forests and AdaBoost
30. Gradient Boosting
31. Dynamic Time Warping
32. Linear Time Series Models
33. Decomposition and Forecasting

**Part VI — Neural Networks: Fundamentals and Training**

34. Feedforward Neural Networks
35. Activation Functions and Initialization
36. Backpropagation in Multilayer Perceptrons
37. Computational Graphs
38. Optimization Algorithms for Training
39. Normalization Layers
40. Dropout

**Part VII — Convolutional Networks and Computer Vision**

41. Convolution and Image Filtering
42. Convolutional Layers
43. Classic CNN Architectures
44. Fully Convolutional Networks and Upsampling
45. Object Detection and Instance Segmentation
46. Transfer Learning

**Part VIII — Recurrent Networks**

47. Recurrent Networks and Backpropagation Through Time
48. Gated Recurrent Networks: LSTM and GRU
49. Bidirectional RNNs and Autoregressive Sequence Models
50. Case Study: Deep Kalman Filters

**Part IX — Language Modeling and Structured Prediction**

51. Bigram Language Models and Softmax Regression
52. A Neural Bigram Model and the Embedding Matrix
53. Word Embeddings
54. Hierarchical Softmax and Huffman Trees
55. Noise-Contrastive Estimation and Negative Sampling
56. Structured Prediction, Hidden Markov Models and the Viterbi Algorithm
57. Conditional Random Fields

**Part X — Contrastive and Self-Supervised Learning**

58. Contrastive Learning and the InfoNCE Loss
59. Self-Supervised Representation Learning in Practice

**Part XI — Machine Learning on Graphs**

60. From Harmonic Functions to Graph Laplacians
61. Graph Laplacians and Spectral Methods
62. Fourier Analysis
63. From the DFT to Graph Neural Networks
64. Node Similarity: Path Counts and Random Walks
65. Semi-Supervised Learning on Graphs
66. Shallow Graph Embedding Methods
67. Graph Autoencoders

**Appendices**

- A. Darboux's Theorem
- B. The Flat Circle ℝ/ℤ
- C. Distributions and Densities
- D. Solutions to the Exercises

## Building the book

Requirements: a TeX Live distribution (2023 or later recommended) with
`latexmk`. The book uses only standard packages (TikZ/PGFPlots, tcolorbox,
nicematrix, witharrows, forest, listings, algorithmicx, cleveref …).

```bash
cd book
make                       # builds main.pdf (≈ 3 latexmk passes)
make chapter CH=chapters/07-cnn-vision/04-fully-convolutional   # one chapter only → chapter.pdf
make essentials            # the Essentials volume → essentials.pdf
make clean
```

### The Essentials volume

`book/essentials.tex` builds a companion volume, *Essentials*: chapter by
chapter, what to retain from the book (definitions, results, methods, the
proofs worth knowing as their idea, classic examples, pitfalls, and the
exercises that train each skill), with a few figures where a picture makes
a result easier to remember. Each item carries from zero to three stars
(core, working knowledge, recognise, reference), and each box points to the
number and page of the corresponding item of the book. The volume reads
the book's `main.aux`, so build the book first. Its chapter files are in
`book/essentials/`, one per chapter and appendix of the book.

A GitHub Actions workflow (`.github/workflows/build-book.yml`) compiles both
volumes at every push to `main` and publishes the two PDFs in the release
[latest](https://github.com/CL-BZH/ml-notes-book/releases/tag/latest). Pushing
a version tag (`git tag v2.0 && git push origin v2.0`) also publishes them as a
release of that version. The PDFs are not stored in the repository.

## Repository layout

```
book/
  main.tex              entry point of the book
  chapters.tex          list of parts and chapters (\include)
  preamble/             packages, shared macros, visual style, drawings of networks
  frontmatter/          preface
  chapters/<part>/      one .tex file per chapter (all the figures are drawn in LaTeX)
  backmatter/           solutions to the exercises
  essentials.tex        entry point of the Essentials (style in essentials-style.tex)
  essentials/<part>/    one .tex file per chapter of the book
  STYLE.md              conventions: structure of a chapter, boxes, notation
code/
  backpropagation/      a two-layer network trained with hand-written backpropagation (and Adam)
  em-three-coin/        EM for the three-coin model vs. direct maximum likelihood
  graph-embeddings/     graph factorization on the six-node example; SDNE on the karate club graph (NumPy)
  activation-init/      scale of the pre-activations with depth (He / LeCun initialization)
  dtw/                  dynamic time warping, with the checks of the chapter
notebooks/              Bayesian reasoning, Gibbs sampling (matrix factorization), SVD, convolutions,
                        softmax regression for a bigram model
```

### Writing conventions for chapters

Each chapter file is wrapped in `\begin{notechapter} … \end{notechapter}`,
which opens a TeX group: macros and colours defined
at the top of a chapter stay local to that chapter. The boxes are those of `book/STYLE.md`. Labels are prefixed with
the chapter slug (e.g. `\label{svd:eq:rank1}`) so that chapters can be
combined without clashes. Inside a chapter, `\chapterappendix` replaces
`\appendix`.

## Code and notebooks

```bash
pip install -r code/requirements.txt
python code/backpropagation/main.py
python code/em-three-coin/em_eval.py
python code/activation-init/init_scale.py
python code/dtw/dtw.py
python code/graph-embeddings/gf_running_example.py --seeds 0 1 2 3 4 5 6 7
python code/graph-embeddings/sdne_karate.py --coords
jupyter lab notebooks/
```

## Licence

No licence has been chosen yet. Until one is added, the default copyright
applies (others may read the repository but not reuse its content). For
written material, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
is a common choice; for the code, MIT.
