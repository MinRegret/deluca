# DeLuca

DeLuca is a JAX library for differentiable simulation and control. It includes physics and robotics environments, gradient-based controllers, and benchmarks.

**Research archive.** We no longer maintain this library. We keep the code and examples public so readers can revisit the experiments and reproduce earlier work. The [original source tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) preserves the last research version.

## Using the archive

See the [Python 3.12 setup and test instructions](CONTRIBUTING.md) and the [example notebooks](examples/). The [validation notes](VALIDATION.md) map the controllers to the papers and control book, describe the numerical checks, and explain differences from the published algorithms. The corrected code can give different results from the original experiments.

[Scientific reproducibility](VALIDATION.md#scientific-reproducibility) covers the finite-difference correction in the paper, the feedback fix in DRC and the effect of its new defaults.

## Citation

Paula Gradu, John Hallman, Daniel Suo, Alex Yu, Naman Agarwal, Udaya Ghai, Karan Singh, Cyril Zhang, Anirudha Majumdar, and Elad Hazan.
[Deluca — A Differentiable Control Library: Environments, Methods, and Benchmarking](https://arxiv.org/abs/2102.09968).
NeurIPS 2020 workshop paper, arXiv:2102.09968.

## Related resources

- [Introduction to Online Control](https://www.ehazan.com/control/) by Elad Hazan and Karan Singh
- [Online nonstochastic control tutorials and experiments](https://www.ehazan.com/control/tutorials/#experiments)
- [Iterative learning control experiments](https://github.com/MinRegret/deluca-igpc)
- [Mechanical ventilation experiments](https://github.com/MinRegret/deluca-lung)
- [Google's archived version of DeLuca](https://github.com/google/deluca)

[Apache License 2.0](LICENSE)
