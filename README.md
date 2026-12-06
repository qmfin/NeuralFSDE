# Neural Fractional Stochastic Differential Equations

Code for the NeurIPS 2026 paper *Neural Fractional Stochastic Differential Equations*
by Yongxin Yang and Timothy Hospedales
([OpenReview](https://openreview.net/forum?id=jqQXTnJOCO), [PDF](https://openreview.net/pdf?id=jqQXTnJOCO)).

A Neural FSDE is a Caputo fractional stochastic differential equation whose drift and diffusion
are neural networks and whose fractional order is learned. `nfsde.py` implements its
Euler-Maruyama scheme and the discrete adjoint method, which gives the exact gradients of the
scheme with respect to the initial state, the network parameters and the fractional order with
O(N) memory for N steps. The other scripts run the experiments of the paper.

## Citation

```bibtex
@inproceedings{yang2026neural,
  title     = {Neural Fractional Stochastic Differential Equations},
  author    = {Yang, Yongxin and Hospedales, Timothy},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=jqQXTnJOCO}
}
```

## Repository layout

```
nfsde.py          Caputo FSDE: Euler-Maruyama scheme and discrete adjoint (Section 3)
toy_sanity.py, benchmark.py, alpha_init_sensitivity.py, verify_adjoint_sympy.py
                  Section 4.1 and Appendix A
numerics/         Appendix B
covid19/          Section 4.2 and Appendix C (COVID-19)
option/           Section 4.3 and Appendix D (option pricing)
```

## Getting started

Python 3.10 with PyTorch 2.5.1 (CUDA 12.1), managed by [`uv`](https://docs.astral.sh/uv/):

```
uv sync
uv run python toy_sanity.py
```

## Reproducing the paper

See [REPRODUCE.md](REPRODUCE.md): the data each experiment needs (the data are not distributed with the code),
the commands, and the output field and statistic that give every table, figure and number of the paper.

## License

MIT (see `LICENSE`).
