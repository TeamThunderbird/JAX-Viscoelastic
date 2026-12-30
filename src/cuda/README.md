# CUDA Backend

This directory contains the custom CUDA kernels used to accelerate
the following operations in the solver:

- Symmetric tensor eigendecomposition
- Matrix exponential
- Log-conformation constitutive source terms
- Quadratic weighted least-squares reconstruction
- Gradient and Hessian evaluation
- Face-to-cell summation
- Diffusion operators
- Gauss gradient operators

The kernels are integrated into JAX through FFI, operate in double
precision (FP64), and retain automatic differentiation compatibility.
