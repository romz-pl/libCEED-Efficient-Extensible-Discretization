# libCEED: Efficient Extensible Discretization

## 1. What libCEED is

[libCEED](https://ceed.exascaleproject.org/software/) is a lightweight C99 library for expressing and applying the linear (and nonlinear) operators that arise in high-order, element-based discretizations of partial differential equations (PDEs). It is developed as part of the Center for Efficient Exascale Discretizations (CEED), one of the co-design centers of the US Department of Energy's Exascale Computing Project (ECP). CEED is a multi-institution effort, and libCEED is its central low-level component.

[libCEED on GitHub](https://github.com/ceed/libceed)

The library does not solve PDEs by itself. It provides a *purely algebraic* description of an operator together with optimized implementations of how to apply that operator to a vector. Higher-level codes (finite element frameworks, solvers, time integrators) call libCEED wherever they would otherwise perform a matrix-vector product with an assembled sparse matrix.

Its stated design goals are:

- **Performance portability**: the same operator description runs efficiently on CPUs and GPUs.
- **Run-time flexibility**: the implementation (reference, optimized, JIT-generated, GPU, and so on) is selected at run time, not compile time.
- **Clean embedding**: it can be dropped into existing applications with little refactoring of their discretization infrastructure.

The repository describes itself as providing fast algebra for element-based discretizations. While the focus is on high-order finite elements and spectral elements, the approach is largely algebraic and therefore applies to any discretization that can be written in the same factored form.

## 2. The problem libCEED addresses

### 2.1 Why assembled sparse matrices stop scaling at high order

For low-order methods (linear or quadratic elements), assembling a global sparse matrix and performing sparse matrix-vector products is a reasonable strategy. The matrix has relatively few nonzeros per row, and the memory traffic is manageable.

At high polynomial order $p$ in $d$ spatial dimensions, the situation changes:

- The number of degrees of freedom per element grows like $(p+1)^d$.
- The dense element matrix has size $(p+1)^d \times (p+1)^d$, so the number of entries per element grows like $(p+1)^{2d}$.
- The global matrix has many more nonzeros per row, so each sparse matrix-vector product becomes memory-bandwidth bound and expensive in both storage and data movement.

On modern hardware, where floating-point throughput has grown much faster than memory bandwidth, this makes assembled matrices a poor choice. The arithmetic intensity is low and the GPU or CPU spends most of its time moving data.

### 2.2 The alternative: partial assembly and matrix-free application

libCEED adopts the approach often called *partial assembly* or *matrix-free* application. Instead of forming the global matrix, it:

1. Stores only the data that cannot be cheaply recomputed (typically quadrature-point data such as Jacobians and material coefficients).
2. Applies the operator as a sequence of smaller operations that exploit the tensor-product structure of the basis.

Memory requirements drop dramatically, and the arithmetic intensity rises, which is exactly what modern accelerators need.

## 3. The mathematical structure

Consider a finite element discretization of a weak form. Find $u$ in a suitable finite-dimensional space such that, for all test functions $v$,

$$
v^T F(u) := \int_\Omega \nabla v \cdot \mathbf{f}_1(u, \nabla u) + v \, f_0(u, \nabla u)\, d\Omega = 0 .
$$

Discretizing this on a mesh of elements, the action of the linear operator $\mathcal{A}$ on a global vector $\mathbf{u}$ can be factored as

$$
\mathcal{A}\,\mathbf{u} = \mathcal{P}^T \, \mathcal{E}^T \, \mathcal{B}^T \, \mathcal{D} \, \mathcal{B} \, \mathcal{E} \, \mathcal{P}\, \mathbf{u},
$$

where each factor has a clear meaning:

| Symbol | libCEED type | Role |
|---|---|---|
| $\mathcal{P}$ | (global-to-local, handled through restriction) | Maps global degrees of freedom to local ones, including boundary handling |
| $\mathcal{E}$ | `CeedElemRestriction` | Gathers the degrees of freedom of each element from the global vector (the "restriction" $\mathcal{E}$) |
| $\mathcal{B}$ | `CeedBasis` | Evaluates the basis functions and/or their derivatives at quadrature points (the "interpolation" and "gradient" maps) |
| $\mathcal{D}$ | `CeedQFunction` (with its quadrature data) | Applies the user-defined pointwise physics at each quadrature point |

Applying $\mathcal{A}$ is therefore a pipeline: restrict, interpolate to quadrature points, apply the pointwise physics, transpose-interpolate back, and scatter-add to the global vector. The key insight is that only the middle factor $\mathcal{D}$ depends on the physics and the mesh geometry in an arbitrary way, and it is applied pointwise, which makes it embarrassingly parallel.

The factored form is also what makes libCEED "algebraic": the same pipeline applies whether the discretization is continuous Galerkin, discontinuous Galerkin, or a mixed formulation, as long as it can be written with these pieces.

## 4. Sum factorization

For tensor-product elements (hexahedra, quadrilaterals, and tensor-product simplices-like constructions), the one-dimensional basis can be applied one direction at a time. This technique, called *sum factorization*, is central to the efficiency of high-order operators.

In three dimensions, the basis evaluation on a tensor-product element can be written as a Kronecker product of one-dimensional matrices,

$$
\mathcal{B} = B_{1D} \otimes B_{1D} \otimes B_{1D},
$$

and applying it to a coefficient array is done as three successive contractions, each one dimension at a time, rather than as one dense multiplication by a matrix of size $(p+1)^{3} \times (p+1)^{3}$.

The cost comparison for one element is:

- Dense element matrix application: roughly $(p+1)^{6}$ operations.
- Sum-factorized application: roughly $(p+1)^{4}$ operations.

For $p = 5$, that is about $4.1 \times 10^{5}$ versus about $1.3 \times 10^{3}$ operations per element, a large difference that grows quickly with $p$. This is why high-order methods are attractive only when they are implemented with sum factorization, and why libCEED's basis abstraction explicitly supports tensor-product structure.

## 5. Core abstractions (the C interface)

The C interface is object-oriented, with one data type per logical object in the decomposition above. The main types are:

- **`Ceed`**: the library context. It is created by selecting a resource string that determines the backend (for example CPU reference, CPU optimized, or CUDA). All other objects are created from a `Ceed`.
- **`CeedVector`**: a vector of scalar values, which may live on the host or on a device. It holds global or local data, quadrature-point data, and so on.
- **`CeedElemRestriction`**: the object $\mathcal{E}$. It encodes which global degrees of freedom belong to each element, and in what order, along with orientation or strides.
- **`CeedBasis`**: the object $\mathcal{B}$. It encodes the interpolation and gradient operators from nodes to quadrature points, either in dense form or in tensor-product (1D) form, and the quadrature rule itself.
- **`CeedQFunction`**: the object $\mathcal{D}$'s physics. It is a user-supplied C function that is evaluated at every quadrature point. It declares its inputs and outputs (their names, sizes, and evaluation mode, such as value, gradient, or weight) and receives them as arrays.
- **`CeedQFunctionContext`**: a small block of parameters (material constants, time step, and so on) passed to the QFunction, usable on the device.
- **`CeedOperator`**: the composition of the above. It links a QFunction with restrictions and bases through named *fields*, and provides the apply operation.
- **`CeedOperatorField`**: connects one QFunction input or output to a restriction, a basis, and a vector.

A typical application workflow is:

1. Create a `Ceed` object with the desired backend.
2. Build the mesh restrictions and bases.
3. Define the QFunction with the physics.
4. Assemble a `CeedOperator` from QFunction and fields.
5. Optionally compute quadrature-point data once (partial assembly), then call apply every time a matrix-vector product is needed.

The separation between *what* the operator is (the algebra) and *how* it is applied (the backend) is the central design principle.

## 6. Pointwise QFunctions

The QFunction is where the physics lives. Its critical property is that it operates on one quadrature point at a time (or a small batch), with no global data dependencies. This makes it:

- Easy to write, since it is ordinary scalar or small-vector code.
- Easy to vectorize, because the same code is applied across many points.
- Easy to fuse with the surrounding basis and restriction operations, which is what the "gen" backends do.

Because the QFunction is user code, libCEED needs a way to run it on accelerators. Depending on the backend, that is handled by compiling the QFunction for the device, by generating and fusing kernels, or by JIT compilation. This is a major source of libCEED's performance portability and also a practical constraint: QFunctions must follow the library's restrictions on what C code may do in the device-callable path.

## 7. Backends

Backends are selected by resource strings passed to `CeedInit`. The naming scheme reflects the hardware target and the implementation strategy. Representative backends include:

| Family | Example resource string | Description |
|---|---|---|
| CPU reference | `/cpu/self/ref/serial` | Straightforward, portable implementation. Useful for correctness and debugging. |
| CPU reference, blocked | `/cpu/self/ref/blocked` | Reference algorithm with blocking over elements. |
| CPU optimized | `/cpu/self/opt/blocked` | Optimized CPU implementation with threading and vectorization. |
| CPU vectorized | `/cpu/self/avx/blocked` | Uses AVX instructions where available. |
| CPU with LIBXSMM | `/cpu/self/xsmm/blocked` | Uses LIBXSMM small-matrix kernels for tensor contractions. |
| CPU memory check | `/cpu/self/ref/memcheck` | Instrumented backend for detecting out-of-bounds access. |
| CUDA reference | `/gpu/cuda/ref` | Generic CUDA implementation. |
| CUDA shared memory | `/gpu/cuda/shared` | Uses shared-memory tensor contractions. |
| CUDA generated | `/gpu/cuda/gen` | Generates and fuses a kernel for the whole operator. Typically the highest-performance GPU path. |
| HIP | `/gpu/hip/ref`, `/gpu/hip/shared`, `/gpu/hip/gen` | Analogous backends for AMD GPUs and HIP-compatible platforms. |
| SYCL | `/gpu/sycl/ref`, `/gpu/sycl/shared`, `/gpu/sycl/gen` | Added in v0.12.0 (November 2023). Targets SYCL-capable devices, built with oneAPI compilers. |
| MAGMA | `/gpu/cuda/magma/*`, `/gpu/hip/magma/*` | Uses the MAGMA dense linear algebra library. Built only when MAGMA is detected. |
| OCCA | (OCCA-based backends) | Uses OCCA for portable kernel generation and JIT compilation. |

Some naming details are worth knowing. The `ref` backends are the simplest and most readable, and they are the right starting point when verifying a new QFunction. The `opt`, `avx`, and `xsmm` CPU variants trade readability for speed. The `gen` GPU backends generate fused kernels and generally give the best performance. Exact availability depends on how the library was built, and the list of backends has grown over time, so the repository documentation is the authoritative reference.

Because some backends use atomic operations (for example `atomicAdd`) to scatter-add contributions, results may differ at the level of floating-point rounding from run to run. The documentation highlights which backends can produce bitwise-reproducible results when configured appropriately.

## 8. Language interfaces

The core library is C99 with no required external dependencies. Bindings exist for:

- **Fortran**, for codes written in Fortran.
- **Python**, distributed as the `libceed` package on PyPI (`pip install libceed`). Releases such as 0.11.0 have published prebuilt wheels for common platforms.
- **Julia**, through the `LibCEED.jl` package.
- **Rust**, through the `libceed` crate on crates.io (version 0.12.0 is referenced in the repository's documentation).

The Python and Rust bindings make prototyping and testing much faster than working directly in C, while the C interface remains the reference for integration into large production codes.

## 9. Ecosystem and integrations

libCEED is most useful as a component inside larger software. Its main integrations are:

- **MFEM**: a finite element library that provides integrated libCEED support. MFEM users can select libCEED-backed operators through configuration, without writing libCEED code themselves. The libCEED paper describes this as one of two main ways to use the library, the other being direct low-level integration.
- **PETSc**: the Portable, Extensible Toolkit for Scientific Computation. Work has gone into connecting libCEED bases with PETSc finite element objects (`PetscFE`), and into using libCEED operators inside PETSc solvers and DMPlex-based workflows.
- **Nek5000 and NekRS**: spectral element codes. The libCEED examples include a Nek5000-based example, and Nek5000 v18.0 or later is required for that integration.
- **Benchmarks and miniapps**: the CEED suite includes benchmark problems (often referred to as bake-off problems, BP1 through BP6) and miniapps such as Laghos, used to compare implementations and hardware. These are part of the broader CEED software suite rather than libCEED alone.
- **Solvers and multigrid**: because libCEED exposes the operator algebraically, it supports research into solvers such as $p$-multigrid, which needs operators at several polynomial orders. This is analogous to how sparse matrix libraries enable algebraic multigrid.

libCEED is also a platform for performance engineering and co-design. The separation of algebra from implementation makes it possible to compare hardware targets and algorithms on identical problem descriptions.

## 10. Build and configuration

The library is built with `make`. Common options include:

- `make` for a default build.
- `make OPT='-O3 -march=skylake-avx512 -ffp-contract=fast'` to specify optimization flags for the host.
- `make AVX=1` or `make AVX=0` to force or disable AVX support. By default the build attempts to detect AVX automatically using GCC-style options. Support for SVE and SME instructions is also detected automatically in recent versions.
- `make OPENMP=1` for host applications that use OpenMP parallelism.
- `SYCL_DIR=...` with `SYCLCXX`, `CC`, and `CXX` set to oneAPI compilers, to enable SYCL backends.
- `MAGMA_DIR` pointing to a MAGMA installation (version 2.5.0 or newer). Each MAGMA installation is built for either CUDA or HIP, not both.
- `OCCA_DIR` pointing to an OCCA installation (version 1.4.0 or newer). By default the Makefile looks for OCCA in `../occa`.
- `MKL=1` to force linking against Intel MKL when `MKLROOT` is not detected. LIBXSMM from the 7 April 2024 development branch or newer is required for the LIBXSMM backends.
- `HIP_DIR` pointing to a chipStar installation, for running HIP code on non-AMD platforms. The Makefile detects chipStar automatically.
- WebAssembly builds are possible through Emscripten (`emmake make ...`).

The test suite produces TAP output and is run through the Makefile. The examples range from standalone C programs in `examples/ceed` to examples built on MFEM, PETSc, and Nek5000.

## 11. Versions and project status

Version history matters because the library has evolved quickly. A few reference points:

- **v0.6** (released around 2020) is described in NIST and related materials as a high-order API library with a common algebraic low-level operator description.
- **v0.11.0** was published as a Python package with prebuilt wheels for multiple Python versions.
- **v0.12.0** (published November 1, 2023) added SYCL backends and derived `CeedBasis` from `PetscFE`, along with internal maintainability updates.

The repository has continued to develop well beyond v0.12, so for the current feature set, backend list, and API, consult the documentation at libceed.org and the release notes in the repository rather than relying on any single snapshot.

## 12. Strengths and limitations

**Strengths**

- Very high performance for high-order operators on modern CPUs and GPUs, due to partial assembly and sum factorization.
- Portability across vendors (NVIDIA, AMD, Intel, and CPUs) without rewriting the physics.
- Minimal dependencies and a small, stable C core that is easy to embed.
- Algebraic design that suits solver research and co-design.
- Multiple language bindings and integrations with established frameworks.

**Limitations and considerations**

- It is a low-level library. Users still need a mesh, a discretization strategy, boundary handling, and a solver, which usually come from a framework such as MFEM or PETSc.
- Performance depends on choosing the right backend for the hardware, and the fastest GPU paths (generated kernels) impose constraints on QFunction code.
- Matrix-free operators do not provide an explicit matrix, so preconditioners that require matrix entries (for example some algebraic multigrid setups) need additional work, such as low-order-refined or assembled surrogates.
- Some backends are non-deterministic, which matters for reproducibility-sensitive work.
- Because the library is evolving, APIs and backend names may change between releases.

## 13. Getting started

A practical path for someone new to libCEED:

1. Build the library with `make` and run the test suite to confirm the installation.
2. Work through the standalone examples in `examples/ceed`, starting with the volume and surface examples that demonstrate the basic workflow.
3. Use a CPU reference backend first to verify correctness of any new QFunction.
4. Move to an optimized CPU backend, and then to a GPU backend that matches your hardware.
5. If you already use MFEM or PETSc, check whether their built-in libCEED support covers your needs before writing low-level code.
6. Consult the user manual at libceed.org for the authoritative API reference and examples.

## 14. Summary

libCEED is a C99 library that describes high-order finite element and spectral element operators in a factored, algebraic form and applies them through run-time selected, performance-portable backends. Its central ideas are partial assembly, which replaces assembled sparse matrices with stored quadrature-point data, and sum factorization, which exploits tensor-product bases to reduce arithmetic cost. Physics is written as pointwise QFunctions that are fused and compiled for CPUs and GPUs. The library is developed under the DOE ECP CEED project, has bindings for Fortran, Python, Julia, and Rust, and is integrated into frameworks such as MFEM and PETSc. It is best understood as an engine for operator application that sits beneath a discretization framework, rather than as a complete PDE solver on its own.
