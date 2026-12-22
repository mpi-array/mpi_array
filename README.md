# `mpi_array`

<!-- start long description -->
<!-- start badges -->

[![CI](https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml/badge.svg)](https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/mpi-array/badge/?version=latest)](https://mpi-array.readthedocs.io/en/latest/?badge=latest)
[![MIT License](https://img.shields.io/github/license/mpi-array/mpi_array)](https://github.com/mpi-array/mpi_array/blob/dev/LICENSE.txt)

<!-- end badges -->

The [mpi_array](https://mpi-array.readthedocs.io/en/latest) python package provides
a [numpy.ndarray](https://numpy.org/doc/stable/reference/arrays.ndarray.html) API to a
[Partitioned Global Address Space](https://en.wikipedia.org/wiki/Partitioned_global_address_space)
array which utilizes
[MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface)
(via [mpi4py](https://mpi4py.readthedocs.io/)) for parallelism.


## Quick Start Example

The following `quickstart.py` script creates a zero-initialised array and
performs some element-wise operations:

```python
import mpi_array as mpia

# Creates a zero-initialised PGAS (distributed) array,
# the elements are apportioned to the MPI processes.
dary = mpia.zeros((100, 100, 100), dtype="uint16")

# Add one to all elements of the array (in-place ufunc).
dary += 1

# Ufuncs create new distributed arrays.
roots = mpia.sqrt(dary + 3)

# Collective check (all processes) that all elements equal 2.
assert (roots == 2).all()

# Arrays hold MPI windows, free them (collectively) when done,
# or create them in a "with" statement.
roots.free()
dary.free()
```

Indexing and slice assignment (e.g. `dary[10:20] = 8`) are not implemented yet
and raise `NotImplementedError`.

The `quickstart.py` script can be executed serially
(single process) as:

```sh
python quickstart.py
```

or in parallel (using 8 processes) as:

```sh
mpirun -n 8 python -m mpi4py quickstart.py
```

(`python -m mpi4py` makes an unhandled exception on one process abort all processes.)


## Running

All the processes of a program create (and free) the arrays, and call the functions
and ufuncs of the arrays, in the same order: these are collective operations.
Launch programs with `python -m mpi4py`, so that an unhandled exception on one process
aborts all the processes, rather than leaving the others waiting for it.

- Free the arrays when they are no longer needed (`free()`), or create them in
  a `with` statement. The memory of an array which is garbage collected is released
  later, at the creation of another array after all the processes have released it.
- A ufunc which raises for some elements (e.g. integers to negative integer powers)
  raises on the processes of the locales which have those elements only, the other
  processes carry on.
- With Open MPI 4.1 without RDMA (e.g. over TCP, or shared memory where single copy
  isn't permitted), the one-sided communication of the arrays fails with `MPI_ERR_WIN`:
  Open MPI's `osc/pt2pt` component doesn't support the `MPI_THREAD_MULTIPLE` thread
  level which mpi4py requests by default. Request a lower one, e.g. with the environment
  variable `MPI4PY_RC_THREAD_LEVEL=serialized`.
- On clusters, don't add `--oversubscribe` to Open MPI's `mpirun` in batch jobs: under
  PBS it put all the processes of a two node job on one node.


## Related Work

Related distributed array (PGAS) implementations with python API:

- [Global Arrays](https://hpc.pnl.gov/globalarrays/)
  ([ga at github](https://github.com/GlobalArrays/ga)) with
  [ga4py](https://github.com/GlobalArrays/ga4py) python
  API and [GAiN](https://hpc.pnl.gov/globalarrays/papers/scipy11_gain.pdf)
  numpy API
- [DistArray](https://distarray.readthedocs.io/en/latest/)
- [pnumpy](https://github.com/pletzer/pnumpy)
- [Spartan](https://cs.nyu.edu/media/publications/power_russell.pdf)
  ([at github here](https://github.com/spartan-array/spartan))
- [caput.mpiarray](https://caput.readthedocs.io/en/latest/autoapi/caput/mpiarray/index.html)
- [dask.distributed](https://distributed.readthedocs.io/en/latest/)
- [bolt](https://github.com/bolt-project/bolt)
- [distnumpy](https://github.com/distnumpy/distnumpy)

Related parallel array implementations (not PGAS) with python API:

- [Bohrium](https://bohrium.readthedocs.io/)
- [Intel Distribution for Python](https://www.intel.com/content/www/us/en/developer/tools/oneapi/distribution-for-python.html)


## Installation

From the latest source at GitHub:

```sh
python -m pip install "mpi_array @ git+https://github.com/mpi-array/mpi_array.git"
```

The [mpi4py](https://mpi4py.readthedocs.io/) wheels use an installed MPICH or Open MPI
(or an MPI compatible with them). For another MPI implementation, build mpi4py from source
first (see the [mpi4py installation](https://mpi4py.readthedocs.io/en/stable/install.html)):

```sh
python -m pip install --no-binary=mpi4py mpi4py
```


## Requirements

Requires:

- python version >= 3.10,
- [array_split](https://array-split.readthedocs.io/en/latest/) version >= 0.7.0,
- [psutil](https://pypi.org/project/psutil/) >= 4.3.0
- [numpy](https://numpy.org/doc/stable/) version >= 2.0,
- an MPI implementation which supports at least MPI-3 (such as
  [Open MPI](https://www.open-mpi.org/), [MPICH](https://www.mpich.org/) or
  [Intel MPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/mpi-library.html))
- [mpi4py](https://mpi4py.readthedocs.io/) version >= 3.1.


## Testing

Run tests ([unittest](https://docs.python.org/3/library/unittest.html)
test-cases and [doctest](https://docs.python.org/3/library/doctest.html)
docstring test-cases) using:

```sh
python -m mpi_array.tests
```

Run tests with parallelism:

```sh
mpirun -n 8 python -m mpi4py -m mpi_array.tests
```

Launching with `python -m mpi4py` makes an unhandled exception on one rank abort all ranks.
Each test runs with a hang-detection timeout (`MPI_ARRAY_TEST_TIMEOUT` seconds, default 300):
a deadlocked test makes every rank print its stack trace and exit.
From the source tree, run the tests for 1, 2, 4 and 8 processes and print a summary:

```sh
python utils/run_mpi_tests.py
```

This also checks that programs which end while arrays are allocated (normally, or with an
unhandled exception) exit without hanging, see `mpi_array/exit_scenarios.py`.

The tests run in GitHub Actions (with MPICH and Open MPI), at:

> https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml


## Documentation

Latest sphinx generated documentation at [readthedocs.org](https://readthedocs.org):

> https://mpi-array.readthedocs.io/en/latest

and at github *gh-pages*:

> https://mpi-array.github.io/mpi_array/

Sphinx documentation can be built from the source, with the HTML generated
in `docs/_build/html`:

```sh
python -m pip install ".[docs]"
python -m sphinx -b html docs/source docs/_build/html
```


## Latest source code

Source at github:

> https://github.com/mpi-array/mpi_array

clone with:

```sh
git clone https://github.com/mpi-array/mpi_array.git
```


## License information

See the file [LICENSE.txt](https://github.com/mpi-array/mpi_array/blob/dev/LICENSE.txt)
for terms & conditions, for usage and a DISCLAIMER OF ALL WARRANTIES.

<!-- end long description -->
