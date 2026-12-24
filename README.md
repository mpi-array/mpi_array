# `mpi_array`

<!-- start badges -->

[![PyPI](https://img.shields.io/pypi/v/mpi-ndarray)](https://pypi.org/project/mpi-ndarray/)
[![CI](https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml/badge.svg)](https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/mpi-array/badge/?version=latest)](https://mpi-array.readthedocs.io/en/latest/?badge=latest)
[![MIT License](https://img.shields.io/github/license/mpi-array/mpi_array)](https://github.com/mpi-array/mpi_array/blob/dev/LICENSE.txt)

<!-- end badges -->

The [mpi_array](https://mpi-array.readthedocs.io/en/latest) Python package splits arrays
between the processes of an [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface)
program. You create and compute with them through the
[numpy.ndarray](https://numpy.org/doc/stable/reference/arrays.ndarray.html) API, as with
NumPy arrays.

The package splits each array between _locales_. A locale is a node by default, whose
processes share their part of the array in memory. The locales exchange elements with
MPI, through [mpi4py](https://mpi4py.readthedocs.io/).

The arrays are
[partitioned global address space](https://en.wikipedia.org/wiki/Partitioned_global_address_space)
(PGAS) arrays. They have one set of indices, which all the processes share, though each
locale holds part of the elements.


## Features

- **Creation as in NumPy:** `empty`, `zeros`, `ones` and `full`, their `_like` forms,
  `array`, `asarray`, `copy`, `eye` and `identity`.
- **Assignment to indices:** `a[10, 10, 10] = 1` and `a[2:10] = 5` set elements, as in
  NumPy. The indices are integers, slices and `...`. The value is a scalar, or an array
  which broadcasts to the selected elements.
- **Reading an element:** `x = a[10, 10, 10]` gives the element to every process, as a
  NumPy scalar.
- **Element-wise computing:** NumPy's ufuncs and the operators apply to the arrays, for
  example `mpi_array.sqrt(a)` and `a + 1`. Each locale computes its own part of the
  result.
- **Distributions:** a _block_ distribution, the default, splits each axis between the
  locales. A _slab_ distribution splits one axis. A _cloned_ array has all its elements
  on every locale.
- **Halos:** the part of a locale can include a _halo_: copies of the elements around it.
  The `update()` method refreshes the halos from the neighbouring locales.
- **Copies between distributions:** `copyto(dst, src)` copies the elements of one array
  to another, which can have another distribution and dtype.
- **Reductions:** `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `any` and `all`
  reduce all the elements, or some of the axes. They are methods, such as `a.sum()`, and
  NumPy functions, such as `numpy.max(a, axis=0)`. Over all the axes, every process gets
  the same NumPy scalar. Over some of them, the result is an array whose locales hold the
  reductions of their parts.

Reading with an index which selects more than one element, such as `a[2:10]`, isn't
implemented yet: it raises `NotImplementedError`. The arrays are C order (row-major) only.
NumPy functions other than the reductions, such as `numpy.cumsum` and `numpy.asarray`,
raise `TypeError`.


## Installation

Install the latest release from [PyPI](https://pypi.org/project/mpi-ndarray/):

```sh
python -m pip install mpi_ndarray
```

Or install the development version, from GitHub:

```sh
python -m pip install "mpi_ndarray @ git+https://github.com/mpi-array/mpi_array.git"
```

Either way, programs import the package as `mpi_array`. On PyPI, its name is
`mpi_ndarray`. PyPI refuses `mpi_array`, as too similar to the name of another
project, `mpiarray`.

The [mpi4py](https://mpi4py.readthedocs.io/) wheels use an installed MPICH or Open MPI,
or an MPI compatible with one of them. For another MPI, build mpi4py from source first.
The [mpi4py installation](https://mpi4py.readthedocs.io/en/stable/install.html) page
gives the details.

```sh
python -m pip install --no-binary=mpi4py mpi4py
```

The package needs:

- Python 3.10 or later;
- [NumPy](https://numpy.org/doc/stable/) 2.0 or later;
- [mpi4py](https://mpi4py.readthedocs.io/) 3.1 or later;
- an MPI implementation of MPI-3 or later, such as
  [Open MPI](https://www.open-mpi.org/), [MPICH](https://www.mpich.org/) or
  [Intel MPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/mpi-library.html);
- [array_split](https://array-split.readthedocs.io/en/latest/) 0.7.0 or later;
- [psutil](https://pypi.org/project/psutil/) 4.3.0 or later.


## Quick start

The following `quickstart.py` script creates an array of zeros and computes with it:

```python
import mpi_array as mpia

# Create a distributed array of zeros: each locale holds part of the elements.
dary = mpia.zeros((100, 100, 100), dtype="uint16")

# Add one to all the elements, in place.
dary += 1

# Ufuncs and operators create new distributed arrays.
roots = mpia.sqrt(dary + 3)

# Check that all the elements equal 2. All the processes get the answer.
assert (roots == 2).all()

# Free the arrays (all the processes call free), or create them in a "with" statement.
roots.free()
dary.free()
```

Run it on one process:

```sh
python quickstart.py
```

or on 8 processes:

```sh
mpirun -n 8 python -m mpi4py quickstart.py
```

It prints nothing when the elements are right, because the `assert` checks them.


## Running

All the processes of a program create the arrays, call their methods and apply ufuncs to
them, in the same order. These calls are _collective_.

- **Launch with `python -m mpi4py`.** An unhandled exception on one process then aborts
  all the processes. Without it, the other processes wait forever for the failed one.
- **Free the arrays** with `free()`, or create them in a `with` statement. The package
  frees a garbage-collected array later: when the processes create another array, once
  all have released it.
- **A ufunc which raises for some elements** raises only on the locales which hold them.
  Integers to negative integer powers are an example. The processes of the other locales
  carry on.
- **Open MPI 4.1 without RDMA** fails with `MPI_ERR_WIN`. Set the environment variable
  `MPI4PY_RC_THREAD_LEVEL=serialized` to avoid that. _RDMA_ (remote direct memory access)
  lets a process copy the memory of another without its help.

  Without RDMA, for example over TCP, Open MPI does these copies with its `osc/pt2pt`
  component. That component doesn't support the `MPI_THREAD_MULTIPLE` thread level,
  which mpi4py requests by default.
- **On clusters, don't add `--oversubscribe`** to the `mpirun` of Open MPI in batch jobs.
  Under PBS, it put all the processes of a two-node job on one node.


## Documentation

The documentation is at [readthedocs.org](https://readthedocs.org):

> https://mpi-array.readthedocs.io/en/latest

and at GitHub Pages:

> https://mpi-array.github.io/mpi_array/

The changes in each release are in
[CHANGELOG.md](https://github.com/mpi-array/mpi_array/blob/dev/CHANGELOG.md).

To build the documentation from the source, with the HTML in `docs/_build/html`, run:

```sh
python -m pip install ".[docs]"
python -m sphinx -b html docs/source docs/_build/html
```


## Testing

Run the tests, the [unittest](https://docs.python.org/3/library/unittest.html) test cases
and the [doctest](https://docs.python.org/3/library/doctest.html) examples, on one
process:

```sh
python -m mpi_array.tests
```

or on 8 processes:

```sh
mpirun -n 8 python -m mpi4py -m mpi_array.tests
```

Each test has a time limit, `MPI_ARRAY_TEST_TIMEOUT` seconds (300 by default). A test which
hangs makes every process print its stack trace and exit.

From the source tree, the following command runs the tests on 1, 2, 4 and 8 processes. It
prints a summary:

```sh
python utils/run_mpi_tests.py
```

It also checks that programs which end with arrays allocated exit without hanging. They
end normally or with an unhandled exception, see `mpi_array/exit_scenarios.py`.

The tests run in [GitHub Actions](https://github.com/mpi-array/mpi_array/actions/workflows/ci.yml),
with MPICH and Open MPI.


## Related work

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


## Source code

The source is at GitHub:

> https://github.com/mpi-array/mpi_array

Clone it with:

```sh
git clone https://github.com/mpi-array/mpi_array.git
```


## License

See [LICENSE.txt](https://github.com/mpi-array/mpi_array/blob/dev/LICENSE.txt) for the
terms and conditions of use, and a DISCLAIMER OF ALL WARRANTIES.
