from __future__ import annotations


__copyright__ = """
Copyright (C) 2012 Andreas Kloeckner
Copyright (C) 2018 Alexandru Fikl
Copyright (C) 2020 Isuru Fernando
"""

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import enum
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Iterator, Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
from typing_extensions import override

import loopy as lp
from pymbolic.mapper.dependency import DependencyMapper
from pytools import T, memoize_method
from pytools.tag import Tag, tag_dataclass

import sumpy.symbolic as sym
from sumpy.array_context import PyOpenCLArrayContext, make_loopy_program


if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from optype.numpy import Array2D
    from pyvkfft.opencl import VkFFTApp

    import pyopencl
    from arraycontext import ArrayContext
    from pymbolic.primitives import ExpressionNode, Variable
    from pymbolic.typing import Expression
    from pyopencl.array import Array as CLArray
    from pyopencl.typing import WaitList

    from sumpy.assignment_collection import SymbolicAssignmentCollection
    from sumpy.expansion import ExpansionBase
    from sumpy.kernel import KernelArgument, ScalarKernel

logger = logging.getLogger(__name__)


__doc__ = """
Tools
=====

.. autofunction:: to_complex_dtype
.. autofunction:: is_obj_array_like
.. autoclass:: OrderedSet

Multi-index Helpers
-------------------

.. autofunction:: add_mi
.. autofunction:: mi_factorial
.. autofunction:: binomial
.. autofunction:: mi_increment_axis
.. autofunction:: mi_set_axis
.. autofunction:: mi_power

Symbolic Helpers
----------------

.. autofunction:: add_to_sac
.. autofunction:: gather_arguments
.. autofunction:: gather_source_arguments
.. autofunction:: gather_loopy_arguments
.. autofunction:: gather_loopy_source_arguments

.. autoclass:: ScalingAssignmentTag
.. autoclass:: KernelComputation
.. autoclass:: KernelCacheMixin

.. autofunction:: reduced_row_echelon_form
.. autofunction:: nullspace

.. class:: KernelLike
    See below.

.. autodata:: KernelLike
    :no-index:

FFT
---

.. autofunction:: fft
.. autofunction:: fft_toeplitz_upper_triangular
.. autofunction:: matvec_toeplitz_upper_triangular

.. autoclass:: FFTBackend
    :members:
.. autofunction:: loopy_fft
.. autofunction:: get_opencl_fft_app
.. autofunction:: run_opencl_fft

Profiling
---------

.. autofunction:: get_native_event
.. autoclass:: ProfileGetter
.. autoclass:: ProfilingEvent
    :members:
    :undoc-members:
.. autoclass:: AggregateProfilingEvent
    :show-inheritance:
    :members:
    :undoc-members:
.. autoclass:: MarkerBasedProfilingEvent
    :show-inheritance:
    :members:
    :undoc-members:

References
----------

.. class:: DTypeLike

    See :data:`numpy.typing.DTypeLike`.
"""


KernelLike: TypeAlias = "ScalarKernel | ExpansionBase"


# {{{ multi_index helpers

def add_mi(mi1: Sequence[int], mi2: Sequence[int]) -> tuple[int, ...]:
    # NOTE: these are used a lot and `tuple([])` is faster
    return tuple([mi1i + mi2i for mi1i, mi2i in zip(mi1, mi2, strict=True)])


def sub_mi(mi1: Sequence[int], mi2: Sequence[int]) -> tuple[int, ...]:
    # NOTE: these are used a lot and `tuple([])` is faster
    return tuple([mi1i - mi2i for mi1i, mi2i in zip(mi1, mi2, strict=True)])


def mi_factorial(mi: Sequence[int]) -> int:
    import math
    result = 1
    for mi_i in mi:
        result *= math.factorial(mi_i)
    return result


def binomial(n: int | ExpressionNode, k: int) -> int | ExpressionNode:
    import math
    return math.prod(n-j for j in range(k)) // math.factorial(k)


def mi_increment_axis(
        mi: Sequence[int], axis: int, increment: int
        ) -> tuple[int, ...]:
    new_mi = list(mi)
    new_mi[axis] += increment
    return tuple(new_mi)


def mi_set_axis(mi: Sequence[int], axis: int, value: int) -> tuple[int, ...]:
    new_mi = list(mi)
    new_mi[axis] = value
    return tuple(new_mi)


def mi_power(
        vector: Sequence[sym.Expr], mi: Sequence[int],
        evaluate: bool = True) -> sym.Expr:
    result = sym.sympify(1)
    for mi_i, vec_i in zip(mi, vector, strict=True):
        if mi_i == 1:
            result *= vec_i
        elif evaluate:
            result *= vec_i**mi_i
        else:
            result *= sym.unevaluated_pow(vec_i, mi_i)
    return result


def mi_derivative(
        expr: sym.Expr, x: sym.Matrix, mi: Sequence[int]
    ) -> sym.Expr:
    result = expr
    for i, n in enumerate(mi):
        result = result.diff(x[i], n)

    return result


def add_to_sac(sac: SymbolicAssignmentCollection | None, expr: sym.Expr):
    if sac is None:
        return expr

    from numbers import Number
    if isinstance(expr, Number | sym.Number | sym.Symbol):
        return expr

    name = sac.assign_temp("temp", expr)
    return sym.Symbol(name)

# }}}


# {{{ get variables

def get_all_variables(expr: Expression) -> AbstractSet[Variable]:
    return cast("AbstractSet[Variable]", DependencyMapper()(expr))

# }}}


def build_matrix(op, dtype=None, shape=None):
    dtype = dtype or op.dtype
    from pytools import ProgressBar
    shape = shape or op.shape
    _rows, cols = shape
    pb = ProgressBar("matrix", cols)
    mat = np.zeros(shape, dtype)

    try:
        matvec_method = op.matvec
    except AttributeError:
        matvec_method = op.__call__

    for i in range(cols):
        unit_vec = np.zeros(cols, dtype=dtype)
        unit_vec[i] = 1
        mat[:, i] = matvec_method(unit_vec)
        pb.progress()

    pb.finished()

    return mat


def _merge_kernel_arguments(
            dictionary: dict[str, KernelArgument],
            arg: KernelArgument):
    # Check for strict equality until there's a usecase
    if dictionary.setdefault(arg.name, arg) != arg:
        msg = "Merging two different kernel arguments {} and {} with the same name"
        raise ValueError(msg.format(arg.loopy_arg, dictionary[arg.name].loopy_arg))


def gather_arguments(kernel_likes: Sequence[KernelLike]):
    result: dict[str, KernelArgument] = {}
    for knl in kernel_likes:
        for arg in knl.get_args():
            _merge_kernel_arguments(result, arg)

    return sorted(result.values(), key=lambda arg: arg.name)


def gather_source_arguments(kernel_likes: Sequence[KernelLike]):
    result: dict[str, KernelArgument] = {}
    for knl in kernel_likes:
        for arg in [*knl.get_args(), *knl.get_source_args()]:
            _merge_kernel_arguments(result, arg)

    return sorted(result.values(), key=lambda arg: arg.name)


def gather_loopy_arguments(kernel_likes: Sequence[KernelLike]):
    return [arg.loopy_arg for arg in gather_arguments(kernel_likes)]


def gather_loopy_source_arguments(kernel_likes: Sequence[KernelLike]):
    return [arg.loopy_arg for arg in gather_source_arguments(kernel_likes)]


# {{{  KernelComputation

@tag_dataclass
class ScalingAssignmentTag(Tag):
    pass


class KernelComputation(ABC):
    """Common input processing for kernel computations.

    .. autoattribute:: name
    .. autoattribute:: target_kernels
    .. autoattribute:: source_kernels
    .. autoattribute:: strength_usage
    .. autoattribute:: strength_count

    .. automethod:: get_kernel
    """

    name: str
    target_kernels: tuple[ScalarKernel, ...]
    source_kernels: tuple[ScalarKernel, ...]
    value_dtypes: tuple[np.dtype[Any], ...]

    strength_usage: tuple[int, ...]
    strength_count: int

    def __init__(self,
            target_kernels: Sequence[ScalarKernel],
            source_kernels: Sequence[ScalarKernel],
            strength_usage: Sequence[int] | None = None,
            value_dtypes: Sequence[DTypeLike] | DTypeLike | None = None,
            name: str | None = None) -> None:
        """
        :arg target_kernels: list of :class:`~sumpy.kernel.ScalarKernel` instances,
            with :class:`sumpy.kernel.AxisTargetDerivative` as
            the outermost kernel wrappers, if present.
        :arg source_kernels: list of :class:`~sumpy.kernel.ScalarKernel` instances
            with :class:`~sumpy.kernel.DirectionalSourceDerivative` as the
            outermost kernel wrappers, if present.
        :arg strength_usage: list of integers indicating which expression
            uses which density. This implicitly specifies the
            number of density arrays that need to be passed.
            Default: all kernels use the same density.
        """

        # {{{ process value_dtypes

        if value_dtypes is None:
            value_dtypes = []
            for knl in target_kernels:
                if knl.is_complex_valued:
                    value_dtypes.append(np.dtype(np.complex128))
                else:
                    value_dtypes.append(np.dtype(np.float64))

        if isinstance(value_dtypes, str) or not isinstance(value_dtypes, Sequence):
            value_dtypes = [np.dtype(value_dtypes)] * len(target_kernels)
        value_dtypes = tuple(np.dtype(vd) for vd in value_dtypes)

        # }}}

        # {{{ process strength_usage

        if strength_usage is None:
            strength_usage = list(range(len(source_kernels)))

        if len(source_kernels) != len(strength_usage):
            raise ValueError("exprs and strength_usage must have the same length")
        strength_count = max(strength_usage)+1

        # }}}

        self.source_kernels = tuple(source_kernels)
        self.target_kernels = tuple(target_kernels)
        self.value_dtypes = value_dtypes
        self.strength_usage = tuple(strength_usage)
        self.strength_count = strength_count

        self.name = name or self.default_name

    @property
    def nresults(self) -> int:
        return len(self.target_kernels)

    @property
    @abstractmethod
    def default_name(self) -> str:
        pass

    def get_kernel_scaling_assignments(self) -> Sequence[lp.Assignment]:
        import loopy as lp
        return [
                lp.Assignment(id=f"knl_{i}_scaling",
                    assignee=f"knl_{i}_scaling",
                    expression=sym.to_pymbolic(
                        kernel.get_global_scaling_const()
                    ),
                    temp_var_type=lp.Optional(dtype),
                    tags=frozenset([ScalingAssignmentTag()]))
                for i, (kernel, dtype) in enumerate(
                    zip(self.target_kernels, self.value_dtypes, strict=True))]

    @abstractmethod
    def get_kernel(self) -> lp.TranslationUnit:
        pass

# }}}


# {{{ OrderedSet

# Source: https://code.activestate.com/recipes/576694-orderedset/
# Author: Raymond Hettinger
# License: MIT

from collections.abc import MutableSet


Link: TypeAlias = "list[Any]"


class OrderedSet(MutableSet[T]):
    end: Link
    map: dict[T, Link]

    def __init__(self, iterable: Iterable[T] | None = None) -> None:
        self.end = end = []
        end += [None, end, end]         # sentinel node for doubly linked list
        self.map = {}                   # key --> [key, prev, next]

        if iterable is not None:
            self |= iterable

    @override
    def __len__(self) -> int:
        return len(self.map)

    @override
    def __contains__(self, key: object) -> bool:
        return key in self.map

    @override
    def add(self, value: T) -> None:
        if value not in self.map:
            end = self.end
            curr = end[1]
            curr[2] = end[1] = self.map[value] = [value, curr, end]

    @override
    def discard(self, value: T) -> None:
        if value in self.map:
            _key, prev, next = self.map.pop(value)
            prev[2] = next
            next[1] = prev

    @override
    def __iter__(self) -> Iterator[T]:
        end = self.end
        curr = end[2]
        while curr is not end:
            yield curr[0]
            curr = curr[2]

    def __reversed__(self) -> Iterator[T]:
        end = self.end
        curr = end[1]
        while curr is not end:
            yield curr[0]
            curr = curr[1]

    @override
    def pop(self, last: bool = True) -> T:
        if not self:
            raise KeyError("set is empty")

        key = self.end[1][0] if last else self.end[2][0]
        self.discard(key)

        return key

    @override
    def __repr__(self) -> str:
        if not self:
            return f"{self.__class__.__name__}()"

        return f"{self.__class__.__name__}({list(self)!r})"

    @override
    def __eq__(self, other: object) -> bool:
        if isinstance(other, OrderedSet):
            return len(self) == len(other) and list(self) == list(other)

        return set(self) == set(other)

# }}}


class KernelCacheMixin(ABC):
    name: str

    @abstractmethod
    def get_cache_key(self) -> tuple[Hashable, ...]:
        ...

    @abstractmethod
    def get_kernel(self, **kwargs: Any) -> lp.TranslationUnit:
        ...

    @abstractmethod
    def get_optimized_kernel(self, **kwargs: Any) -> lp.TranslationUnit:
        ...

    @memoize_method
    def get_cached_kernel(self, **kwargs: Any) -> lp.TranslationUnit:
        from sumpy import CACHING_ENABLED, NO_CACHE_KERNELS, OPT_ENABLED, code_cache

        cache_key = None
        caching_enabled = (
            CACHING_ENABLED
            and not (NO_CACHE_KERNELS and self.name in NO_CACHE_KERNELS))

        if caching_enabled:
            import loopy.version

            from sumpy.version import KERNEL_VERSION
            cache_key = (
                    self.get_cache_key()
                    + tuple(sorted(kwargs.items()))
                    + (loopy.version.DATA_MODEL_VERSION,)
                    + (KERNEL_VERSION,)
                    + (OPT_ENABLED,))

            try:
                result = code_cache[cache_key]
                logger.debug("%s: kernel cache hit [key=%s]", self.name, cache_key)
                return result
            except KeyError:
                pass

        logger.info("%s: kernel cache miss", self.name)
        if caching_enabled:
            logger.info("%s: kernel cache miss [key=%s]", self.name, cache_key)

        from pytools import MinRecursionLimit
        with MinRecursionLimit(3000):
            if OPT_ENABLED:
                knl = self.get_optimized_kernel(**kwargs)
            else:
                knl = self.get_kernel()

        if caching_enabled:
            code_cache.store_if_not_present(cache_key, knl)

        return knl

    @staticmethod
    def _allow_redundant_execution_of_knl_scaling(
                knl: lp.TranslationUnit
            ) -> lp.TranslationUnit:
        from loopy.match import ObjTagged
        return lp.add_inames_for_unused_hw_axes(
                knl, within=ObjTagged(ScalingAssignmentTag()))


KernelCacheWrapper = KernelCacheMixin


def is_obj_array_like(ary: object) -> bool:
    return (
        isinstance(ary, (tuple, list))
        or (isinstance(ary, np.ndarray) and ary.dtype.char == "O")
    )


# {{{ matrices

def reduced_row_echelon_form(
        m: Array2D[Any], atol: float = 0,
    ) -> tuple[Array2D[Any], Sequence[int]]:
    """Calculates a reduced row echelon form of a
    matrix `m`.

    :arg m: a 2D :class:`numpy.ndarray` or a list of lists or a sympy Matrix
    :arg atol: absolute tolerance for values to be considered zero
    :return: reduced row echelon form as a 2D :class:`numpy.ndarray`
             and a list of pivots
    """

    mat = np.array(m, dtype=object)
    nrows = int(mat.shape[0])
    ncols = int(mat.shape[1])

    index = 0
    pivot_cols: list[int] = []
    for i in range(ncols):
        if index == nrows:
            break
        pivot = nrows
        for k in range(index, nrows):
            symbolic = isinstance(mat[k, i], sym.Basic) and not mat[k, i].is_number
            if (symbolic or abs(mat[k, i]) > atol) and pivot == nrows:
                pivot = k
            # If there's a pivot that's close to 1 use that as it avoids
            # having to divide.
            # When checking for a number close to 1, we shouldn't consider
            # symbolic values
            if not symbolic and abs(mat[k, i] - 1) <= atol:
                pivot = k
                break
        if pivot == nrows:
            # no nonzero pivot found, next column
            continue
        if pivot != index:
            mat[[pivot, index], :] = mat[[index, pivot], :]

        pivot_cols.append(i)
        scale = mat[index, i]
        if isinstance(scale, int | sym.Integer):
            scale = int(scale)

        for j in range(ncols):
            elem = mat[index, j]
            if isinstance(scale, int) and isinstance(elem, int | sym.Integer):
                quo = int(elem) // scale
                if quo * scale == elem:
                    mat[index, j] = quo
                    continue
            mat[index, j] = sym.sympify(elem)/scale

        for j in range(nrows):
            if (j == index):
                continue

            scale = mat[j, i]
            if scale != 0:
                mat[j, :] = mat[j, :] - mat[index, :]*scale

        index = index + 1

    return mat, pivot_cols


def nullspace(m: Array2D[Any], atol: float = 0) -> Array2D[Any]:
    """Calculates the nullspace of a matrix `m`.

    :arg m: a 2D :class:`numpy.ndarray` or a list of lists or a sympy Matrix
    :arg atol: absolute tolerance for values to be considered zero
    :return: nullspace of `m` as a 2D :class:`numpy.ndarray`
    """
    mat, pivot_cols = reduced_row_echelon_form(m, atol=atol)
    pivot_cols = list(pivot_cols)
    cols = mat.shape[1]

    free_vars = [i for i in range(cols) if i not in pivot_cols]

    n: list[list[Any]] = []
    for free_var in free_vars:
        vec = [0]*cols
        vec[free_var] = 1
        for piv_row, piv_col in enumerate(pivot_cols):
            for pos in (*pivot_cols[piv_row+1:], free_var):
                if isinstance(mat[piv_row, pos], sym.Integer):
                    vec[piv_col] -= int(mat[piv_row, pos])
                else:
                    vec[piv_col] -= mat[piv_row, pos]
        n.append(vec)

    return np.array(n, dtype=object).T

# }}}


# {{{ FFT

# FIXME(pyright): this function can take `ndarrays` and sequences of other types
# as well. The current types are just for uses in `sumpy.expansion.m2l` (same
# for `fft_toeplitz_upper_triangular` and `matvec_toeplitz_upper_triangular`)

def fft(seq: Sequence[sym.Expr],
        inverse: bool = False,
        sac: SymbolicAssignmentCollection | None = None) -> Sequence[sym.Expr]:
    """
    Return the discrete fourier transform of the sequence seq.
    seq should be a python iterable with tuples of length 2
    corresponding to the real part and imaginary part.
    """

    from pymbolic.algorithm import fft as _fft, ifft as _ifft

    def wrap(level: int, expr: sym.Expr) -> sym.Expr:
        if isinstance(expr, np.ndarray):
            res = [wrap(level, a) for a in expr]
            return np.array(res, dtype=object).reshape(expr.shape)
        else:
            return add_to_sac(sac, expr)

    if inverse:
        result = _ifft(
                np.array(seq),
                wrap_intermediate_with_level=wrap,
                complex_dtype=np.complex128)
    else:
        result = _fft(
                np.array(seq),
                wrap_intermediate_with_level=wrap,
                complex_dtype=np.complex128)

    return result.tolist()


def fft_toeplitz_upper_triangular(
            first_row: Sequence[sym.Expr],
            x: Sequence[sym.Expr],
            sac: SymbolicAssignmentCollection | None = None) -> Sequence[sym.Expr]:
    """
    Returns the matvec of the Toeplitz matrix given by
    the first row and the vector x using a Fourier transform
    """
    assert len(first_row) == len(x)
    n = len(first_row)
    v = list(first_row)
    v += [0]*(n-1)

    y = list(reversed(x))
    y += [0]*(n-1)

    v_fft = fft(v, sac=sac)  # pyright: ignore[reportArgumentType]
    x_fft = fft(y, sac=sac)  # pyright: ignore[reportArgumentType]
    res_fft = [add_to_sac(sac, a * b) for a, b in zip(v_fft, x_fft, strict=True)]
    res = fft(res_fft, inverse=True, sac=sac)
    return list(reversed(res[:n]))


def matvec_toeplitz_upper_triangular(
            first_row: Sequence[sym.Expr],
            vector: Sequence[sym.Expr],
        ) -> Sequence[sym.Expr]:
    n = len(first_row)
    assert len(vector) == n

    output: list[sym.Expr] = [sym.sympify(0)] * n
    for row in range(n):
        terms = tuple(first_row[col-row]*vector[col] for col in range(row, n))
        output[row] = sym.Add(*terms)

    return output


to_complex_type_dict: dict[type[Any], type[np.complexfloating]] = {
    np.complex64: np.complex64,
    np.complex128: np.complex128,
    np.float32: np.complex64,
    np.float64: np.complex128,
}


def to_complex_dtype(dtype: DTypeLike) -> np.dtype[np.complexfloating]:
    np_type = np.dtype(dtype).type
    try:
        return np.dtype(to_complex_type_dict[np_type])
    except KeyError as err:
        raise RuntimeError(f"Unknown dtype: {dtype}") from err


def get_native_event(evt: pyopencl.Event | ProfilingEvent) -> pyopencl.Event:
    from pyopencl import Event
    return evt if isinstance(evt, Event) else evt.native_event


@dataclass(frozen=True)
class ProfileGetter:
    """Workalike for :class:`pyopencl.ProfilingInfoGetter`."""
    start: int
    end: int


@dataclass(frozen=True)
class ProfilingEvent:
    """An event generated during profiling.

    This object also provides some compatibility with :class:`pyopencl.Event`.
    """
    native_event: pyopencl.Event

    @property
    def profile(self) -> ProfileGetter:
        raise AttributeError("profile")

    def wait(self) -> None:
        self.native_event.wait()


@dataclass(frozen=True)
class AggregateProfilingEvent(ProfilingEvent):
    """An object to hold a list of events.

    Assumes that the last event waits on all of the previous events.
    """

    events: tuple[ProfilingEvent | pyopencl.Event, ...]

    def __init__(self, events: Sequence[ProfilingEvent | pyopencl.Event]) -> None:
        super().__init__(get_native_event(events[-1]))
        object.__setattr__(self, "events", tuple(events))

    @property
    @override
    def profile(self) -> ProfileGetter:
        total = sum(evt.profile.end - evt.profile.start for evt in self.events)
        end = self.native_event.profile.end
        return ProfileGetter(start=end - total, end=end)


@dataclass(frozen=True)
class MarkerBasedProfilingEvent(ProfilingEvent):
    """An object to hold two marker events."""

    start_event: pyopencl.Event | ProfilingEvent
    end_event: pyopencl.Event | ProfilingEvent

    def __init__(self, *,
                 end_event: pyopencl.Event | ProfilingEvent,
                 start_event: pyopencl.Event | ProfilingEvent) -> None:
        super().__init__(get_native_event(end_event))
        object.__setattr__(self, "end_event", end_event)
        object.__setattr__(self, "start_event", start_event)

    @property
    @override
    def profile(self):
        return ProfileGetter(start=self.start_event.profile.start,
                             end=self.native_event.profile.end)


def loopy_fft(
        n: int,
        *,
        n_batch_dims: int,
        inverse: bool,
        complex_dtype: DTypeLike,
        index_dtype: DTypeLike | None = None,
        name: str | None = None
    ) -> lp.TranslationUnit:
    from math import pi

    from pymbolic import var
    from pymbolic.algorithm import find_factors

    complex_dtype = np.dtype(complex_dtype)

    sign = 1 if not inverse else -1

    m = n
    factors: list[int] = []
    while m != 1:
        N1, m = find_factors(m)  # ruff:ignore[non-lowercase-variable-in-function]
        factors.append(N1)

    nfft = n

    batch_dims = tuple(var(f"j{d}") for d in range(n_batch_dims))

    domains = [
        "{[i]: 0<=i<n}",
        "{[i2]: 0<=i2<n}",
    ]
    domains += [f"{{[j{d}]: 0<=j{d}<Nbatch{d} }}" for d in range(n_batch_dims)]

    x = var("x")
    y = var("y")
    i = var("i")
    i2 = var("i2")
    i3 = var("i3")

    fixed_parameters = {"const": complex_dtype.type(sign*(-2j)*pi/n), "n": int(n)}

    index = (*batch_dims, i2)
    insns = [
        "exp_table[i] = exp(const * i) {id=exp_table}",
        lp.Assignment(
            assignee=x[index],
            expression=y[index],
            id="copy",
            happens_after=frozenset(["exp_table"]),
        ),
    ]

    for ilev, N1 in enumerate(list(reversed(factors))):  # ruff:ignore[non-lowercase-variable-in-function]
        nfft //= N1
        N2 = n // (nfft * N1)  # ruff:ignore[non-lowercase-variable-in-function]
        init_happens_after = "copy" if ilev == 0 else f"update_{ilev-1}"

        temp = var("temp")
        exp_table = var("exp_table")
        i = var(f"i_{ilev}")
        i2 = var(f"i2_{ilev}")
        ifft = var(f"ifft_{ilev}")
        iN1 = var(f"iN1_{ilev}")           # ruff:ignore[non-lowercase-variable-in-function]
        iN1_sum = var(f"iN1_sum_{ilev}")   # ruff:ignore[non-lowercase-variable-in-function]
        iN2 = var(f"iN2_{ilev}")           # ruff:ignore[non-lowercase-variable-in-function]
        table_idx = var(f"table_idx_{ilev}")
        exp = var(f"exp_{ilev}")

        i_batch = (*batch_dims, i)
        i2_batch = (*batch_dims, i2)
        iN_batch = (*batch_dims, ifft + nfft * (iN1 * N2 + iN2))  # ruff:ignore[non-lowercase-variable-in-function]

        insns += [
            lp.Assignment(
                assignee=temp[i],
                expression=x[i_batch],
                id=f"copy_{ilev}",
                happens_after=frozenset([init_happens_after]),
            ),
            lp.Assignment(
                assignee=x[i2_batch],
                expression=0,
                id=f"reset_{ilev}",
                happens_after=frozenset([f"copy_{ilev}"])),
            lp.Assignment(
                assignee=table_idx,
                expression=nfft*iN1_sum*(iN2 + N2*iN1),
                id=f"idx_{ilev}",
                happens_after=frozenset([f"reset_{ilev}"]),
                temp_var_type=lp.Optional(np.uint32)),
            lp.Assignment(
                assignee=exp,
                expression=exp_table[table_idx % n],
                id=f"exp_{ilev}",
                happens_after=frozenset([f"idx_{ilev}"]),
                within_inames=frozenset({x.name for x in
                    [*batch_dims, iN1_sum, iN1, iN2]}),
                temp_var_type=lp.Optional(complex_dtype)),
            lp.Assignment(
                assignee=x[iN_batch],
                expression=(x[iN_batch]
                    + exp * temp[ifft + nfft * (iN2*N1 + iN1_sum)]),
                id=f"update_{ilev}",
                happens_after=frozenset([f"exp_{ilev}"])),
        ]

        domains += [
            f"[ifft_{ilev}]: 0<=ifft_{ilev}<{nfft}",
            f"[iN1_{ilev}]: 0<=iN1_{ilev}<{N1}",
            f"[iN1_sum_{ilev}]: 0<=iN1_sum_{ilev}<{N1}",
            f"[iN2_{ilev}]: 0<=iN2_{ilev}<{N2}",
            f"[i_{ilev}]: 0<=i_{ilev}<{n}",
            f"[i2_{ilev}]: 0<=i2_{ilev}<{n}",
        ]

    for idom, dom in enumerate(domains):
        if not dom.startswith("{"):
            domains[idom] = "{" + dom + "}"

    shape = (*[var(f"Nbatch{i}") for i in range(n_batch_dims)], n)
    kernel_data = [
        lp.GlobalArg("x", shape=shape, is_input=False, is_output=True,
            dtype=complex_dtype),
        lp.GlobalArg("y", shape=shape, is_input=True, is_output=False,
            dtype=complex_dtype),
        lp.TemporaryVariable("exp_table", shape=(n,),
            dtype=complex_dtype),
        lp.TemporaryVariable("temp", shape=(n,),
            dtype=complex_dtype),
        ...
    ]

    if n == 1:
        domains = domains[2:]
        index = (*batch_dims, 0)
        insns = [
            lp.Assignment(
                assignee=x[index],
                expression=y[index],
            ),
        ]
        kernel_data = kernel_data[:2]
    elif inverse:
        domains += ["{[i3]: 0<=i3<n}"]
        index = (*batch_dims, i3)
        insns += [
            lp.Assignment(
                assignee=x[index],
                expression=x[index] / n,
                happens_after=frozenset([f"update_{len(factors) - 1}"]),
            ),
        ]

    if name is None:
        name = f"ifft_{n}" if inverse else f"fft_{n}"

    knl = make_loopy_program(
        domains, insns,
        kernel_data=kernel_data,
        name=name,
        fixed_parameters=fixed_parameters,
        index_dtype=index_dtype,
    )

    if batch_dims:
        knl = lp.split_iname(knl, "j0", 32, inner_tag="l.0", outer_tag="g.0")
        knl = lp.add_inames_for_unused_hw_axes(knl)

    knl = lp.preprocess_kernel(knl)
    return lp.linearize(knl)


@enum.unique
class FFTBackend(enum.Enum):
    """Supported FFT backends."""

    PYVKFFT = enum.auto()
    """FFT backend based on the vkFFT library."""
    LOOPY = enum.auto()
    """FFT backend based on :mod:`loopy` used as a fallback."""


def _get_fft_backend(queue: pyopencl.CommandQueue) -> FFTBackend:
    import os

    env_backend = os.environ.get("SUMPY_FFT_BACKEND")
    if env_backend:
        env_backend = env_backend.upper()
        if env_backend not in (backends := {v.name for v in FFTBackend}):
            raise ValueError(
                "'SUMPY_FFT_BACKEND' environment variable has an unsupported value: "
                f"{env_backend!r}. Supported backends are: {backends}"
            )

        return FFTBackend[env_backend]

    try:
        import pyvkfft.opencl  # ruff:ignore[unused-import]
    except ImportError:
        warnings.warn("VkFFT not found. FFT runs will use a slower built-in backend.",
                      stacklevel=3)
        return FFTBackend.LOOPY

    from pyopencl import command_queue_properties

    if queue.properties & command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
        warnings.warn(
            "VkFFT does not support out of order queues yet. "
            "Falling back to a slower built-in backend.", stacklevel=3)
        return FFTBackend.LOOPY

    from pyopencl.characterize import get_pocl_version
    pocl_ver = get_pocl_version(queue.device.platform)

    if pocl_ver is not None:
        import platform
        import sys

        if (7,) <= pocl_ver < (7, 2):
            warnings.warn(
                "PoCL 7.0/7.1 miscompiles VkFFT. "
                "See https://github.com/pocl/pocl/issues/2069 for details. "
                "Falling back to a slower built-in backend.", stacklevel=3)
            return FFTBackend.LOOPY

        if sys.platform == "darwin" and platform.machine() == "x86_64":
            warnings.warn(
                "PoCL crashes on some VkFFT kernels on MacOS. "
                "See https://github.com/inducer/sumpy/issues/129. "
                "Falling back to slower implementation.", stacklevel=3)
            return FFTBackend.LOOPY

    return FFTBackend.PYVKFFT


def get_opencl_fft_app(
        actx: ArrayContext,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
        inverse: bool = False,
        backend: FFTBackend | None = None,
    ) -> lp.TranslationUnit | VkFFTApp:
    """Setup an object for FFT computations.

    :arg backend: if not provided, it will be automatically determined from the
        given *actx*. A known faster backend will be preferred. This will first
        check the ``SUMPY_FFT_BACKEND`` environment.
    """
    assert isinstance(actx, PyOpenCLArrayContext)
    assert dtype.type in (np.float32, np.float64, np.complex64, np.complex128)

    if backend is None:
        backend = _get_fft_backend(actx.queue)

    if backend == FFTBackend.LOOPY:
        return loopy_fft(
            shape[-1],
            n_batch_dims=len(shape) - 1,
            inverse=inverse,
            complex_dtype=dtype.type)
    elif backend == FFTBackend.PYVKFFT:
        from pyvkfft.opencl import VkFFTApp
        app = VkFFTApp(
            shape=shape, dtype=dtype,  # pyright: ignore[reportArgumentType]
            queue=actx.queue, ndim=1, inplace=False, r2c=dtype.kind == "f")
        return app
    else:
        raise RuntimeError(f"Unsupported FFT backend {backend}")


def run_opencl_fft(
        actx: ArrayContext,
        app: lp.TranslationUnit | VkFFTApp,
        input_array: CLArray,
        *,
        inverse: bool = False,
        wait_for: WaitList | None = None,
        n: int | None = None,
    ) -> tuple[pyopencl.Event | MarkerBasedProfilingEvent, CLArray]:
    """Runs an FFT on input_array and returns a :class:`MarkerBasedProfilingEvent`
    that indicate the end and start of the operations carried out and the output
    vector.
    Only supports in-order queues.

    A real-to-complex FFT returns shape
    ``(*input_array.shape[:-1], input_array.shape[-1] // 2 + 1)``, and its
    complex-to-real inverse returns ``(*input_array.shape[:-1], n)``, where *n*
    is the length of the forward FFT's input.
    """
    assert isinstance(actx, PyOpenCLArrayContext)
    if wait_for is None:
        wait_for = []

    if isinstance(app, lp.TranslationUnit):
        evt, outputs = app(actx.queue, y=input_array, wait_for=wait_for)
        return (evt, outputs["x"])

    from pyvkfft.opencl import VkFFTApp
    if isinstance(app, VkFFTApp):
        import arraycontext.impl.pyopencl.taggable_cl_array as tga
        import pyopencl as cl

        queue = actx.queue
        if queue.device.platform.name == "NVIDIA CUDA":
            # NVIDIA OpenCL gives wrong event profile values with wait_for
            # Not passing wait_for will wait for all events queued before
            # and therefore correctness is preserved if it's the same queue
            for evt in wait_for:
                if evt.command_queue != queue:
                    raise RuntimeError(
                        "different queues not supported with NVIDIA CUDA")
            start_evt = cl.enqueue_marker(queue)
        else:
            start_evt = cl.enqueue_marker(queue, wait_for=wait_for[:])

        # VkFFT writes every entry of its output, so zero-filled arrays are not needed.
        if app.inplace:
            raise RuntimeError("inplace FFT is not supported by pyvkfft")

        if app.r2c:
            if inverse:
                # After the real-to-complex FFT, n is needed for the inverse FFT.
                if n is None:
                    raise ValueError("n must be supplied for inverse FFTs")
                output_array = tga.empty(
                    queue, (*input_array.shape[:-1], n),
                    dtype=np.finfo(input_array.dtype).dtype,
                    allocator=actx.allocator)
            else:
                output_array = tga.empty(
                    queue, (*input_array.shape[:-1], input_array.shape[-1] // 2 + 1),
                    dtype=to_complex_dtype(input_array.dtype),
                    allocator=actx.allocator)
        else:
            # FIXME: All very imperative. FFT functionality should move into the actx?
            output_array = tga.empty(
                queue, input_array.shape, input_array.dtype,
                allocator=actx.allocator)

        meth = app.ifft if inverse else app.fft
        meth(input_array, output_array, queue=queue)

        if queue.device.platform.name == "NVIDIA CUDA":
            end_evt = cl.enqueue_marker(queue)
        else:
            end_evt = cl.enqueue_marker(queue, wait_for=[start_evt])
        output_array.add_event(end_evt)

        return (
            MarkerBasedProfilingEvent(end_event=end_evt, start_event=start_evt),
            output_array)

    raise RuntimeError(f"unsupported FFT backend: {type(app)}")

# }}}


# vim: fdm=marker
