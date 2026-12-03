
"""
helper functions for selecting which MO indices should be
1. ACTIVE
2. ENVIRONMENT
to defined embedded SCF objects.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias

import numpy
from numpy.typing import ArrayLike, NDArray

import nbed.backend as backend

if TYPE_CHECKING:
    from pyscf import gto, scf

logger = logging.getLogger(__name__)

# Annotations describe the NumPy (CPU) case: with the GPU backend these arrays are
# CuPy arrays of the same shape and dtype.
FloatArray: TypeAlias = NDArray[numpy.float64]
IndexArray: TypeAlias = NDArray[numpy.intp]


##################################################################################
###### how to select active and environment orbitals (NOT an active space!) ######
###################################################p###############################

def lowdin_populations(mol, mo_coeff, atom_indices, drop_core_1s=True):
    """Fraction of every MO sitting on each target atom.

    Symmetrically orthogonalises the AO basis with S^(1/2) so the squared
    coefficients form a genuine partition of the orbital, then sums them over
    the AOs of each atom.

    Args:
        mol: Molecule supplying the overlap matrix and AO layout.
        mo_coeff: ``(nao, nmo)`` MO coefficients in the AO basis.
        atom_indices: 0-based indices of the target atoms.
        drop_core_1s: Exclude 1s AOs of elements beyond helium.

    Returns:
        Tuple of ``per_atom`` with shape ``(n_targets, nmo)`` and ``total``
        with shape ``(nmo,)``, the summed target-atom character of each MO.

    Raises:
        IndexError: If an atom index is outside the molecule.
        ValueError: If an atom has no AOs left after dropping cores.
    """
    ovlp = backend.xp.asarray(mol.intor("int1e_ovlp"))
    mo_coeff = backend.xp.asarray(mo_coeff)
    
    evals, evecs = backend.xp.linalg.eigh(ovlp)
    s_half = (evecs * backend.xp.sqrt(backend.xp.clip(evals, 0.0, None))) @ evecs.T
    c_orth = s_half @ mo_coeff

    ao_slices = mol.aoslice_by_atom()
    ao_labels = mol.ao_labels()

    per_atom = []
    for index in atom_indices:
        if not 0 <= index < mol.natm:
            raise IndexError(
                f"atom index {index} is outside the molecule, "
                f"which has {mol.natm} atoms"
            )
        # a 1s is only core beyond helium; for H and He it is the valence shell
        has_core = mol.atom_charge(index) > 2
        aos = [
            mu
            for mu in range(ao_slices[index, 2], ao_slices[index, 3])
            if not (drop_core_1s and has_core and " 1s" in ao_labels[mu])
        ]
        if not aos:
            raise ValueError(
                f"atom {index} has no AOs left after dropping cores; "
                "pass drop_core_1s=False"
            )
        per_atom.append(backend.xp.einsum("mi,mi->i", c_orth[aos], c_orth[aos]))

    per_atom = backend.xp.array(per_atom)
    return per_atom, per_atom.sum(axis=0)


def orbital_spread(mol, mo_coeff):
    """Spatial extent sqrt(<r^2> - <r>^2) of each MO, in Bohr.

    Tells a compact valence antibonding orbital apart from a diffuse
    Rydberg-like one, which matters because both can score highly on the target
    atoms. In a large basis, valence orbitals come out several times tighter
    than the median virtual.

    Args:
        mol: Molecule supplying the dipole and r^2 integrals.
        mo_coeff: ``(nao, nmo)`` MO coefficients.

    Returns:
        Array of RMS spreads in Bohr; larger means more diffuse.
    """
    dip = backend.xp.asarray(mol.intor("int1e_r").reshape(3, mol.nao, mol.nao))
    r2  = backend.xp.asarray(mol.intor("int1e_r2"))
    r_exp = backend.xp.einsum("mi,xmn,ni->xi", mo_coeff, dip, mo_coeff)
    r2_exp = backend.xp.einsum("mi,mn,ni->i", mo_coeff, r2, mo_coeff)
    return backend.xp.sqrt(backend.xp.maximum(r2_exp - backend.xp.einsum("xi,xi->i", r_exp, r_exp), 0.0))


def describe_orbital(mol, atom_indices, per_atom, index, cutoff=0.05):
    """Render one orbital's atom composition as a readable string.

    Args:
        mol: Molecule used to look up element symbols.
        atom_indices: 0-based target atom indices, matching ``per_atom`` rows.
        per_atom: ``(n_targets, nmo)`` populations.
        index: 0-based MO index.
        cutoff: Only report atoms above this population.

    Returns:
        A string like ``"O0:0.52 C2:0.08"``, or an empty string if no atom
        clears the cutoff.
    """
    return " ".join(
        f"{mol.atom_symbol(atom)}{atom}:{per_atom[row, index]:.2f}"
        for row, atom in enumerate(atom_indices)
        if per_atom[row, index] > cutoff
    )


def select_act_env_space(mf, atom_indices, n_occ_active, n_vir_active=None,
                        mo_coeff=None, drop_core_1s=True, max_spread=None):
    """Partition a mean field into a fragment on given atoms and its environment.

    Occupied and virtual orbitals are ranked separately by target-atom
    population, so a strongly localised high virtual beats a weakly localised
    one nearer the frontier.

    Args:
        mf: Converged mean-field object with ``mo_coeff`` and ``mo_occ``.
        atom_indices: 0-based indices of the atoms defining the fragment.
        n_occ_active: How many occupied orbitals to assign to the fragment.
            This fixes the subsystem electron count.
        n_vir_active: How many virtuals to add to the fragment block, which
            fixes the CAS size for a post-embedding solver. Defaults to
            ``n_occ_active``.
        mo_coeff: Orbitals to partition, defaulting to ``mf.mo_coeff``. Pass
            localised orbitals here to get a cleaner fragment/environment
            split; the rotation must stay within the occupied and virtual
            blocks separately, so that ``mf.mo_occ`` still describes column
            ``i``, and it must be unitary, so that the total density is
            unchanged.
        drop_core_1s: Exclude core 1s AOs from the population.
        max_spread: Reject orbitals more diffuse than this, in Bohr.

    Returns:
        active_idxs (array): The indices of the active spatial orbitals.
        env_idxs (array): The indices of the environment spatial orbitals.
        population (array): The summed target-atom character of each MO.
        spread (array): Spatial extent of each MO, in Bohr. Larger value means more diffuse.

    Raises:
        ValueError: If the occupations are fractional, or if either half has
            too few eligible orbitals.
    """
    mol = mf.mol
    mo_coeff = backend.xp.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
    if mo_coeff.ndim == 3:
        raise ValueError(
            "unrestricted orbitals are not supported; "
            "pass a restricted (RHF/ROHF/RKS) mean field"
        )

    mo_occ = backend.xp.asarray(mf.mo_occ)
    if not backend.xp.allclose(mo_occ, backend.xp.rint(mo_occ)):
        raise ValueError(
            "fractional occupations: embedding needs an integer number of "
            "electrons on each subsystem"
        )
    mo_occ = backend.xp.rint(mo_occ).astype(int)

    n_vir_active = n_occ_active if n_vir_active is None else n_vir_active
    
    _, population = lowdin_populations(mol, mo_coeff, atom_indices, drop_core_1s)
    spread = orbital_spread(mol, mo_coeff)

    eligible = backend.xp.ones_like(population, dtype=bool)
    if max_spread is not None:
        eligible &= spread <= max_spread

    occ_pool = backend.xp.where((mo_occ > 0) & eligible)[0]
    vir_pool = backend.xp.where((mo_occ == 0) & eligible)[0]
    if len(occ_pool) < n_occ_active or len(vir_pool) < n_vir_active:
        raise ValueError(
            f"asked for {n_occ_active} occupied and {n_vir_active} virtual "
            f"orbitals but only {len(occ_pool)} and {len(vir_pool)} are "
            "eligible; relax max_spread or shrink the fragment"
        )
    
    pick_occ = backend.xp.sort(occ_pool[backend.xp.argsort(-population[occ_pool])[:n_occ_active]])
    pick_vir = backend.xp.sort(vir_pool[backend.xp.argsort(-population[vir_pool])[:n_vir_active]])
    active_idxs = backend.xp.concatenate([pick_occ, pick_vir])
    env_idxs = backend.xp.setdiff1d(backend.xp.arange(mo_coeff.shape[1]), active_idxs)
    return active_idxs, env_idxs, population, spread


##################################################################################
############### SPADE partitioning and ACE-of-SPADE along a path ################
##################################################################################


@dataclass(frozen=True, slots=True)
class SpadePartition:
    """A SPADE partition of a restricted mean field.

    Attributes:
        active_idxs: Indices of the occupied fragment orbitals in :attr:`mo_coeff`.
        env_idxs: Indices of every other orbital: the occupied environment and all
            virtuals.
        mo_coeff: ``(nao, nmo)`` orbitals whose occupied block is the SPADE rotation of
            the input; virtual columns are unchanged. Pass this to ``EmbedSCF``.
        singular_values: SPADE singular values of the occupied orbitals, descending.
        n_act_occ: Number of occupied orbitals given to the fragment.

    Raises:
        ValueError: If the index sets overlap, ``n_act_occ`` is not positive or the
            singular values are not a 1-D array.
    """

    active_idxs: IndexArray
    env_idxs: IndexArray
    mo_coeff: FloatArray = field(repr=False)
    singular_values: FloatArray
    n_act_occ: int

    def __post_init__(self) -> None:
        """Reject inconsistent partitions."""
        if len(backend.xp.intersect1d(self.active_idxs, self.env_idxs)):
            raise ValueError("active and environment indices overlap")
        if self.n_act_occ < 1:
            raise ValueError(f"n_act_occ must be positive, got {self.n_act_occ}")
        if backend.xp.ndim(self.singular_values) != 1:
            raise ValueError("singular_values must be a 1-D array")


def _fragment_aos(mol: gto.Mole, atom_indices: Sequence[int]) -> list[int]:
    ao_slices = mol.aoslice_by_atom()
    aos: list[int] = []
    for index in atom_indices:
        if not 0 <= index < mol.natm:
            raise IndexError(
                f"atom index {index} is outside the molecule, "
                f"which has {mol.natm} atoms"
            )
        aos.extend(range(ao_slices[index, 2], ao_slices[index, 3]))
    return aos


def spade_singular_values(
    mf: scf.hf.SCF,
    atom_indices: Sequence[int],
    mo_coeff: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """SPADE singular values and rotation of the occupied orbitals.

    The occupied orbitals are symmetrically orthogonalised with ``S^(1/2)`` and the
    rows belonging to the AOs of ``atom_indices`` are decomposed, following
    Claudino and Mayhall, J. Chem. Theory Comput. 15, 1053 (2019).

    Args:
        mf: Converged restricted mean field.
        atom_indices: 0-based indices of the fragment atoms, in any order.
        mo_coeff: Orbitals to use instead of ``mf.mo_coeff``.

    Returns:
        Tuple ``(sigma, c_occ_rotated)``: the singular values, padded with zeros to
        the number of occupied orbitals, and the rotated occupied orbitals ordered
        to match them.
    """
    mol = mf.mol
    mo_coeff = backend.xp.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
    if mo_coeff.ndim == 3:
        raise ValueError(
            "unrestricted orbitals are not supported; "
            "pass a restricted (RHF/RKS) mean field"
        )
    mo_occ = backend.xp.asarray(mf.mo_occ)
    if backend.xp.any(mo_occ == 1):
        raise NotImplementedError("SPADE is only implemented for closed shells")
    c_occ = mo_coeff[:, mo_occ > 0]

    ovlp = backend.xp.asarray(mol.intor("int1e_ovlp"))
    evals, evecs = backend.xp.linalg.eigh(ovlp)
    s_half = (evecs * backend.xp.sqrt(backend.xp.clip(evals, 0.0, None))) @ evecs.T
    rows = (s_half @ c_occ)[_fragment_aos(mol, atom_indices)]
    _, sigma, vt = backend.xp.linalg.svd(rows)
    n_occ = c_occ.shape[1]
    sigma_full = backend.xp.zeros(n_occ)
    sigma_full[: len(sigma)] = sigma
    return sigma_full, c_occ @ vt.T


def largest_gap(sigma: ArrayLike) -> int:
    """Number of orbitals before the largest drop in ``sigma``.

    A single value, or values that are all equal (the fragment owns every orbital),
    give ``len(sigma)``.
    """
    sigma = backend.xp.asarray(sigma)
    if len(sigma) == 1:
        return 1
    gaps = sigma[:-1] - sigma[1:]
    if backend.xp.allclose(gaps, 0.0):
        return len(sigma)
    return int(backend.xp.argmax(gaps)) + 1


def spade_partition(
    mf: scf.hf.SCF,
    atom_indices: Sequence[int],
    n_act_occ: int | None = None,
    mo_coeff: FloatArray | None = None,
) -> SpadePartition:
    """Partition a closed-shell mean field into a fragment and environment by SPADE.

    SPADE partitions the occupied orbitals only. Every virtual is labelled
    environment, which in ``EmbedSCF`` affects nothing but column bookkeeping:
    virtuals carry no density. Choose the fragment's virtual space after embedding,
    with ``cas_space.concentric_localization``, ``cas_space.select_cas_by_mp2_no``
    or ``cas_space.cas_columns_excluding_env``.

    Args:
        mf: Converged restricted, closed-shell mean field.
        atom_indices: 0-based indices of the fragment atoms.
        n_act_occ: Number of occupied fragment orbitals. Defaults to the largest
            gap in the singular values; pass the value from :func:`ace_of_spade` to
            keep the partition consistent along a reaction path.
        mo_coeff: Orbitals to use instead of ``mf.mo_coeff``.

    Returns:
        A :class:`SpadePartition`.

    Raises:
        ValueError: For unrestricted orbitals or an impossible orbital count.
        NotImplementedError: For open shells.
    """
    mo_coeff = backend.xp.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
    sigma, c_occ_rot = spade_singular_values(mf, atom_indices, mo_coeff)
    n_occ = c_occ_rot.shape[1]
    if n_act_occ is None:
        n_act_occ = largest_gap(sigma)
    if not 0 < n_act_occ <= n_occ:
        raise ValueError(f"n_act_occ must be in [1, {n_occ}], got {n_act_occ}")

    mo_occ = backend.xp.asarray(mf.mo_occ)
    occ = backend.xp.where(mo_occ > 0)[0]

    c_new = mo_coeff.copy()
    c_new[:, occ] = c_occ_rot
    active_idxs = occ[:n_act_occ].astype(backend.xp.intp)
    env_idxs = backend.xp.setdiff1d(
        backend.xp.arange(c_new.shape[1]), active_idxs).astype(backend.xp.intp)
    return SpadePartition(
        active_idxs=active_idxs,
        env_idxs=env_idxs,
        mo_coeff=c_new,
        singular_values=sigma,
        n_act_occ=int(n_act_occ),
    )


@dataclass(frozen=True, slots=True)
class OccupationFit:
    """Fermi-like fit of one structure's SPADE singular values.

    The squared singular values behave like occupations,
    ``sigma_i^2 = 1 / (1 + exp(beta (i - m)))`` with ``i`` the 1-based orbital index,
    so ``m`` is where an orbital is half on the fragment and ``1 / beta`` is the width
    of the transition.

    Attributes:
        beta: Steepness of the transition, positive.
        m: Orbital coordinate at which ``sigma^2 = 1/2``.
    """

    beta: float
    m: float

    @property
    def steepest(self) -> float:
        """Orbital coordinate at which the singular values fall fastest.

        ``-d sigma / d i = (beta / 2) u / (1 + u)^1.5`` with ``u = exp(beta (i - m))``,
        the derivative of the square root of the Fermi function, peaks at ``u = 2``.
        """
        return self.m + math.log(2.0) / self.beta


def fit_occupations(sigma: ArrayLike) -> OccupationFit | None:
    """Fit ``sigma_i^2 = 1 / (1 + exp(beta (i - m)))`` in closed form.

    The model is linear after a transform: ``log(1 / sigma_i^2 - 1) = beta i - beta m``,
    so ``beta`` and ``m`` follow from a weighted linear least-squares fit, with no
    starting guess, bounds or iteration. The weights ``(sigma^2 (1 - sigma^2))^2`` make
    this the first-order equivalent of least squares on the occupations themselves:
    the transform stretches errors by ``1 / (sigma^2 (1 - sigma^2))``. Orbitals with
    ``sigma^2`` of exactly 0 or 1 carry no information about the transition and have
    zero weight; values within round-off of them get a correspondingly tiny one.

    Args:
        sigma: SPADE singular values, descending, one per occupied orbital.

    Returns:
        The fit, or ``None`` when fewer than two orbitals lie strictly inside the
        transition or the fitted values do not decrease (``beta <= 0``).
    """
    occ = numpy.asarray(
        sigma.get() if hasattr(sigma, "get") else sigma, dtype=numpy.float64) ** 2
    index = numpy.arange(1, len(occ) + 1, dtype=numpy.float64)
    inside = (occ > 0.0) & (occ < 1.0)
    if inside.sum() < 2:
        return None
    occ, index = occ[inside], index[inside]
    logit = numpy.log((1.0 - occ) / occ)
    weight = (occ * (1.0 - occ)) ** 2
    index_mean = numpy.average(index, weights=weight)
    logit_mean = numpy.average(logit, weights=weight)
    spread = float(numpy.sum(weight * (index - index_mean) ** 2))
    if spread == 0.0:
        return None
    beta = float(numpy.sum(weight * (index - index_mean) * (logit - logit_mean)) / spread)
    if not beta > 0.0:
        return None
    return OccupationFit(beta=beta, m=float(index_mean - logit_mean / beta))


@dataclass(frozen=True, slots=True)
class ACEResult:
    """Outcome of :func:`ace_of_spade`.

    Attributes:
        n_act_occ: Occupied fragment orbitals to use at every structure.
        peaks: Orbital coordinate of the steepest fall in the singular values at each
            structure, within the range spanned by its gaps.
        mo_max_average: Mean of :attr:`peaks`.
        singular_values: SPADE singular values at each structure.
        fallback: Whether each structure fell back to its largest gap.
        fits: The occupation fit at each structure, ``None`` where it fell back.

    Raises:
        ValueError: If the per-structure fields differ in length.
    """

    n_act_occ: int
    peaks: tuple[float, ...]
    mo_max_average: float
    singular_values: tuple[FloatArray, ...] = field(repr=False)
    fallback: tuple[bool, ...] = ()
    fits: tuple[OccupationFit | None, ...] = ()

    def __post_init__(self) -> None:
        """Reject per-structure fields of different lengths."""
        lengths = {len(self.peaks), len(self.singular_values), len(self.fallback),
                   len(self.fits)}
        if len(lengths) != 1:
            raise ValueError(
                "peaks, singular_values, fallback and fits need one entry per structure")


def ace_peak(sigma: ArrayLike) -> tuple[float, OccupationFit | None]:
    """Where one structure's singular values fall fastest, on the orbital axis.

    Fits the occupations with :func:`fit_occupations`; the fitted gaps
    ``Delta sigma`` are then the derivative of the square root of a Fermi function,
    as in Kolodzeiski and Stein, J. Chem. Theory Comput. 19, 6643 (2023), and their
    maximum is :attr:`OccupationFit.steepest`. Gap ``i`` (between orbitals ``i`` and
    ``i + 1``) sits at ``i + 1/2`` on this axis, so a clean gap after orbital ``n``
    gives a peak near ``n + 1/2``. The maximum is taken over the gaps that exist, i.e.
    the peak is kept within ``[1.5, n_occ - 0.5]``.

    Args:
        sigma: SPADE singular values, descending.

    Returns:
        Tuple ``(position, fit)``. Without a usable fit (``fit`` is ``None``) the
        position is SPADE's largest gap, ``largest_gap(sigma) + 1/2``.
    """
    values = numpy.asarray(sigma.get() if hasattr(sigma, "get") else sigma,
                           dtype=numpy.float64)
    fit = fit_occupations(values)
    if fit is None or len(values) < 2:
        return largest_gap(values) + 0.5, None
    return min(max(fit.steepest, 1.5), len(values) - 0.5), fit


def ace_of_spade(
    mfs: Sequence[scf.hf.SCF],
    atom_indices: Sequence[int],
    mo_coeffs: Sequence[FloatArray | None] | None = None,
) -> ACEResult:
    """Consistent fragment size along a reaction path (ACE-of-SPADE).

    Kolodzeiski and Stein, J. Chem. Theory Comput. 19, 6643 (2023):

    1. run SPADE at every structure;
    2. fit its singular values with :func:`fit_occupations` (closed form), whose
       gaps are the derivative of the square root of a Fermi function;
    3. find where each fit falls fastest (:func:`ace_peak`), average over the
       structures and round down.

    A clean, unchanging gap after orbital ``n`` gives peaks near ``n + 1/2`` and so
    ``n``, SPADE's own choice. Where the singular values change gradually the
    result can differ from SPADE's largest gap; that is the point, since it is the
    same at every structure. Pass the result to :func:`spade_partition` as
    ``n_act_occ``.

    Args:
        mfs: Converged restricted, closed-shell mean fields along the path.
        atom_indices: 0-based fragment atoms, the same at every structure.
        mo_coeffs: Optional orbitals to use instead of each ``mf.mo_coeff``.

    Returns:
        An :class:`ACEResult`.

    Raises:
        ValueError: If the structures differ in basis size or electron count, or
            ``mo_coeffs`` has the wrong length.
    """
    if not mfs:
        raise ValueError("ace_of_spade needs at least one structure")
    shapes = {(numpy.asarray(mf.mo_coeff).shape,
               int((numpy.asarray(mf.mo_occ) > 0).sum()))
              for mf in mfs}
    if len(shapes) != 1:
        raise ValueError(
            "every structure must have the same number of AOs, MOs and occupied "
            f"orbitals; got {sorted(shapes)}"
        )
    coeffs: Sequence[FloatArray | None] = (
        [None] * len(mfs) if mo_coeffs is None else mo_coeffs)
    if len(coeffs) != len(mfs):
        raise ValueError("mo_coeffs needs one entry per structure")

    sigmas: list[FloatArray] = []
    peaks: list[float] = []
    fits: list[OccupationFit | None] = []
    for mf, c in zip(mfs, coeffs, strict=True):
        sigma, _ = spade_singular_values(mf, atom_indices, c)
        position, fit = ace_peak(sigma)
        if fit is None:
            logger.warning("ACE-of-SPADE fell back to the largest gap for a structure")
        sigmas.append(sigma)
        peaks.append(position)
        fits.append(fit)

    average = float(numpy.mean(peaks))
    n_occ = shapes.pop()[1]
    n_act = min(max(math.floor(average), 1), n_occ)
    return ACEResult(
        n_act_occ=n_act,
        peaks=tuple(peaks),
        mo_max_average=average,
        singular_values=tuple(sigmas),
        fallback=tuple(fit is None for fit in fits),
        fits=tuple(fits),
    )
