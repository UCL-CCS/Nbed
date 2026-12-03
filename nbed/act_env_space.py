
"""
helper functions for selecting which MO indices should be
1. ACTIVE
2. ENVIRONMENT
to defined embedded SCF objects.
"""
from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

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
PeakConvention: TypeAlias = Literal["maximum", "fit_parameter"]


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
        active_idxs: Indices of the fragment orbitals in :attr:`mo_coeff`, occupied
            first.
        env_idxs: Indices of the environment orbitals.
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
    n_vir_active: int = 0,
    mo_coeff: FloatArray | None = None,
) -> SpadePartition:
    """Partition a closed-shell mean field into a fragment and environment by SPADE.

    Args:
        mf: Converged restricted, closed-shell mean field.
        atom_indices: 0-based indices of the fragment atoms.
        n_act_occ: Number of occupied fragment orbitals. Defaults to the largest
            gap in the singular values; pass the value from :func:`ace_of_spade` to
            keep the partition consistent along a reaction path.
        n_vir_active: How many virtuals to label as fragment, chosen by their
            Lowdin population on the fragment atoms. Only the labelling changes:
            virtuals carry no density. Truncate the embedded virtual space with
            ``cas_space.concentric_localization`` instead.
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
    vir = backend.xp.where(mo_occ == 0)[0]
    if n_vir_active > len(vir):
        raise ValueError(f"asked for {n_vir_active} virtuals but only {len(vir)} exist")

    c_new = mo_coeff.copy()
    c_new[:, occ] = c_occ_rot
    _, population = lowdin_populations(mf.mol, c_new, atom_indices)
    pick_vir = backend.xp.sort(
        vir[backend.xp.argsort(-population[vir])[:n_vir_active]])
    active_idxs = backend.xp.concatenate([occ[:n_act_occ], pick_vir]).astype(
        backend.xp.intp)
    env_idxs = backend.xp.setdiff1d(
        backend.xp.arange(c_new.shape[1]), active_idxs).astype(backend.xp.intp)
    return SpadePartition(
        active_idxs=active_idxs,
        env_idxs=env_idxs,
        mo_coeff=c_new,
        singular_values=sigma,
        n_act_occ=int(n_act_occ),
    )


def _ace_fit_function(
    i: FloatArray, amplitude: float, beta: float, mo_max: float
) -> FloatArray:
    """Scaled first derivative of the square root of a Fermi function.

    The paper's form (Kolodzeiski & Stein) without ``amplitude`` integrates to 2 over
    ``i``, while singular-value gaps sum to at most 1, so its height and width
    cannot both follow the data; the free amplitude makes the fit well posed.
    """
    x = numpy.exp(numpy.clip(beta * (i - mo_max), -700, 700))
    return amplitude * beta * x / (1 + x) ** 1.5


@dataclass(frozen=True, slots=True)
class ACEResult:
    """Outcome of :func:`ace_of_spade`.

    Attributes:
        n_act_occ: Occupied fragment orbitals to use at every structure.
        peaks: Fitted peak position (1-based MO index) at each structure.
        mo_max_average: Mean of :attr:`peaks`.
        singular_values: SPADE singular values at each structure.
        fallback: Whether each structure fell back to its largest gap.

    Raises:
        ValueError: If the per-structure fields differ in length.
    """

    n_act_occ: int
    peaks: tuple[float, ...]
    mo_max_average: float
    singular_values: tuple[FloatArray, ...] = field(repr=False)
    fallback: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        """Reject per-structure fields of different lengths."""
        lengths = {len(self.peaks), len(self.singular_values), len(self.fallback)}
        if len(lengths) != 1:
            raise ValueError(
                "peaks, singular_values and fallback need one entry per structure")


def ace_peak(
    sigma: ArrayLike, peak: PeakConvention = "maximum"
) -> tuple[float, bool]:
    """Peak of the ACE-of-SPADE fit to one structure's singular-value gaps.

    Fits ``Delta sigma(i) = sigma_i - sigma_(i+1)``, i the 1-based index of the last
    orbital before the gap, with
    ``A beta exp(beta (i - MO_max)) / (1 + exp(beta (i - MO_max)))^1.5``, following
    Kolodzeiski and Stein, J. Chem. Theory Comput. 19, 6643 (2023). The amplitude
    ``A`` is an addition to the printed form; see :func:`_ace_fit_function`.

    Args:
        sigma: SPADE singular values, descending.
        peak: ``"maximum"`` returns the maximum of the fitted curve, which lies at
            ``MO_max + ln(2) / beta``; ``"fit_parameter"`` returns ``MO_max`` itself,
            which the paper describes as the peak position.

    Returns:
        Tuple ``(position, fell_back)``. With fewer than three gaps, or when the fit
        fails, the position is the largest-gap index and ``fell_back`` is True.
    """
    from scipy.optimize import curve_fit

    if peak not in ("maximum", "fit_parameter"):
        raise ValueError(f"unknown peak convention {peak!r}")
    values = numpy.asarray(
        sigma.get() if hasattr(sigma, "get") else sigma, dtype=numpy.float64)
    gap_index = float(largest_gap(values))
    gaps = values[:-1] - values[1:]
    if len(gaps) < 3:
        return gap_index, True
    i = numpy.arange(1, len(gaps) + 1, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = curve_fit(
                _ace_fit_function, i, gaps,
                p0=(max(gaps.max(), 1e-3) / 0.385, 1.0, gap_index),
                bounds=([0.0, 1e-6, 0.0], [numpy.inf, numpy.inf, len(gaps) + 1.0]),
                maxfev=20000)
        _, beta, mo_max = (float(v) for v in fit[0])
    except (RuntimeError, ValueError):
        logger.warning("ACE-of-SPADE fit failed; using the largest gap instead")
        return gap_index, True
    if peak == "fit_parameter":
        return float(mo_max), False
    return float(mo_max + numpy.log(2.0) / beta), False


def ace_of_spade(
    mfs: Sequence[scf.hf.SCF],
    atom_indices: Sequence[int],
    peak: PeakConvention = "maximum",
    mo_coeffs: Sequence[FloatArray | None] | None = None,
) -> ACEResult:
    """Consistent fragment size along a reaction path (ACE-of-SPADE).

    Runs SPADE at every structure, fits each structure's singular-value gaps with
    :func:`ace_peak` and averages the peak positions. The fragment at every
    structure is the first ``round(average)`` orbitals: with the gap index of
    :func:`ace_peak` a single sharp gap after orbital ``n`` fits to a peak within half
    an orbital of ``n``, so this reduces to SPADE's largest gap when the gap is clear
    and unchanging. The fit function rises as ``exp(beta x)`` but decays as
    ``exp(-beta x / 2)``, so gaps that rise gradually and then stop abruptly fit to a
    peak up to one orbital below SPADE's choice. Pass the result to
    :func:`spade_partition` as ``n_act_occ``.

    Args:
        mfs: Converged restricted, closed-shell mean fields along the path.
        atom_indices: 0-based fragment atoms, the same at every structure.
        peak: Peak convention, see :func:`ace_peak`.
        mo_coeffs: Optional orbitals to use instead of each ``mf.mo_coeff``.

    Returns:
        An :class:`ACEResult`.

    Raises:
        ValueError: If the structures differ in basis size or electron count.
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
    fallback: list[bool] = []
    for mf, c in zip(mfs, coeffs, strict=True):
        sigma, _ = spade_singular_values(mf, atom_indices, c)
        position, fell_back = ace_peak(sigma, peak)
        if fell_back:
            logger.warning("ACE-of-SPADE fell back to the largest gap for a structure")
        sigmas.append(sigma)
        peaks.append(position)
        fallback.append(fell_back)

    average = float(numpy.mean(peaks))
    n_occ = shapes.pop()[1]
    n_act = int(min(max(int(numpy.floor(average + 0.5)), 1), n_occ))
    return ACEResult(
        n_act_occ=n_act,
        peaks=tuple(peaks),
        mo_max_average=average,
        singular_values=tuple(sigmas),
        fallback=tuple(fallback),
    )
