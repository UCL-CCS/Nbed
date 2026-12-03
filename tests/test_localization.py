"""Tests for SPADE partitioning, ACE-of-SPADE and concentric localization."""

import dataclasses

import numpy as np
import pytest
from conftest import HUZ_SHIFT, MOLECULES, XC, build_mol, global_ks
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pyscf import dft, gto

from nbed.act_env_space import (
    ACEResult,
    OccupationFit,
    SpadePartition,
    ace_of_spade,
    ace_peak,
    largest_gap,
    spade_partition,
    spade_singular_values,
)
from nbed.cas_space import CLSelection, concentric_localization, run_casci
from nbed.emb_scf import EmbedSCF

CLOSED = ["water", "methanol", "formamide", "acetonitrile"]


def spade_embedding(name, basis="sto-3g", mu=1e6):
    """Global KS, SPADE partition and EmbedSCF for a table molecule."""
    mf = global_ks(name, basis)
    part = spade_partition(mf, MOLECULES[name][1])
    emb = EmbedSCF(mf, part.active_idxs, part.env_idxs, part.mo_coeff, mf.mo_occ,
                   mf.get_ovlp(), 4000, mu_val=mu)
    return mf, part, emb


##################################################################################
#################################### SPADE #######################################
##################################################################################


@pytest.mark.parametrize("name", CLOSED)
def test_spade_rotation_keeps_density(name):
    """SPADE only rotates the occupied block, so the density and virtuals are kept."""
    mf = global_ks(name)
    part = spade_partition(mf, MOLECULES[name][1])
    S = mf.get_ovlp()
    C = part.mo_coeff
    assert np.allclose(C.T @ S @ C, np.eye(C.shape[1]), atol=1e-10)
    assert np.allclose(mf.make_rdm1(mo_coeff=C, mo_occ=mf.mo_occ), mf.make_rdm1())
    vir = mf.mo_occ == 0
    assert np.allclose(C[:, vir], mf.mo_coeff[:, vir])


@settings(max_examples=25)
@given(st.sampled_from(sorted(MOLECULES)), st.data())
def test_spade_singular_values(name, data):
    """Singular values lie in [0, 1], descend, and the default cut is the largest gap."""
    mf = global_ks(name)
    if np.any(mf.mo_occ == 1):
        with pytest.raises(NotImplementedError):
            spade_partition(mf, [0])
        return
    natm = mf.mol.natm
    atoms = data.draw(st.lists(st.integers(0, natm - 1), min_size=1, unique=True))
    part = spade_partition(mf, atoms)
    sigma = part.singular_values
    assert np.all(sigma >= -1e-12) and np.all(sigma <= 1 + 1e-10)
    assert np.all(np.diff(sigma) <= 1e-12)
    assert part.n_act_occ == largest_gap(sigma)
    occ = np.where(mf.mo_occ > 0)[0]
    assert np.array_equal(part.active_idxs, occ[:part.n_act_occ])
    # SPADE partitions occupied orbitals only: every virtual is environment
    assert np.all(mf.mo_occ[part.active_idxs] > 0)
    assert np.all(np.isin(np.where(mf.mo_occ == 0)[0], part.env_idxs))
    assert np.array_equal(np.union1d(part.active_idxs, part.env_idxs),
                          np.arange(mf.mo_coeff.shape[1]))

    # the fragment is a set of atoms: their order does not matter
    shuffled = data.draw(st.permutations(atoms))
    assert np.allclose(spade_singular_values(mf, shuffled)[0], sigma)


def test_spade_override_and_errors():
    """n_act_occ overrides the gap; bad requests and open shells are refused."""
    mf = global_ks("methanol")
    part = spade_partition(mf, [0, 1], n_act_occ=2)
    assert part.n_act_occ == 2
    assert np.array_equal(part.active_idxs, np.where(mf.mo_occ > 0)[0][:2])
    with pytest.raises(ValueError):
        spade_partition(mf, [0], n_act_occ=99)
    with pytest.raises(IndexError):
        spade_partition(mf, [42])
    with pytest.raises(NotImplementedError):
        spade_partition(global_ks("methyl"), [0])
    uks = dft.UKS(build_mol("water"), xc="lda").run()
    with pytest.raises(ValueError, match="unrestricted"):
        spade_partition(uks, [0])


def test_largest_gap_edge_cases():
    """One orbital, or no gap at all, assigns everything to the fragment."""
    assert largest_gap([0.7]) == 1
    assert largest_gap([1.0, 1.0, 1.0]) == 3
    assert largest_gap([1.0, 0.9, 0.2, 0.1]) == 2


def test_spade_partition_is_frozen_and_validated():
    """Partitions cannot be modified, and inconsistent ones are refused."""
    part = spade_partition(global_ks("water"), [0])
    assert part.active_idxs.dtype == np.intp and part.env_idxs.dtype == np.intp
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.n_act_occ = 1
    good = dict(active_idxs=np.array([0, 1]), env_idxs=np.array([2, 3]),
                mo_coeff=np.eye(4), singular_values=np.array([1.0, 0.5]), n_act_occ=2)
    SpadePartition(**good)
    for bad in (dict(env_idxs=np.array([1, 2])), dict(n_act_occ=0),
                dict(singular_values=np.eye(2))):
        with pytest.raises(ValueError):
            SpadePartition(**(good | bad))


@pytest.mark.parametrize("name", CLOSED)
@pytest.mark.parametrize("proj", ["mu", "huz"])
def test_spade_embedding_is_exact(name, proj):
    """DFT-in-DFT on a SPADE partition reproduces the global energy."""
    mf, _, emb = spade_embedding(name)
    e, *_ = emb.build_emb_dft(XC, proj_type=proj, huz_level_shift=HUZ_SHIFT, warn=False)
    assert abs(e - mf.e_tot) < (1e-7 if proj == "huz" else 1e-5)


##################################################################################
################################# ACE-of-SPADE ###################################
##################################################################################


def fermi_sigma(beta, m, n):
    """Singular values whose squares are exactly the Fermi occupations."""
    i = np.arange(1, n + 1, dtype=float)
    return 1.0 / np.sqrt(1.0 + np.exp(beta * (i - m)))


@settings(max_examples=100)
@given(st.floats(0.2, 8.0), st.floats(2.0, 18.0), st.integers(20, 40))
def test_occupation_fit_is_exact_on_its_model(beta, m, n):
    """The closed-form fit recovers beta and m from model singular values."""
    sigma = fermi_sigma(beta, m, n)
    _, fit = ace_peak(sigma)
    assert fit is not None
    assert np.isclose(fit.beta, beta, rtol=1e-6)
    assert np.isclose(fit.m, m, rtol=1e-6, atol=1e-6)
    assert np.isclose(fit.steepest, m + np.log(2) / beta)
    # the fitted gaps are the derivative of sqrt(Fermi): they peak at `steepest`
    assume(fit.steepest < n - 1)
    x = np.linspace(1, n, 200001)
    u = np.exp(beta * (x - m))
    assert abs(x[np.argmax(u / (1 + u) ** 1.5)] - fit.steepest) < 1e-3


def test_ace_peak_rules():
    """The peak stays within the observed gaps, and no fit means the largest gap."""
    # model transition far beyond the last orbital: clipped to the last gap
    assert ace_peak(fermi_sigma(0.5, 30.0, 6))[0] == 5.5
    # a clean gap after orbital 3 (values exactly 1 and 0) has nothing to fit
    position, fit = ace_peak([1.0, 1.0, 1.0, 0.0, 0.0])
    assert fit is None and position == 3.5
    assert ace_peak([0.8])[0] == 1.5
    # increasing values cannot be a Fermi edge
    assert ace_peak([0.2, 0.5, 0.9]) == (1.5, None)


def test_ace_result_is_frozen_and_validated():
    """ACE results are immutable tuples with one entry per structure."""
    result = ace_of_spade([global_ks("water")] * 2, [0])
    assert isinstance(result.peaks, tuple) and isinstance(result.fits, tuple)
    assert len(result.singular_values) == len(result.fallback) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.n_act_occ = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        OccupationFit(beta=1.0, m=2.0).beta = 3.0
    with pytest.raises(ValueError, match="one entry per structure"):
        ACEResult(n_act_occ=1, peaks=(1.0, 2.0), mo_max_average=1.5,
                  singular_values=(np.ones(2),), fallback=(False, False),
                  fits=(None, None))
    with pytest.raises(ValueError, match="one entry per structure"):
        ace_of_spade([global_ks("water")] * 2, [0], mo_coeffs=[None])


def test_ace_errors():
    """Empty paths and structures of different sizes are refused."""
    with pytest.raises(ValueError):
        ace_of_spade([], [0])
    with pytest.raises(ValueError, match="same number"):
        ace_of_spade([global_ks("water"), global_ks("methanol")], [0])


@pytest.mark.parametrize("name, atoms", [("water", [0, 1]), ("methanol", [0, 1]),
                                         ("formamide", [2, 4, 5]),
                                         ("acetonitrile", [1, 2])])
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_ace_matches_spade_for_a_clear_gap(name, atoms, basis):
    """For one repeated structure with a clear gap, ACE gives SPADE's choice."""
    mf = global_ks(name, basis)
    result = ace_of_spade([mf] * 3, atoms)
    assert result.n_act_occ == spade_partition(mf, atoms).n_act_occ
    assert len(set(result.peaks)) == 1
    assert not any(result.fallback)


@pytest.mark.parametrize("name, atoms", [("water", [0, 1]), ("methanol", [0, 1]),
                                         ("formamide", [1])])
def test_ace_peak_is_stable(name, atoms):
    """Round-off-sized changes to the singular values barely move the peak.

    The fit is linear least squares, so the peak depends smoothly on the data.
    """
    sigma = np.asarray(spade_singular_values(global_ks(name, "6-31g"), atoms)[0])
    position, _ = ace_peak(sigma)
    for sign in (1, -1):
        nudged = sigma + sign * 1e-12 * np.arange(len(sigma))[::-1]
        assert abs(ace_peak(nudged)[0] - position) < 1e-6


def test_ace_along_bond_stretch():
    """A stretched O-H path in water gets one fragment size and exact embeddings."""
    mfs = []
    for r in (0.9, 1.0, 1.2, 1.5):
        mol = gto.M(atom=f"O 0 0 0; H 0 0 {r}; H 0.93 0 -0.25", basis="6-31g",
                    verbose=0)
        mfs.append(dft.RKS(mol, xc=XC).run(conv_tol=1e-10))
    result = ace_of_spade(mfs, [0, 1])
    assert len(result.peaks) == 4
    assert 1 <= result.n_act_occ <= 5
    for mf in mfs:
        part = spade_partition(mf, [0, 1], n_act_occ=result.n_act_occ)
        emb = EmbedSCF(mf, part.active_idxs, part.env_idxs, part.mo_coeff, mf.mo_occ,
                       mf.get_ovlp(), 4000)
        assert emb.mol_act.nelectron == 2 * result.n_act_occ
        e, *_ = emb.build_emb_dft(XC, proj_type="huz", warn=False)
        assert abs(e - mf.e_tot) < 1e-7


##################################################################################
############################ concentric localization #############################
##################################################################################


@pytest.mark.parametrize("name", CLOSED)
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
@pytest.mark.parametrize("proj", ["mu", "huz"])
def test_concentric_shells(name, basis, proj):
    """Shells are orthonormal, environment free and cover the virtual space."""
    _, _, emb = spade_embedding(name, basis)
    _, mf, _, env_cols, _ = emb.build_emb_hf(proj_type=proj, huz_level_shift=HUZ_SHIFT,
                                             warn=False)
    cl = concentric_localization(mf, MOLECULES[name][1], env_cols=env_cols)
    S = mf.get_ovlp()
    # Orthonormality
    assert np.allclose(cl.c_full.T @ S @ cl.c_full, np.eye(cl.c_full.shape[1]),
                       atol=1e-8)
    # Same span: the orbitals are only rotated within what the mean field spans
    span = cl.c_full @ cl.c_full.T @ S
    assert np.allclose(span, mf.mo_coeff @ mf.mo_coeff.T @ S, atol=1e-8)

    shell_cols = np.concatenate(cl.shell_cols) if cl.shell_cols else np.array([], int)
    # No environment column is ever part of a shell
    assert len(np.intersect1d(shell_cols, env_cols)) == 0
    # Shells and remainder together are exactly the environment-free virtuals
    vir_safe = np.setdiff1d(np.where(mf.mo_occ == 0)[0], env_cols)
    assert np.array_equal(np.sort(np.concatenate([shell_cols, cl.remainder_cols])),
                          vir_safe)
    # Occupied columns are untouched
    assert np.allclose(cl.c_full[:, cl.occ_cols], mf.mo_coeff[:, cl.occ_cols])
    # Environment columns are untouched
    assert np.allclose(cl.c_full[:, env_cols], mf.mo_coeff[:, env_cols])
    # Span cap: no shell holds more orbitals than there are fragment AOs
    n_frag_aos = sum(np.diff(mf.mol.aoslice_by_atom()[MOLECULES[name][1], 2:4], axis=1))
    assert all(size <= int(n_frag_aos[0]) for size in cl.shell_sizes)
    # Completeness: run to completion, anything left in the remainder has no Fock
    # coupling to the occupied orbitals or any shell
    if len(cl.remainder_cols):
        fock = mf.get_hcore() + mf.get_veff(dm=mf.make_rdm1())
        built = np.concatenate([cl.occ_cols, *cl.shell_cols])
        coupling = cl.c_full[:, built].T @ fock @ cl.c_full[:, cl.remainder_cols]
        assert np.abs(coupling).max() < 1e-8


def test_concentric_energy_converges_with_shells():
    """CASCI over occupied + shells decreases with each shell to the full value."""
    _, _, emb = spade_embedding("methanol", "6-31g")
    _, mf, _, env_cols, _ = emb.build_emb_hf(proj_type="huz", huz_level_shift=HUZ_SHIFT,
                                             warn=False)
    cl = concentric_localization(mf, [0, 1], env_cols=env_cols, proj_basis="minao",
                                 max_shells=10)
    # The minimal projection basis gives more than one shell, so there is a sequence
    assert len(cl.shell_cols) >= 2
    energies = []
    for n in range(len(cl.shell_cols) + 1):
        idx = cl.mo_cas_idxs(n, n_occ=2)
        energies.append(run_casci(mf, len(idx), cl.nelecas(2), mo_coeff=cl.c_full,
                                  mo_cas_idxs=idx).e_tot)
    # Variational: each added shell can only lower the CASCI energy
    assert np.all(np.diff(energies) <= 1e-8)


def test_concentric_options():
    """max_shells keeps the set complete; semicanonical shells keep their span."""
    _, _, emb = spade_embedding("methanol", "6-31g")
    _, mf, _, env_cols, _ = emb.build_emb_hf(proj_type="huz", huz_level_shift=HUZ_SHIFT,
                                             warn=False)
    few = concentric_localization(mf, [0, 1], env_cols=env_cols, proj_basis="minao",
                                  max_shells=0)
    # max_shells=0 stops after shell 0 and keeps the rest as the remainder
    assert len(few.shell_cols) == 1 and len(few.remainder_cols) > 0
    many = concentric_localization(mf, [0, 1], env_cols=env_cols, proj_basis="minao",
                                   max_shells=10)
    semi = concentric_localization(mf, [0, 1], env_cols=env_cols, proj_basis="minao",
                                   max_shells=10, semicanonical=True)
    S = mf.get_ovlp()
    fock = mf.get_hcore() + mf.get_veff(dm=mf.make_rdm1())
    for a, b in zip(many.shell_cols, semi.shell_cols):
        # Semicanonicalisation keeps each shell in the same columns
        assert np.array_equal(a, b)
        ca, cb = many.c_full[:, a], semi.c_full[:, b]
        # Same span: it only rotates within each shell
        assert np.allclose(ca @ ca.T @ S, cb @ cb.T @ S, atol=1e-8)
        # Semicanonical: the Fock operator is diagonal within each shell
        f = cb.T @ fock @ cb
        assert np.allclose(f, np.diag(np.diag(f)), atol=1e-8)
    # Asking for more shells than exist is refused
    with pytest.raises(ValueError):
        many.mo_cas_idxs(len(many.shell_cols) + 1)
    # Open shells are not supported
    with pytest.raises(NotImplementedError):
        concentric_localization(dft.ROKS(build_mol("methyl"), xc="lda").run(), [0])


def test_cl_selection_is_frozen_and_validated():
    """Selections cannot be modified, and inconsistent ones are refused."""
    _, _, emb = spade_embedding("methanol", "6-31g")
    _, mf, _, env_cols, _ = emb.build_emb_hf(proj_type="huz", huz_level_shift=HUZ_SHIFT,
                                             warn=False)
    cl = concentric_localization(mf, [0, 1], env_cols=env_cols, proj_basis="minao")
    # Per-shell data are immutable tuples
    assert isinstance(cl.shell_cols, tuple) and isinstance(cl.shell_sizes, tuple)
    # The fragment atoms are recorded as plain integers
    assert cl.atom_indices == (0, 1)
    # Active-space indices are intp
    assert cl.mo_cas_idxs(1).dtype == np.intp
    # No occupied orbitals and no shells gives an empty active space
    assert cl.mo_cas_idxs(0, n_occ=0).size == 0
    # Frozen: fields cannot be reassigned
    with pytest.raises(dataclasses.FrozenInstanceError):
        cl.shell_cols = ()
    # n_occ above the number of occupied orbitals is refused
    with pytest.raises(ValueError, match="n_occ"):
        cl.nelecas(len(cl.occ_cols) + 1)
    # Negative n_occ is refused
    with pytest.raises(ValueError, match="n_occ"):
        cl.mo_cas_idxs(1, n_occ=-1)

    good = dict(c_full=np.eye(5), occ_cols=np.array([0, 1]),
                shell_cols=(np.array([2]),), remainder_cols=np.array([3]),
                env_cols=np.array([4]), singular_values=(np.ones(1),),
                atom_indices=(0,))
    # A consistent selection is accepted
    CLSelection(**good)
    # Rejected: c_full not 2-D, overlapping column sets, a column outside c_full
    for bad in (dict(c_full=np.ones(5)), dict(remainder_cols=np.array([2])),
                dict(env_cols=np.array([5]))):
        with pytest.raises(ValueError):
            CLSelection(**(good | bad))


@pytest.mark.parametrize("name", ["water", "methanol"])
def test_concentric_snapshot(snapshot, name):
    """Shell structure and the CAS energy of the first shell."""
    _, part, emb = spade_embedding(name, "6-31g")
    _, mf, _, env_cols, _ = emb.build_emb_hf(proj_type="huz", huz_level_shift=HUZ_SHIFT,
                                             warn=False)
    cl = concentric_localization(mf, MOLECULES[name][1], env_cols=env_cols,
                                 proj_basis="minao")
    idx = cl.mo_cas_idxs(1, n_occ=2)
    casci = run_casci(mf, len(idx), cl.nelecas(2), mo_coeff=cl.c_full, mo_cas_idxs=idx)
    # Regression: shell structure and first-shell CASCI energy are unchanged
    snapshot({
        "spade_n_act_occ": part.n_act_occ,
        "shell_sizes": cl.shell_sizes,
        "n_remainder": len(cl.remainder_cols),
        "casci_first_shell": casci.e_tot,
    }, rtol=0, atol=1e-6)
