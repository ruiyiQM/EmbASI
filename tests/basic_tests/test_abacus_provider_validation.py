from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from embasi.atoms_embedding_asi import AtomsEmbed
from embasi.ks_array import SpinKpointArray
from embasi.qmcode_input_directives import ASI_flavour


def make_layer():
    layer = AtomsEmbed.__new__(AtomsEmbed)
    layer.param_setter = SimpleNamespace(asi_flavour=ASI_flavour["ABACUS"])
    return layer


class Abacus:
    def __init__(self):
        self.parameters = {}

    def write_inputfiles(self, atoms, properties):
        self.written_atoms = atoms


def test_atoms_embed_initializes_direct_run_calculator_as_a_copy():
    initial = Abacus()

    layer = AtomsEmbed(Atoms('H'), initial, embed_mask=None)

    assert layer.runtime_calc is not initial
    assert layer.runtime_calc.parameters == initial.parameters


def test_atoms_embed_marks_the_requested_embedding_region_as_ghosts():
    layer = AtomsEmbed(Atoms('HH'), Abacus(), embed_mask=[1, 2], ghosts=2)

    assert layer.ghost_list == [False, True]


def test_abacus_initializer_applies_ghosts_to_the_asi_atoms_copy():
    layer = AtomsEmbed(Atoms('HH'), Abacus(), embed_mask=[1, 2], ghosts=2)
    asi_atoms = Atoms('HH')

    layer.calc_initializer(SimpleNamespace(atoms=asi_atoms))

    assert asi_atoms.info['ghosts'] == [False, True]


def make_result(**updates):
    values = {
        "n_basis": 8,
        "is_scf_converged": True,
        "ham_count": 3,
        "dm_count": 1,
        "overlap_storage": {(0, 0): object()},
        "modify_hamiltonian_count": 1,
        "dm_init_count": 1,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def test_abacus_provider_validation_accepts_complete_result():
    make_layer()._validate_abacus_provider_result(make_result())


def test_abacus_provider_validation_accepts_verified_in_scf_injection():
    make_layer()._validate_abacus_provider_result(
        make_result(),
        require_hamiltonian_injection=True,
        require_dm_initial=True,
    )


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"n_basis": 0}, "ABI-only fallback"),
        ({"is_scf_converged": False}, "converged SCF"),
        ({"ham_count": 2}, "three Hamiltonian"),
        ({"dm_count": 0}, "density matrix"),
        ({"overlap_storage": {}}, "overlap matrix"),
    ],
)
def test_abacus_provider_validation_rejects_incomplete_result(updates, message):
    with pytest.raises(RuntimeError, match=message):
        make_layer()._validate_abacus_provider_result(make_result(**updates))


@pytest.mark.parametrize(
    "updates, kwargs, message",
    [
        (
            {"modify_hamiltonian_count": 0},
            {"require_hamiltonian_injection": True},
            "inside an SCF iteration",
        ),
        (
            {"dm_init_count": 0},
            {"require_dm_initial": True},
            "exactly one initial density matrix",
        ),
    ],
)
def test_abacus_provider_validation_rejects_missing_injection(updates, kwargs, message):
    with pytest.raises(RuntimeError, match=message):
        make_layer()._validate_abacus_provider_result(make_result(**updates), **kwargs)


def test_abacus_density_history_keeps_only_the_final_scf_matrix():
    first = object()
    final = object()
    asi = SimpleNamespace(
        dm_storage={0: {(0, 0): first}, 1: {(0, 0): final}},
        dm_count=2,
    )

    make_layer()._normalize_abacus_density_history(asi)

    assert asi.dm_count == 1
    assert asi.dm_storage == {0: {(0, 0): final}}


def test_post_scf_eigenvalue_sum_adds_embedding_matrix_for_every_spin(monkeypatch):
    layer = AtomsEmbed.__new__(AtomsEmbed)
    layer.parallel = False
    layer.truncate = False
    layer.n_spins = 2
    layer.n_kpoints = 1
    layer.input_fragment_nelectrons = 2
    layer.atoms = SimpleNamespace(calc=SimpleNamespace(asi=SimpleNamespace()))
    layer._ham_tot = SpinKpointArray(
        {(0, 0): np.zeros((2, 2)), (1, 0): np.zeros((2, 2))}, 2, 1
    )
    layer._ovlp = SpinKpointArray(
        {(0, 0): np.eye(2), (1, 0): np.eye(2)}, 2, 1
    )
    layer.fock_embedding_matrix = SpinKpointArray(
        {(0, 0): np.eye(2), (1, 0): 2.0 * np.eye(2)}, 2, 1
    )
    captured = {}

    def fake_eigensolver(hamiltonian, overlap, electrons, **kwargs):
        captured["hamiltonian"] = hamiltonian
        eigenvalues = SpinKpointArray(
            {(0, 0): np.array([1.0, 2.0]), (1, 0): np.array([3.0, 4.0])},
            2,
            1,
        )
        occupations = SpinKpointArray(
            {(0, 0): np.array([1.0, 0.0]), (1, 0): np.array([1.0, 0.0])},
            2,
            1,
        )
        return eigenvalues, None, occupations

    import embasi.roothan_hall_eigensolver as eigensolver

    monkeypatch.setattr(eigensolver, "hamiltonian_eigensolv", fake_eigensolver)

    energy = layer.ev_solve_and_sum_evs(emb_pot_scf=True)

    assert np.allclose(captured["hamiltonian"][0, 0], np.eye(2))
    assert np.allclose(captured["hamiltonian"][1, 0], 2.0 * np.eye(2))
    assert energy == pytest.approx(4.0 * 27.211384500)
