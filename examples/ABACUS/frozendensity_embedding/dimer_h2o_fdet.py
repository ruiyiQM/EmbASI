#!/usr/bin/env python3
"""ABACUS/EmbASI water-dimer frozen-density embedding example.

The ``fde`` mode mirrors the FHI-aims example. The two diagnostic modes run
ABACUS directly and are useful for separating an INPUT/PP/orbital problem from
a missing ASI provider:

* ``full-scf`` runs the ordinary water-dimer reference calculation.
* ``fragment-scf`` runs each water monomer with the other monomer represented
  by ABACUS ``*_empty`` ghost species, the basic fragment calculation needed
  by a fragment-orbital workflow.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from ase.data.s22 import create_s22_system, s26
from abacuslite import Abacus, AbacusProfile


PSEUDOPOTENTIALS = {
    "H": "H_ONCV_PBE-1.0.upf",
    "O": "O_ONCV_PBE-1.0.upf",
}
BASISSETS = {
    "H": "H_gga_6au_60Ry_2s1p.orb",
    "O": "O_gga_6au_60Ry_2s2p1d.orb",
}


def water_dimer():
    atoms = create_s22_system(s26[1])
    cell_size = float(os.environ.get("ABACUS_CELL_SIZE", "15.0"))
    atoms.set_cell([cell_size, cell_size, cell_size])
    atoms.center()
    atoms.set_pbc(True)
    return atoms


def required_path(environment_name):
    value = os.environ.get(environment_name)
    if not value:
        raise RuntimeError("Please set " + environment_name)
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise RuntimeError(environment_name + " does not exist: " + str(path))
    return path


def make_profile():
    command = os.environ.get("ABACUS_COMMAND", "abacus")
    pp_orb_dir = required_path("ABACUS_PP_ORB_DIR")
    for filename in list(PSEUDOPOTENTIALS.values()) + list(BASISSETS.values()):
        if not (pp_orb_dir / filename).is_file():
            raise RuntimeError("Missing ABACUS data file: " + str(pp_orb_dir / filename))
    return AbacusProfile(
        command=command,
        pseudo_dir=pp_orb_dir,
        orbital_dir=pp_orb_dir,
        omp_num_threads=1,
    )


def make_calculator(profile, directory):
    return Abacus(
        profile=profile,
        directory=str(directory),
        pseudopotentials=PSEUDOPOTENTIALS,
        basissets=BASISSETS,
        inp={
            "calculation": "scf",
            "basis_type": "lcao",
            "dft_functional": "PBE",
            "ecutwfc": float(os.environ.get("ABACUS_ECUTWFC", "60")),
            "scf_thr": float(os.environ.get("ABACUS_SCF_THR", "1.0e-6")),
            "scf_nmax": 100,
            "gamma_only": 1,
            "symmetry": 0,
            "cal_force": 1,
            "out_dmk": 1,
            "out_hsk": 1,
            "out_mat_tk": 1,
            "out_chg": 1,
            "out_pot": 1,
            "suffix": "H2O_FDE",
        },
    )


def checked_energy_and_forces(atoms):
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
        raise RuntimeError("ABACUS returned a non-finite energy or force")
    return energy, forces


def run_full_scf(atoms, profile, run_root):
    atoms.calc = make_calculator(profile, run_root / "full_scf")
    energy, forces = checked_energy_and_forces(atoms)
    print("Full H2O dimer PBE energy (eV):", energy)
    print("Maximum force norm (eV/Ang):", np.linalg.norm(forces, axis=1).max())


def run_fragment_scf(atoms, profile, run_root):
    fragment_energies = []
    embed_mask = np.asarray([1, 1, 1, 2, 2, 2])
    for active_region in (1, 2):
        fragment = atoms.copy()
        fragment.info["ghosts"] = (embed_mask != active_region).tolist()
        fragment.calc = make_calculator(
            profile,
            run_root / ("fragment_" + str(active_region)),
        )
        energy, forces = checked_energy_and_forces(fragment)
        fragment_energies.append(energy)
        print("Fragment", active_region, "PBE energy (eV):", energy)
        print(
            "Fragment",
            active_region,
            "maximum force norm (eV/Ang):",
            np.linalg.norm(forces, axis=1).max(),
        )
    print("Sum of ghost-basis fragment energies (eV):", sum(fragment_energies))


def run_fde(atoms, profile, run_root):
    asi_library = required_path("ASI_LIB_PATH")
    print("ABACUS ASI library:", asi_library)

    raise RuntimeError(
        "PR10 supplies physical in-SCF matrix and initial-DM injection. The "
        "legacy FrozenDensityEmbedding driver still expects FHI-aims grid "
        "density/potential files, so it does not yet construct an ABACUS FDE "
        "potential. Use --mode injection-scf to validate the new closed loop; "
        "do not report that synthetic validation shift as an FDE PES point."
    )


def run_injection_scf(atoms, profile, run_root):
    asi_library = required_path("ASI_LIB_PATH")
    os.environ.setdefault(
        "ABACUS_ASI_COMMAND",
        os.environ.get("ABACUS_COMMAND", "abacus"),
    )
    print("ABACUS ASI library:", asi_library)
    print("ABACUS ASI command:", os.environ["ABACUS_ASI_COMMAND"])

    calculator = make_calculator(profile, ".")
    from embasi.embedding import FrozenDensityEmbedding
    from embasi.ks_array import SpinKpointArray

    old_cwd = Path.cwd()
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(run_root)
        embedding = FrozenDensityEmbedding(
            atoms,
            embed_mask=[1, 1, 1, 2, 2, 2],
            calc_base_ll=calculator,
            calc_base_hl=calculator,
            run_dir="./EmbASI_calc",
        )
        embedding.MU0.run()
        reference_energy = embedding.MU0.total_energy
        initial_density = embedding.MU0.density_matrices_out
        basis_size = embedding.MU0.n_basis
        # MU0 is one neutral H2O fragment (the second water is represented by
        # ghost basis functions), hence four doubly occupied valence states.
        electron_count = int(os.environ.get("ABACUS_ASI_TEST_NELECTRONS", "8"))
        embedding.MU0.input_total_charge = 0.0
        embedding.MU0.input_fragment_nelectrons = electron_count
        shift_hartree = float(os.environ.get("ABACUS_ASI_TEST_SHIFT_HA", "1.0e-4"))
        shift = SpinKpointArray(
            {(0, 0): np.eye(basis_size) * shift_hartree}, 1, 1
        )
        zero = SpinKpointArray({(0, 0): np.zeros((basis_size, basis_size))}, 1, 1)
        embedding.MU0.run_emb_scf(
            dm_in=initial_density,
            emb_pot=shift,
            proj_pot=zero,
        )
        asi = embedding.MU0.atoms.calc.asi
        print("Reference MU0 energy (eV):", reference_energy)
        print("Injected MU0 energy (eV):", embedding.MU0.total_energy)
        print("Embedding diagonal shift (Hartree):", shift_hartree)
        print("Density-matrix electron count:", electron_count)
        print("Accepted DM initialization callbacks:", asi.dm_init_count)
        print("Accepted in-SCF Hamiltonian modifications:", asi.modify_hamiltonian_count)
    finally:
        os.chdir(old_cwd)


def run_asi_scf(atoms, profile, run_root):
    asi_library = required_path("ASI_LIB_PATH")
    os.environ.setdefault(
        "ABACUS_ASI_COMMAND",
        os.environ.get("ABACUS_COMMAND", "abacus"),
    )
    print("ABACUS ASI library:", asi_library)
    print("ABACUS ASI command:", os.environ["ABACUS_ASI_COMMAND"])

    # A relative calculator directory is intentional: ASI changes into each
    # layer directory before asking the calculator to write INPUT/STRU/KPT.
    calculator = make_calculator(profile, ".")

    from embasi.embedding import FrozenDensityEmbedding

    old_cwd = Path.cwd()
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(run_root)
        embedding = FrozenDensityEmbedding(
            atoms,
            embed_mask=[1, 1, 1, 2, 2, 2],
            calc_base_ll=calculator,
            calc_base_hl=calculator,
            run_dir="./EmbASI_calc",
        )
        embedding.MU0.run()
        forces = embedding.MU0.atoms.get_forces()
        print("EmbASI MU0 energy (eV):", embedding.MU0.total_energy)
        print("EmbASI MU0 maximum force norm (eV/Ang):", np.linalg.norm(forces, axis=1).max())
        print("Exported basis functions:", embedding.MU0.n_basis)
        print("Hamiltonian snapshots:", len(embedding.MU0.atoms.calc.asi.ham_storage))
    finally:
        os.chdir(old_cwd)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("fde", "injection-scf", "asi-scf", "full-scf", "fragment-scf"),
        default="fde",
        help="Run physical FDE or one of the direct ABACUS diagnostics.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "H2O_dimer",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    atoms = water_dimer()
    profile = make_profile()

    if args.mode == "full-scf":
        run_full_scf(atoms, profile, args.run_dir)
    elif args.mode == "fragment-scf":
        run_fragment_scf(atoms, profile, args.run_dir)
    elif args.mode == "asi-scf":
        run_asi_scf(atoms, profile, args.run_dir)
    elif args.mode == "injection-scf":
        run_injection_scf(atoms, profile, args.run_dir)
    else:
        run_fde(atoms, profile, args.run_dir)


if __name__ == "__main__":
    main()
