# ABACUS H2O-dimer embedding example

This example mirrors
`examples/FHIaims/frozendensity_embedding/dimer_h2o_fdet.py`, using an ABACUS
PBE/LCAO calculator and the S26 water-dimer geometry.

Set the executable, pseudopotential/orbital directory, Python packages, and ASI
library before running:

```bash
export ABACUS_COMMAND=/path/to/abacus
export ABACUS_ASI_COMMAND="$ABACUS_COMMAND"
export ABACUS_PP_ORB_DIR=/path/to/abacus-develop/tests/PP_ORB
export ASI_LIB_PATH=/path/to/libabacus_asi.so
export PYTHONPATH=/path/to/EmbASI:/path/to/ASI/pyasi/src:/path/to/abacus-develop/interfaces/ASE_interface
export OMP_NUM_THREADS=1
python dimer_h2o_fdet.py --mode full-scf
python dimer_h2o_fdet.py --mode fragment-scf
python dimer_h2o_fdet.py --mode asi-scf
python dimer_h2o_fdet.py --mode injection-scf
python dimer_h2o_fdet.py --mode fde
```

The defaults are a 15 Å cubic cell, 60 Ry cutoff, and `1e-6` SCF threshold.
`ABACUS_CELL_SIZE`, `ABACUS_ECUTWFC`, and `ABACUS_SCF_THR` can override these
values for a quick smoke test or a converged production study. The synthetic
`injection-scf` test uses eight valence electrons for its active neutral water;
`ABACUS_ASI_TEST_NELECTRONS` overrides this test-only value.
The serial path does not require `scalapack4py`; distributed EmbASI runs
must install the `embasi[distributed]` extra.

On macOS the ASI library is normally `libabacus_asi.dylib`; the local MPI and
OpenMP library directories may also need to be included in
`DYLD_LIBRARY_PATH`.

The first two diagnostic modes do not use ASI. `full-scf` checks the ordinary ABACUS
PBE/LCAO input and `fragment-scf` checks both monomers with the inactive
monomer represented by ABACUS `*_empty` ghost species. These are necessary
building blocks for fragment-orbital DFT, but they are not a frozen-density
embedding result. `asi-scf` then runs the ghost-basis MU0 fragment through
EmbASI and the process-backed provider. It requires one MPI task and checks
a converged ABACUS calculation, basis-to-atom descriptors, energy/forces,
overlap, density, and the kinetic/remainder/total Hamiltonian snapshots.
Hamiltonians are converted from Rydberg to Hartree; energy and force results
follow the ASI Hartree and Hartree/Bohr convention.

`injection-scf` first obtains a physical MU0 density matrix, then performs a
second SCF with that DM as the initial guess and a small diagonal AO embedding
operator. ABACUS synchronously exports H/S before diagonalization, executes the
EmbASI callback, adds the returned Hartree matrix to its Rydberg Hamiltonian,
and exports the new DM after each iteration. The mode fails unless one DM-init
callback and at least one Hamiltonian modification were accepted.

The bridge does not yet add the nuclear derivative of the injected AO operator
to the analytic force. Use finite differences of embedded energies for an
embedded PES until that derivative interface is implemented.

The diagonal operator is deliberately synthetic and validates only the PR10
SCF bridge. The legacy `fde` driver remains blocked because it still expects
FHI-aims grid-density/potential files; its result must not be reported as an
ABACUS FDE/FODFT PES point until ABACUS-side FDE-potential construction is
implemented.
