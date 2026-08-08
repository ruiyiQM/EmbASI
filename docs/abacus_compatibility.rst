ABACUS ASI compatibility
=========================

The ASI Python wrapper recognizes ``ASI_flavour() == 3`` as ABACUS and accepts
the ASI 1.3+ matrix callback surface, including matrix descriptors and the
Hamiltonian set/modify callbacks.  Older ASI 1.0/1.2 libraries remain usable:
the wrapper selects their five-argument callback ABI when the optional modern
symbols are absent.

EmbASI has an ABACUS parameter setter for charge, Gamma-only basis ordering,
and ASE ``*_empty`` ghost species. The ``abacus_asi`` library must still be
bound to a physical LCAO provider before an ASI calculation can produce
physical energies or forces.

PR7 adds an optional ABACUS-side provider bridge. A host that owns the ABACUS
LCAO objects can register that provider before ``ASI_init``; ``ASI_run`` then
forwards the registered matrix callbacks and exposes the provider's results
through the normal ASI queries. EmbASI does not need to call this extension;
it remains a host-integration seam for the future native ABACUS driver.

For PR8, ``AtomsEmbed(..., diabatic_state=i)`` selects the zero-based diabatic
PES branch ``i`` when the ASI library supports the ABACUS extension. The ASE
calculator returns that branch's energy and forces. Coupling, NAC, and other
off-diagonal state quantities are intentionally not requested.

PR9 adds the opt-in, one-task process-backed provider selected through
``ABACUS_ASI_COMMAND``. It exports converged Gamma-LCAO energy, forces, basis
descriptors, H/S/T, and density matrices. Serial dense-matrix use does not
require ``scalapack4py``; BLACS-distributed runs require the
``embasi[distributed]`` extra. Fragment charge remains an INPUT property, so
this provider uses ASI diabatic state zero.

PR9 does not inject EmbASI density or Hamiltonian callbacks into each ABACUS
SCF iteration. Consequently the ABACUS example exposes ``asi-scf`` only as a
physical fragment/export diagnostic and deliberately rejects ``fde``. It must
not be reported as a frozen-density/FODFT PES until that injection path is
implemented.
