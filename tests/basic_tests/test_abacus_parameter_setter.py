from embasi.qmcode_input_directives import ASI_flavour, ase_calc_parameter_setter


class Abacus:
    def __init__(self):
        self.parameters = {}


class AtomsStub:
    def __init__(self, count):
        self._count = count
        self.info = {}

    def __len__(self):
        return self._count


def test_abacus_parameter_setter_maps_charge_basis_and_ghosts():
    calc = Abacus()
    atoms = AtomsStub(3)
    setter = ase_calc_parameter_setter(calc)

    assert setter.asi_flavour == ASI_flavour["ABACUS"]
    assert setter.set_qm_total_charge(calc, -1.0) is calc
    assert calc.parameters['nelec_delta'] == 1.0

    assert setter.set_qm_total_charge(calc, 0.0) is calc
    assert 'nelec_delta' not in calc.parameters

    assert setter.override_basis_order(calc) is calc
    assert calc.parameters['symmetry'] == 0
    assert calc.parameters['gamma_only'] == 1

    assert setter.set_ghost_atoms(calc, atoms, [False, True, True]) is calc
    assert atoms.info['ghosts'] == [False, True, True]


def test_abacus_parameter_setter_keeps_embasi_mode_out_of_input_parameters():
    calc = Abacus()
    setter = ase_calc_parameter_setter(calc)

    setter.set_embasi_calculation_type(calc, "frozendensity-write")

    assert calc.embasi_calculation_type == "frozendensity-write"
    assert "embasi_calculation_type" not in calc.parameters
