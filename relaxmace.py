import os
import numpy as np
from ase.io import read, write
from ase.optimize import BFGS
from ase.constraints import FixAtoms
from mace.calculators import mace_mp

FMAX = 0.02
STEPS = 1000
MODEL = "medium"
DEVICE = "cpu"

print("* Initializing MACE-MP ")

calc = mace_mp(
    model=MODEL,
    dispersion=True,
    device=DEVICE,
    default_dtype="float64"
)

print("Calculator ready")

for stacking in sorted(os.listdir(".")):
    if not os.path.isdir(stacking):
        continue

    poscar = os.path.join(stacking, "POSCAR")
    if not os.path.exists(poscar):
        continue

    print(f"\n* Relaxing stacking: {stacking}")

    atoms = read(poscar)
    atoms.calc = calc


    constraint = FixAtoms(mask=[False, False, True])
    atoms.set_constraint(constraint)

    opt = BFGS(atoms)
    opt.run(fmax=FMAX, steps=STEPS)

    write(os.path.join(stacking, "POSCAR_relaxed"), atoms, format="vasp")
    print(f"Saved {stacking}/POSCAR_relaxed")

print("\nAll stackings are relaxed with fixed interlayer distance")
