"""How much does a distant reference matter for a neutral dipole layer?

The same free charge per unit surface area is moved one metre upward
in each real harmonic. Evaluate at unit harmonic amplitude. This is a
Poisson test with prescribed charges, not a kinetic solution.
"""
import math

from sheath_model import planar_charge_mode, spherical_charge_mode


def main():
    sigma = 8.8541878128e-12  # C/m^2, giving a 1 V/m field between infinite sheets
    radius = 1737.4e3
    z = [0., 1., 100., 10000.]
    q = [sigma, -sigma, 0., 0.]
    print("Mode             Wall [V]      1 m [V]    100 m [V]     10 km [V]    Drop [V]")

    def show(label, result):
        # Suppress negative zeros at the printed precision.
        v = [x if abs(x) >= .5e-6 else 0. for x in result.potential_v]
        print(f"{label:12s}" + "".join(f"{x:13.6f}" for x in v) + f"{v[0]-v[1]:12.6f}")

    show("Uniform", planar_charge_mode(0., 3., z, q))
    show("Wave 3.2 km", planar_charge_mode(2.*math.pi/3200., 3., z, q))
    for degree in (0, 1, 3411):
        show(f"Degree {degree}", spherical_charge_mode(radius, degree, 3., z, q))


if __name__ == "__main__":
    main()
