"""Steady lunar columns and finite-age columns driven by measured Wind distributions.

Wind 3DP ECHSFITS 1996-07-08 07:04:59.799 UTC (quality 8.71)
https://doi.org/10.48322/rgf7-3h67
SWE H1 nonlinear proton fit at 07:05:08.755 UTC and mean MFI H0 BGSE
over the 96 s electron interval, NASA SPDF. The lunar site is hypothetical.
Run from an installed checkout with python examples/wind_connection.py.
Use --emission uv or --emission uv-tail to compare two spectra based on
the day's solar irradiance. The data file gives the emission assumptions.
--disk and --sphere solve the steady projected sheath from the wall
to the wind. Both take an optional Wind date. Use --sphere 19960523
for a quieter field interval (Wind 3DP at 07:52:00.508 UTC, SWE H1 at
07:52:29.154, MFI H0 over 96 s). The default is July 8.
--oblique solves both field cases at the subsolar point. Its default age
of 32 is a quick check only. Electron gyro returns require longer runs.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sheath_model import (
    ConnectionOptions, FixedReservoir, GyrotropicElectrons, GyrotropicWind, KineticWind,
    LambertianSpectrum, MagnetizedOptions, MaxwellianEmission, solve_magnetized_connection,
    solve_crossflow_layer, lambertian_emission, similarity_drop_lower_bound,
    solve_connection, solve_crossflow_disk, solve_crossflow_sphere, steady_density_lower_bound,
    steady_ion_reflection_bound,
    trace_electron_orbit, trace_magnetic_connection,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
MP = 1.67262192369e-27
RADIUS_M = 1737400.
FIELD_T = np.array([-3.09050417, 4.14390516, -2.03074121]) * 1.e-9
VELOCITY_MPS = np.array([-410.39505005, -13.78954220, 2.18496704]) * 1.e3


@dataclass(frozen=True)
class Sample:
    date: str
    velocity_mps: np.ndarray
    field_t: np.ndarray
    ion_width_mps: float
    density_cm3: tuple[float, ...]
    parallel_ev: tuple[float, ...]
    transverse_ev: tuple[float, ...]
    drift_km_s: tuple[float, ...]


JULY = Sample("19960708", VELOCITY_MPS, FIELD_T, 45.9249649e3,
              (9.0868578, .38888136, .07664637),
              (11.48214149, 60.19538498, 9.43764305),
              (11.51082134, 51.91386032, 39.30410767),
              (-74.13669586, 728.50848389, 4104.77978516))
MAY = Sample("19960523", np.array([-413.84552002, 12.64038467, -24.74787140])*1.e3,
             np.array([-3.60543776, 4.31069946, 1.86634791])*1.e-9, 35.60767746e3,
             (8.90407372, .36137709, .01899385),
             (11.10277653, 53.48958969, 11.78088188),
             (10.96285629, 51.70684814, 23.63033676),
             (-47.50699234, 235.38391113, 5191.04003906))
SAMPLES = {s.date: s for s in (JULY, MAY)}


def distribution(sample=JULY):
    # Gaussian core, halo and strahl. Positive parallel drift is inward.
    density = np.array(sample.density_cm3)*1.e6
    drift = np.array(sample.drift_km_s)*1.e3
    # Remove the ion-frame mean drift (-7.93 km/s in July, -25.78 in May).
    drift -= density @ drift / density.sum()
    components = tuple(GyrotropicElectrons(n, t, tp, u)
                       for n, t, tp, u in zip(density, sample.parallel_ev, sample.transverse_ev, drift))
    return GyrotropicWind(sample.velocity_mps, sample.field_t, components)


def surface_emission(emission_model, cosine, sample=JULY):
    if emission_model == "maxwellian":
        # Illustrative sun-normal current and normal temperature
        # independent of the plasma measurements (doi:10.1016/j.pss.2013.07.008).
        emission = MaxwellianEmission(4.5e-6 * cosine / QE, 1.47)
    else:
        table = Path(__file__).with_name("data") / f"wind_{sample.date}.dat"
        edge, uv, uv_tail = np.loadtxt(table, unpack=True)
        flux = {"uv": uv, "uv-tail": uv_tail}[emission_model]
        emission = LambertianSpectrum(np.r_[0., edge], flux * cosine)
    return emission


def wind_case(emission_model="maxwellian", sample=JULY):
    # GSE +X is sunward. Select the dayside normal antiparallel to B.
    site = -sample.field_t / np.linalg.norm(sample.field_t)
    line = trace_magnetic_connection((RADIUS_M + 100.e3) * site, sample.velocity_mps, sample.field_t, RADIUS_M)

    gyro = distribution(sample)
    electrons = tuple(line.project_electrons(e.density_m3, e.parallel_temperature_ev,
                                             e.perpendicular_temperature_ev,
                                             inward_drift_mps=e.parallel_drift_mps).normal
                      for e in gyro.electrons)
    wind = FixedReservoir(electrons, sum(e.density_m3 for e in gyro.electrons), line.normal_inflow_mps,
                          ion_temperature_ev=MP * sample.ion_width_mps**2 / (2 * QE))
    emission = surface_emission(emission_model, site[0], sample)
    if isinstance(emission, LambertianSpectrum):
        emission = lambertian_emission(emission.total_energy_edges_ev, emission.bin_flux_m2_s)
    return wind, emission, line


def oblique(emission_model, age, options):
    """Move to the subsolar point. Compare B and zero B at the same site."""
    wind = distribution()
    source = surface_emission(emission_model, 1.)
    axis = [1., 0., 0.]
    n0 = sum(x.density_m3 for x in wind.electrons)
    temp = wind.electrons[0].parallel_temperature_ev
    height = 10*np.sqrt(8.8541878128e-12*temp/(n0*QE))
    a, b, delay = (80., 240., 1000.) if age >= 1240. else (0., .6*age, .4*age)
    print("Subsolar, constant ions. Check convergence before interpreting the wall sign.")
    print(f"First exits [omega_pe t]        {a:12.4f}{b:12.4f}")
    print(f"Follow-up [omega_pe t]          {delay:12.4f}")
    for strength in (np.linalg.norm(FIELD_T), 0.):
        s = solve_magnetized_connection(wind, source, axis, strength, end_omega_pe_t=age,
                                         monitor_height_m=height, options=options)
        print(f"Field [nT]                      {1.e9*strength:12.6f}")
        if strength:
            turns = delay*QE*strength/(2*np.pi*ME*s.plasma_frequency_rad_s)
            print(f"Follow-up [gyroperiods]         {turns:12.6f}")
        print(f"Wall, Gauss law [V]             {s.potential_v[0]:12.6f}")
        print(f"Wall, interpolated field [V]    {s.force_potential_v[0]:12.6f}")
        v = s.force_potential_v
        print(f"Wall minus min below monitor [V]{v[0]-min(v[:10*options.cells_per_debye+1]):12.6f}")
        print(f"Monitor height [m]              {height:12.6f}")
        print(f"Monitor vs wind [V]             {v[10*options.cells_per_debye]:12.6f}")
        print(f"Reference band RMS [V]          {s.reference_rms_v:12.6f}")
        wp = s.plasma_frequency_rad_s
        try:
            r = s.return_response(a/wp, b/wp, delay/wp)
        except ValueError as exc:
            if "no first outward passages" not in str(exc):
                raise
            print("No first outward passages in the selected window.")
            continue
        print(f"First exits [10^6/m^2]          {1.e-6*r.outgoing_m2:12.6f}")
        print(f"First return [%]                {100*r.kernel.real:12.6f}")
        print(f"Reabsorbed [%]                  {100*r.reabsorbed_m2/r.outgoing_m2:12.6f}")
        print(f"Cut off before return [%]       {100*r.lost_m2/r.outgoing_m2:12.6f}")
        if r.returned_m2 > 0:
            print(f"Mean return delay [ms]          {1.e3*r.mean_delay_s:12.6f}")
            print(f"RMS lateral displacement [km]  {1.e-3*r.rms_displacement_m:12.6f}")


def projected(emission_model, sample, sphere):
    """Steady column at a normal-field site, with the actual lunar radius."""
    wind, emission, line = wind_case(emission_model, sample)
    flow = np.linalg.norm(line.convection_mps)
    if sphere:
        s = solve_crossflow_sphere(wind, emission, radius_m=RADIUS_M, transverse_speed_mps=flow,
                                   solar_cosine=line.normal[0])
        print("Steady spherical dayside, linear projected exterior.")
    else:
        s = solve_crossflow_disk(wind, emission, radius_m=RADIUS_M, transverse_speed_mps=flow)
        print("Steady disk, linear exterior.")
    layer = s.layer
    print(f"Wind date                       {sample.date:>13s}")
    print(f"Transverse flow [km/s]           {s.transverse_speed_mps*1.e-3:12.6f}")
    print(f"Wall vs wind [V]                 {layer.wall_potential_v:12.6f}")
    print(f"Inner minimum vs wind [V]        {layer.minimum_potential_v:12.6f}")
    print(f"Wall vs edge [V]                 {layer.wall_potential_v-layer.edge_potential_v:12.6f}")
    print(f"Wall to minimum [m]              {layer.minimum_height_m:12.6f}")
    print(f"Ion density change estimate [%]  {layer.ion_density_change*100:12.6f}")
    lo, hi = s.field_bounds_v_m
    print(f"Exterior E range bound [uV/m]    {lo*1.e6:12.6f}{hi*1.e6:12.6f}")
    print(f"VDF fraction lower bound         {s.distribution_fraction_lower_bound:12.6f}")
    print(f"Integral of exterior phi [V km]  {s.potential_integral_vm*1.e-3:16.4f}")
    if not sphere:
        # Match the chords of a flattened dayside projection by scaling h/R.
        fraction = .5*(1.+line.normal[0])
        above = s.exterior_voltage_at(100.e3/fraction)
        print(f"Daylit chord radius [km]         {RADIUS_M*fraction*1.e-3:12.6f}")
        print(f"Wall vs 100 km, daylit width [V] {layer.wall_potential_v-above:12.6f}")
    z = np.array([0., .5*layer.minimum_height_m, layer.minimum_height_m, 50., 100., 1.e3, 100.e3,
                  RADIUS_M, 4.*RADIUS_M, 40.*RADIUS_M, 200.*RADIUS_M])
    r = s.profile_at(z)
    print(f"Wall vs 100 km [V]               {r.potential_v[0]-r.potential_v[6]:12.6f}")
    print("Composite column from the wall [m]   phi [V]   E [V/m]")
    for height, voltage, field in zip(r.z_m, r.potential_v, r.electric_field_v_m):
        print(f"{height:18.5e}{voltage:16.8f}{field:16.6e}")
    print("Exterior from edge h/R, phi [V], E [uV/m], half L1 wind mismatch [%]")
    for h in (0., 100.e3/RADIUS_M, 1., 2., 4., 10., 20., 40.):
        p = s.exterior_at(h*RADIUS_M)
        print(f"{h:12.6f}{p.potential_v:12.6f}{p.field_v_m*1.e6:12.6f}{100*p.mismatch_fraction:12.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--age", type=float, help="end time in inverse plasma frequencies")
    parser.add_argument("--velocity-cells", type=int)
    steady = parser.add_mutually_exclusive_group()
    for name in ("disk", "sphere"):
        steady.add_argument("--"+name, nargs="?", const=JULY.date, choices=SAMPLES,
                            help=f"steady {name}, with optional Wind date (19960708 or 19960523)")
    parser.add_argument("--oblique", action="store_true", help="compare the measured field and no field at noon")
    parser.add_argument("--samples-per-cell", type=int, help="velocity quadrature for --oblique")
    parser.add_argument("--cells-per-debye", type=int, help="spatial resolution for --oblique")
    parser.add_argument("--emission", choices=("maxwellian", "uv", "uv-tail"), default="maxwellian")
    parser.add_argument("--track-emission", action="store_true", help="resolve wall and wind origins")
    args = parser.parse_args()
    if args.disk or args.sphere:
        if (args.oblique or args.track_emission or args.age is not None or args.velocity_cells is not None
                or args.samples_per_cell is not None or args.cells_per_debye is not None):
            parser.error("--disk and --sphere take only --emission and a Wind date")
        projected(args.emission, SAMPLES[args.disk or args.sphere], args.sphere is not None)
        return
    if args.oblique:
        if args.velocity_cells is not None or args.track_emission:
            parser.error("--velocity-cells and --track-emission belong to the normal-velocity calculation")
        grid = 8 if args.cells_per_debye is None else args.cells_per_debye
        if grid <= 0:
            parser.error("--cells-per-debye must be positive")
        ppc = 32 if args.samples_per_cell is None else args.samples_per_cell
        opt = MagnetizedOptions(grid, ppc, .5/grid, sequence=17)
        oblique(args.emission, 32. if args.age is None else args.age, opt)
        return
    if args.samples_per_cell is not None or args.cells_per_debye is not None:
        parser.error("use --oblique to change the characteristic quadrature")
    wind, emission, line = wind_case(args.emission)
    print(f"Sun angle from normal [deg]     {np.degrees(np.arccos(line.normal[0])):12.6f}")
    print(f"Line contact age [s]            {line.age_s:12.6f}")

    # A field-free, neutral far end is impossible for a floating steady
    # plane at this incidence if the electron lower bound exceeds n_i.
    lower = steady_density_lower_bound(wind, emission)
    print(f"Steady far n_e lower bound [cm-3] {lower*1e-6:12.6f}")
    print(f"Required far n_i [cm-3]           {wind.ion_density_m3*1e-6:12.6f}")

    # Even allowing reflection of thermal ions, test every profile up to
    # a generous voltage ceiling. This is a bound, not a predicted peak.
    ions = KineticWind(wind.electrons, wind.ion_temperature_ev)
    test = steady_ion_reflection_bound(ions, emission, potential_ceiling_v=50.)
    print(f"M<=50 V, max reflected n_i [cm-3] {test.reflected_ion_upper_m3*1e-6:12.6f}")
    print(f"M<=50 V, n_e-n_i bound [cm-3]     {test.excess_lower_m3*1e-6:12.6f}")

    # An asymptotic estimate assuming a separated minimum and uniform
    # ion density. The time evolution below makes neither assumption.
    try:
        valley = solve_crossflow_layer(wind, emission)
    except ArithmeticError:
        print("Steady inner layer unresolved")
    else:
        print(f"Steady layer edge vs wind [V]   {valley.edge_potential_v:12.6f}")
        print(f"Steady layer wall vs wind [V]   {valley.wall_potential_v:12.6f}")
        print(f"Steady layer wall vs edge [V]   {valley.wall_potential_v - valley.edge_potential_v:12.6f}")
        print(f"Steady layer minimum height [m] {valley.minimum_height_m:12.6f}")
        print(f"Steady layer wall field [V/m]   {valley.electric_field_v_m[0]:12.6f}")
        print(f"Ion density change estimate [%] {100 * valley.ion_density_change:12.6f}")
        # Conditional test for a planar exterior depending on z/t. Sample
        # separated incident velocities, allowing 1e-5 thermal speeds of
        # numerical uncertainty in each upstream velocity.
        v0 = np.sqrt(QE*wind.electrons[0].temperature_ev / wind.electron_mass_kg)
        drop = 0.
        for target in ([.07, .10, .15, .23], [.001, .01, .04, .15]):
            j = valley.inward_speed_mps.searchsorted(v0*np.array(target))
            bound = similarity_drop_lower_bound(valley.inward_speed_mps[j], valley.wind_inward_speed_mps[j],
                                                1.e-5*v0, electron_mass_kg=wind.electron_mass_kg)
            drop = max(drop, bound)
        print(f"Min. similarity drop [mV]       {1.e3*drop:12.6f}")
        # Dropping below both the edge and the undisturbed wind requires
        # an interior global minimum. The trace test checks this separately.
        if drop > max(0., valley.edge_potential_v) and valley.similarity_minimum_excluded:
            print("Smooth constant-density similarity exterior excluded for this inner candidate.")
        else:
            print("Similarity exterior tests inconclusive.")

    options = ConnectionOptions(velocity_cells=768 if args.velocity_cells is None else args.velocity_cells,
                                outer_step_debye=4., track_emission=args.track_emission)
    s = solve_connection(wind, emission, end_omega_pe_t=100. if args.age is None else args.age, options=options)
    print(f"Column mean time [s]            {s.mean_time_s:12.6g}")
    print(f"Reference Debye length [m]      {s.debye_length_m:12.6f}")
    print(f"Wall relative to wind [V]       {s.wall_potential_v:12.6f}")
    print(f"Wall temporal deviation [V]     {s.potential_std_v[0]:12.6f}")
    print(f"Profile minimum [V]             {s.minimum_potential_v:12.6f}")
    # Full-run energy balance, relative to all injected normal kinetic energy.
    print(f"Electron residual/emission [%]  {100*s.electron_energy.residual_j_m2/s.emission_energy_j_m2:12.6f}")

    # A specified local reference. It need not be a sheath edge.
    height = 10 * s.debye_length_m
    ref = s.barriers_at(height, -1)
    print(f"At 10 lengths vs wind [V]       {ref.height_potential_v:12.6f}")
    print(f"Wall vs 10 lengths [V]          {ref.wall_relative_v:12.6f}")
    k = np.argmin(abs(s.z_m - height))
    print(f"Relative std at nearest face [V]{s.wall_relative_std_v[k]:12.6f}")
    print(f"Electron wall to 10 lengths [eV]{ref.wall_to_height_ev:12.6f}")
    print(f"Electron 10 lengths to wall [eV]{ref.height_to_wall_ev:12.6f}")
    print(f"Electron 10 lengths to wind [eV]{ref.height_to_wind_ev:12.6f}")
    proton = s.barriers_at(height, 1)
    print(f"Proton 10 lengths to wall [eV]  {proton.height_to_wall_ev:12.6f}")
    if args.track_emission:
        # Time-dependent returns counted at the wall and in the cell
        # containing the observer. The latter need not reach the wall.
        flux = emission.flux_above(0.)
        returned = flux - s.emitted_electron_flux_m2_s[0]
        j = np.searchsorted(s.z_m, height, side="right") - 1
        v = s.electron_velocity_mps
        g = s.emitted_electron_vdf_s_m4[j]
        inward = -(g @ np.minimum(v, 0.)) * (v[1] - v[0])
        print(f"Emission [uA/m2]                {1.e6 * QE * flux:12.6f}")
        print(f"Returned to wall [uA/m2]        {1.e6 * QE * returned:12.6f}")
        print(f"Returning at 10 lengths [uA/m2] {1.e6 * QE * inward:12.6f}")

    # The physical 100 km observer can lie far outside the solved column.
    # In the exterior use only a uniform B and the convective E.
    source = line.ballistic_source(400.e3)
    if source is not None:
        offset = np.linalg.norm(source.position_m - line.footpoint_m)
        print(f"Guiding centre offset [km]      {offset * 1.e-3:12.6f}")
    # Illustrate the local match. Assume the same mean layer even at
    # displaced footprints. The surface normal at encounter can differ
    # from the observer's radial direction. Check the gyro phase before
    # neglecting rotation inside the layer.
    for speed in (400.e3, 1500.e3):
        hit = trace_electron_orbit((RADIUS_M + 100.e3) * line.normal, speed * line.normal,
                                   VELOCITY_MPS, FIELD_T, RADIUS_M + height)
        if hit is None:
            continue
        flight = hit.through_sheath(s, height)
        offset = np.linalg.norm(hit.position_m - (RADIUS_M + height) * line.normal)
        phase = QE * np.linalg.norm(FIELD_T) * flight.flight_time_s / ME
        print(f"Outward velocity [km/s]         {speed * 1.e-3:12.6f}")
        print(f"Helical offset at match [km]    {offset * 1.e-3:12.6f}")
        print(f"Normal energy at match [eV]     {hit.normal_energy_ev:12.6f}")
        print(f"Closest height [m]              {flight.closest_height_m:12.6f}")
        print(f"Gyro phase in layer [rad]       {phase:12.6f}")
        print("Backtrace reaches wall" if flight.reaches_wall else "Backtrace turns above wall")


if __name__ == "__main__":
    main()
