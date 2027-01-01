"""Handles solving of ODE."""

from functools import partial
from typing import Callable, NamedTuple, Optional, TypedDict

import numpy as np
from astropy import units as u
from scipy.sparse import spmatrix

from ..log import Loggable
from ..network import ChemicalNetwork, PhotoChemistry
from ..ode import Stoichiometry
from ..reactions.data import Reaction
from ..species import SpeciesFormula
from ..types import FreckllArray
from .linear import ConservedSums
from .transform import Log10Transform, LogitTransform, LogTransform, Transform, UnityTransform


class StellarFluxData(TypedDict):
    wavelength: u.Quantity
    incident_flux: u.Quantity
    incident_angle: u.Quantity


class PlanetOutputData(TypedDict):
    """TypedDict for planet output data."""

    radius: u.Quantity
    mass: u.Quantity
    distance: Optional[u.Quantity] = None
    albedo: Optional[float] = None


class Solution(TypedDict):
    """TypedDict for solver output."""

    success: bool
    initial_vmr: FreckllArray
    num_jacobian_evals: int
    num_dndt_evals: int
    temperature: u.Quantity
    pressure: u.Quantity
    density: u.Quantity
    vmr: FreckllArray
    kzz: u.Quantity
    planet: PlanetOutputData
    times: FreckllArray
    species: list[SpeciesFormula]
    masses: u.Quantity
    vmr: FreckllArray
    stellar_flux: Optional[StellarFluxData] = None


class SolverOutput(TypedDict):
    """TypedDict for solver output."""

    num_jac_evals: int
    num_dndt_evals: int
    success: bool
    times: FreckllArray
    y: FreckllArray


DyCallable = Callable[[float, FreckllArray], FreckllArray]
JacCallable = Callable[[float, FreckllArray], spmatrix]


def convergence_test(
    ys: list[FreckllArray],
    t: list[float],
    y0: FreckllArray,
    logger: Loggable,
    atol: float = 1e-25,
    df_criteria: float = 1e-3,
    dfdt_criteria: float = 1e-8,
) -> bool:
    """Test for convergence of the solution.

    Args:
        ys: The solution.
        t: The time points.
        y0: The initial conditions.
        logger: The logger.
        atol: The absolute tolerance.
        df_criteria: The criteria for convergence.
        dfdt_criteria: The criteria for convergence.

    Returns:
        True if the solution converged, False otherwise.

    """
    if len(ys) < 2:
        return False

    current_y = np.copy(ys[-1])
    previous_y = np.copy(ys[-2])

    # dy = np.abs(current_y - previous_y)/ys[-1]
    dy = np.abs(current_y - previous_y) / current_y

    dy[current_y < atol] = 0

    dy = np.amax(np.abs(dy))
    dydt = dy / (t[-1] - t[-2])

    logger.info("Convergence test: dy: %4.2E, dydt: %4.2E", dy, dydt)

    return dy < df_criteria and dydt < dfdt_criteria


def output_step(t, y, logger: Loggable = None) -> bool:
    """Output the current step of the solver.

    Args:
        t: The time.
        y: The solution.
        logger: The logger.
    """

    final = y
    logger.info(
        "ydot sum/min/max: %4.2E / %4.2E / %4.2E Time/log(Time): %4.2E / %4.2E",
        final.sum(),
        final.min(),
        final.max(),
        t,
        np.log10(t),
    )


class AtmosphereState(NamedTuple):
    """Everything the rate of change and its Jacobian share at one VMR."""

    dvmr_dt: FreckllArray
    """Rate of change from reactions and vertical transport, without dilution."""
    transport: FreckllArray
    """Rate of change from vertical transport alone."""
    stoichiometry: Stoichiometry
    rates: FreckllArray
    """Density rate of each reaction."""
    number_density: u.Quantity
    vertical_args: dict


def evaluate_atmosphere(
    vmr: FreckllArray,
    *,
    density: u.Quantity,
    temperature: u.Quantity,
    pressure: u.Quantity,
    kzz: u.Quantity,
    planet_radius: u.Quantity,
    planet_mass: u.Quantity,
    masses: u.Quantity,
    network: ChemicalNetwork,
    get_stoichiometry: Callable[[list[Reaction]], Stoichiometry],
    photochemistry: Optional[PhotoChemistry] = None,
    enable_diffusion: bool = True,
    enable_settling: bool = True,
) -> AtmosphereState:
    """Evaluate the chemistry and vertical transport for the given VMR."""
    from ..chegp import compute_dndt_vertical
    from ..diffusion import molecular_diffusion_fuller
    from ..distill import ksum
    from ..kinetics import alpha_term, solve_altitude_profile

    density = density.to(u.cm**-3)
    mu = ksum(masses[:, None].value * vmr, k=4) << masses.unit
    altitude = solve_altitude_profile(temperature, mu, pressure, planet_mass, planet_radius).to(u.km)
    number_density = density * vmr

    mole_diffusion = molecular_diffusion_fuller(network.species, number_density, temperature, pressure) * float(
        enable_diffusion
    )

    vertical_args = {
        "vmr": vmr,
        "altitude": altitude,
        "Ro": planet_radius,
        "planet_mass": planet_mass,
        "density": density,
        "masses": masses,
        "mu": mu,
        "T": temperature,
        "diffusion": mole_diffusion,
        "Kzz": kzz,
        "alpha": alpha_term(network.species, vmr),
        "enable_settling": enable_settling,
    }

    reactions = network.compute_reactions(vmr, with_production_loss=False)
    if photochemistry is not None:
        reactions = reactions + photochemistry.compute_reactions(number_density, altitude)
    stoichiometry = get_stoichiometry(reactions)
    rates = np.array([r.dens_krate for r in reactions])

    transport = compute_dndt_vertical(**vertical_args)

    return AtmosphereState(
        dvmr_dt=stoichiometry.reaction_terms(rates) / density.value + transport,
        transport=transport,
        stoichiometry=stoichiometry,
        rates=rates,
        number_density=number_density,
        vertical_args=vertical_args,
    )


def remember_last(function: Callable[[FreckllArray], AtmosphereState]) -> Callable[[FreckllArray], AtmosphereState]:
    """Return the previous result if called again with the same array.

    Solvers ask for the rate of change and the Jacobian at the same point.
    """
    last_input = last_result = None

    def wrapper(array: FreckllArray) -> AtmosphereState:
        nonlocal last_input, last_result
        if last_input is None or not np.array_equal(array, last_input):
            last_result = function(array)
            # Solvers may reuse the memory of their arrays
            last_input = array.copy()
        return last_result

    return wrapper


def remember_stoichiometry(num_species: int) -> Callable[[list[Reaction]], Stoichiometry]:
    """Return the previous stoichiometry for as long as the reactions stay the same."""
    last = None

    def wrapper(reactions: list[Reaction]) -> Stoichiometry:
        nonlocal last
        if last is None or not last.matches(reactions):
            last = Stoichiometry(reactions, num_species)
        return last

    return wrapper


def dndt(
    t: float,
    y: FreckllArray,
    evaluate: Callable[[FreckllArray], AtmosphereState],
    vmr_shape: tuple[int, int],
    transform: Transform,
) -> FreckllArray:
    """Calculate the rate of change of the VMR."""
    from ..ode import convert_fm_to_y, convert_y_to_fm, dilution_term

    y = transform.inverse_transform(y)
    vmr = convert_y_to_fm(y, *vmr_shape)
    dvmr_dt = evaluate(vmr).dvmr_dt

    return convert_fm_to_y(dvmr_dt + dilution_term(dvmr_dt, vmr)) * transform.derivative(y)


def dilution_rate(
    y: FreckllArray, evaluate: Callable[[FreckllArray], AtmosphereState], vmr_shape: tuple[int, int]
) -> FreckllArray:
    """Calculate the rate at which each VMR is diluted by the gain in molecules of its layer."""
    from ..ode import convert_fm_to_y, convert_y_to_fm

    vmr = convert_y_to_fm(y, *vmr_shape)
    rate = np.sum(evaluate(vmr).dvmr_dt, axis=0) / np.sum(vmr, axis=0)
    return convert_fm_to_y(np.broadcast_to(rate, vmr_shape))


def transport_rate(
    y: FreckllArray, evaluate: Callable[[FreckllArray], AtmosphereState], vmr_shape: tuple[int, int]
) -> FreckllArray:
    """Calculate the rate of change of the VMR by vertical transport alone."""
    from ..ode import convert_fm_to_y, convert_y_to_fm

    return convert_fm_to_y(evaluate(convert_y_to_fm(y, *vmr_shape)).transport)


def conserved_sums(
    y: FreckllArray,
    evaluate: Callable[[FreckllArray], AtmosphereState],
    vmr_shape: tuple[int, int],
    species: list[SpeciesFormula],
) -> Optional[ConservedSums]:
    """Calculate the sums over species that reactions and dilution do not change.

    Dilution changes the atoms of all elements by the same factor, so these are the atoms of each
    element relative to those of the most abundant one.

    Args:
        y: The VMR.
        evaluate: The function that evaluates the atmosphere.
        vmr_shape: The number of species and layers.
        species: The species.

    Returns:
        The sums, or None if the reactions do not conserve at least two elements.
    """
    from ..chegp import compute_jacobian_sparse
    from ..ode import convert_y_to_fm

    vmr = convert_y_to_fm(y, *vmr_shape)
    state = evaluate(vmr)
    elements = sorted({element for s in species for element in s.composition_dict})
    atoms = np.array([[s.composition_dict.get(element, (0,))[0] for s in species] for element in elements])
    atoms = atoms[state.stoichiometry.conserves(atoms) & np.any(atoms @ vmr > 0, axis=1)]
    if len(atoms) < 2:
        return None
    total = atoms @ vmr
    reference = np.argmax(total.sum(axis=1))
    others = np.arange(len(atoms)) != reference

    # Layers are in reverse order in y
    ratio = (total[others] / total[reference]).T[::-1]
    return ConservedSums(
        weights=atoms[others] - ratio[:, :, None] * atoms[reference],
        transport=compute_jacobian_sparse(**state.vertical_args).diagonal().reshape(vmr_shape[::-1]),
    )


def jac(
    t: float,
    y: FreckllArray,
    evaluate: Callable[[FreckllArray], AtmosphereState],
    vmr_shape: tuple[int, int],
    transform: Transform,
    has_dilution_rate: bool = True,
) -> spmatrix:
    """Calculate the Jacobian of the rate of change of the VMR.

    Without the dilution rate it only has the change of that rate, as if it is zero at this point.
    """
    from ..chegp import compute_jacobian_sparse
    from ..ode import (
        construct_dilution_jacobian_sparse,
        convert_fm_to_y,
        convert_y_to_fm,
        dilution_term,
    )

    y = transform.inverse_transform(y)
    vmr = convert_y_to_fm(y, *vmr_shape)
    state = evaluate(vmr)
    f = state.dvmr_dt

    vert_mat = compute_jacobian_sparse(**state.vertical_args)
    react_mat = state.stoichiometry.jacobian(state.rates, state.number_density.value)
    total_mat = vert_mat + react_mat + construct_dilution_jacobian_sparse(react_mat, f * has_dilution_rate, vmr)

    return transform.transform_jacobian(total_mat, y, convert_fm_to_y(f + dilution_term(f, vmr)))


class Solver(Loggable):
    default_atol = 1e-25
    default_rtol = 1e-2

    # Whether the Jacobian assumes that the current dilution rate lasts
    jacobian_has_dilution_rate = True

    def __init__(self, network: ChemicalNetwork, photochemistry: Optional[PhotoChemistry] = None):
        """Initialize the solver."""
        super().__init__()
        self.set_network(network, photochemistry)

        self.temperature: Optional[u.Quantity] = None
        self.pressure: Optional[u.Quantity] = None
        self.kzz: Optional[u.Quantity] = None
        self.planet_radius: Optional[u.Quantity] = None
        self.planet_mass: Optional[u.Quantity] = None
        self.alpha: float | FreckllArray = 0.0

    def set_network(
        self,
        network: ChemicalNetwork,
        photochemistry: Optional[PhotoChemistry] = None,
    ) -> None:
        """Set the chemical network and photochemistry.

        Args:
            network: The chemical network.
            photochemistry: The photochemistry, if present.

        """
        self.network = network
        self.photochemistry = photochemistry

    def _run_solver(
        self,
        f: DyCallable,
        jac: JacCallable,
        y0: FreckllArray,
        t0: float,
        t1: float,
        num_species: int,
        transform: Transform = UnityTransform,
        **kwargs: dict,
    ) -> SolverOutput:
        """Run the solver."""
        raise NotImplementedError("Solver not implemented.")

    def set_system_parameters(
        self,
        *,
        temperature: Optional[u.Quantity] = None,
        pressure: Optional[u.Quantity] = None,
        kzz: Optional[u.Quantity] = None,
        planet_radius: Optional[u.Quantity] = None,
        planet_mass: Optional[u.Quantity] = None,
        alpha: Optional[float | FreckllArray] = None,
    ) -> None:
        """Set the system parameters.

        Args:
            temperature: The temperature.
            pressure: The pressure.
            kzz: The eddy diffusion coefficient.
            planet_radius: The planet radius.
            planet_mass: The planet mass.
        """
        self.temperature = temperature if temperature is not None else self.temperature
        self.pressure = pressure if pressure is not None else self.pressure
        self.kzz = kzz if kzz is not None else self.kzz
        self.planet_radius = planet_radius if planet_radius is not None else self.planet_radius
        self.planet_mass = planet_mass if planet_mass is not None else self.planet_mass

        self.debug("Setting system parameters: temperature: %s, pressure: %s, kzz: %s", temperature, pressure, kzz)
        self.debug("Planet radius: %s, planet mass: %s", planet_radius, planet_mass)
        self.info("System parameters set. Compiling reactions.")
        self.network.compile_reactions(self.temperature, self.pressure)
        if self.photochemistry is not None:
            self.info("Compiling photochemistry.")
            self.photochemistry.compile_chemistry(
                self.temperature,
                self.pressure,
            )

    def solve(
        self,
        vmr: FreckllArray,
        t_span: tuple[float, float],
        enable_diffusion: bool = False,
        enable_settling: bool = False,
        transform: Transform = None,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
        df_criteria: float = 1e-3,
        dfdt_criteria: float = 1e-8,
        **solver_kwargs,
    ) -> Solution:
        """Solve the ODE.

        Args:
            vmr: The initial VMR.
            t_span: The time span.
            enable_diffusion: Whether to enable molecular diffusion.
            enable_settling: Whether to enable settling.
            transform: The transform to use. The log, log10 and logit transforms are accepted
                but ignored with a warning, as long runs do not converge with them.
            atol: The absolute tolerance. If None, the default of the solver is used.
            rtol: The relative tolerance. If None, the default of the solver is used.
            df_criteria: The criteria for convergence.
            dfdt_criteria: The criteria for convergence.
            **solver_kwargs: Additional arguments for the solver.

        Returns:
            SolverOutput: The solver output.

        """
        from ..kinetics import air_density
        from ..ode import convert_fm_to_y, convert_y_to_fm

        # Names used by the input files and the TauREx plugin
        df_criteria = solver_kwargs.pop("dn_crit", df_criteria)
        dfdt_criteria = solver_kwargs.pop("dndt_crit", dfdt_criteria)

        if transform is None:
            transform = UnityTransform()
        elif isinstance(transform, (LogTransform, Log10Transform, LogitTransform)):
            # Steps in these variables do not conserve the elements and long runs never converge
            self.warning("%s is ignored, the solver steps in normal variables", transform.__class__.__name__)
            transform = UnityTransform()
        density = air_density(self.temperature, self.pressure)
        self.info("Using Transform: %s", transform.__class__.__name__)
        evaluate = remember_last(
            partial(
                evaluate_atmosphere,
                density=density,
                temperature=self.temperature,
                pressure=self.pressure,
                kzz=self.kzz,
                planet_radius=self.planet_radius,
                planet_mass=self.planet_mass,
                masses=self.network.masses,
                network=self.network,
                get_stoichiometry=remember_stoichiometry(len(self.network.species)),
                photochemistry=self.photochemistry,
                enable_diffusion=enable_diffusion,
                enable_settling=enable_settling,
            )
        )
        f = partial(dndt, evaluate=evaluate, vmr_shape=vmr.shape, transform=transform)
        jacobian = partial(jac, evaluate=evaluate, vmr_shape=vmr.shape, transform=transform)

        self.debug("Solving with %s solver", self.__class__.__name__)
        y0 = convert_fm_to_y(vmr)

        if not self.jacobian_has_dilution_rate and isinstance(transform, UnityTransform):
            jacobian = partial(jacobian, has_dilution_rate=False)
            solver_kwargs["dilution_rate"] = partial(dilution_rate, evaluate=evaluate, vmr_shape=vmr.shape)
            solver_kwargs["transport"] = partial(transport_rate, evaluate=evaluate, vmr_shape=vmr.shape)
            solver_kwargs["conserved_sums"] = partial(
                conserved_sums, evaluate=evaluate, vmr_shape=vmr.shape, species=self.network.species
            )

        num_species = vmr.shape[0]
        solver_output = self._run_solver(
            f,
            jacobian,
            y0,
            t_span[0],
            t_span[1],
            num_species,
            transform=transform,
            atol=self.default_atol if atol is None else atol,
            rtol=self.default_rtol if rtol is None else rtol,
            df_criteria=df_criteria,
            dfdt_criteria=dfdt_criteria,
            **solver_kwargs,
        )

        self.info("Number of Jacobian evaluations: %d", solver_output["num_jac_evals"])
        self.info("Number of dndt evaluations: %d", solver_output["num_dndt_evals"])
        self.info("Success: %s", solver_output["success"])

        if solver_output["success"]:
            self.info("Solver completed successfully.")

        vmrs = np.array([convert_y_to_fm(ys, *vmr.shape) for ys in solver_output["y"]])
        no_norm_vmrs = vmrs
        vmrs = vmrs / np.sum(vmrs, axis=1, keepdims=True)

        planet_data = {
            "radius": self.planet_radius,
            "mass": self.planet_mass,
        }
        stellar_data = {}
        if self.photochemistry is not None and self.photochemistry.spectra is not None:
            stellar_data = {
                "stellar_flux": {
                    "wavelength": self.photochemistry.spectra.wavelength,
                    "incident_flux": self.photochemistry.incident_flux,
                    "incident_angle": self.photochemistry.incident_angle,
                }
            }
            planet_data["distance"] = self.photochemistry.planet_distance
            planet_data["albedo"] = self.photochemistry.albedo

        result = {
            "initial_vmr": vmr,
            "success": solver_output["success"],
            "num_jacobian_evals": solver_output["num_jac_evals"],
            "num_dndt_evals": solver_output["num_dndt_evals"],
            "temperature": self.temperature,
            "pressure": self.pressure,
            "kzz": self.kzz,
            "planet": planet_data,
            "times": np.array(solver_output["times"]),
            "vmr": vmrs,
            "no_norm_vmr": no_norm_vmrs,
            "masses": self.network.masses,
            "density": density,
            "species": self.network.species,
            **stellar_data,
        }

        return result
