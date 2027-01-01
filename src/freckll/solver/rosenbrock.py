import math
import time
from collections import deque
from typing import Callable, Optional

import numpy as np
from astropy import units as u
from scipy.sparse import spmatrix

from ..kinetics import AltitudeSolveError
from ..types import FreckllArray
from .linear import ConservedSums, StepMatrix
from .solver import DyCallable, JacCallable, Solver, SolverOutput, convergence_test, output_step
from .transform import Transform, UnityTransform


def update_timestep(timestep: float, error: float, min_factor: float = 0.1, max_factor: float = 10.0) -> float:
    """Updates the timestep based on the error.

    Args:
        timestep: The current timestep.
        error: The estimated error, as a fraction of the tolerance.
        min_factor: The smallest factor to change the timestep by.
        max_factor: The largest factor to change the timestep by.

    """
    return timestep * min(max_factor, max(min_factor, 0.9 / math.sqrt(max(error, 1e-10))))


def step_second_order_rosenbrock(
    f: DyCallable,
    f_y: FreckllArray,
    jac_y: spmatrix,
    y: FreckllArray,
    t: float,
    h: float,
    num_species: int,
    dilution_rate: Optional[Callable[[FreckllArray], FreckllArray]] = None,
    conserved: Optional[ConservedSums] = None,
    transport: Optional[Callable[[FreckllArray], FreckllArray]] = None,
) -> Optional[tuple[FreckllArray, FreckllArray]]:
    """Single step of the second-order Rosenbrock method.

    Implementation based on VULCAN paper Tsai et al 2017 ApJS 228 Eq. A9

    Args:
        f: The function to integrate.
        f_y: The value of f at y.
        jac_y: The Jacobian of f at y.
        y: The current solution.
        t: The current time.
        h: The timestep.
        num_species: The number of species in each layer.
        dilution_rate: The rate at which each element of y is diluted, if jac_y takes it as zero.
        conserved: The sums over species that reactions do not change at y.
        transport: The rate of change of y by transport alone.

    Returns:
        The new solution and its error, or None if the step failed.

    """
    gamma = 1 + 1 / math.sqrt(2)
    # Supress RuntimeWarning
    with np.errstate(all="ignore"):
        try:
            matrix = StepMatrix(jac_y, gamma * h, num_species, y, conserved)
        except RuntimeError:  # Singular matrix
            return None

        def solve(rhs: FreckllArray, without: Optional[FreckllArray] = None) -> FreckllArray:
            x = matrix.solve(rhs, without)
            if dilution_rate is not None:
                # Dilution keeps the sum of each layer, but rounding errors in it add up in long steps
                layers = y.reshape(-1, num_species)
                growth = x.reshape(layers.shape).sum(axis=1) / layers.sum(axis=1)
                x = x - y * np.repeat(growth, num_species)
            return x

        k1 = solve(f_y, None if transport is None else transport(y))

        y_stage = y + h * k1
        new_f = f(t, y_stage) - 2 * k1
        if dilution_rate is not None:
            # Dilute y instead of y_stage, as jac_y does not have the dilution of the change in between
            new_f += h * k1 * dilution_rate(y_stage)

        if np.any(np.isnan(new_f)):
            return None

        k2 = solve(new_f, None if transport is None else transport(y_stage) - 2 * k1)

        y_new = y + (1.5 * k1 + 0.5 * k2) * h

        y1 = y + k1 * h
        error = np.abs(y_new - y1)

    return y_new, error


class Rosenbrock(Solver):
    r"""Second-order Rosenbrock solver for stiff ODEs.

    Implementation based on VULCAN paper Tsai et al 2017 ApJS 228 (Appendix A)

    We solve first for $k_1$ and then for $k_2$ using the implicit method.

    Where $k_1$ is defined as:

    $$(I - \gamma h J) k_1 = f(t, y)$$

    And $k_2$ is defined as:

    $$(I - \gamma h J) k_2 = f(t, y + h k_1) - 2 k_1$$

    Where $\gamma = 1 + \frac{1}{\sqrt{2}}$.

    The new value of y is then given by:

    $$y_{new} = y + (1.5 k_1 + 0.5 k_2) h$$

    The error is estimated as:

    $$error = \max \frac{|y_{new} - (y + k_1 h)|}{atol + rtol \max(y, y_{new})}$$

    The step is rejected if $error > 1$. In both cases the next timestep is:

    $$h_{new} = 0.9 h \, error^{-0.5}$$

    limited to between `timestep_reject_factor` and 10 times the current one.


    """

    # The steady state does not depend on rtol, so favour speed
    default_atol = 1e-15
    default_rtol = 0.5

    # Fast reactions that are still settling give a large dilution rate that fades at once. Keeping it
    # for a whole step would scale all species by a wrong factor. Steady states do not change, as f is
    # zero there.
    jacobian_has_dilution_rate = False

    def _run_solver(  # noqa: C901
        self,
        f: DyCallable,
        jac: JacCallable,
        y0: FreckllArray,
        t0: float,
        t1: float,
        num_species: int,
        transform: Transform,
        atol: float = default_atol,
        rtol: float = default_rtol,
        df_criteria: float = 1e-3,
        dfdt_criteria: float = 1e-8,
        initial_step: float = 1e-13,
        timestep_reject_factor: float = 0.1,
        minimum_step: float = 1e-16,
        tiny: float = 1e-50,
        nevals: int = 200,
        strict: bool = False,
        maxiter: Optional[int] = 1000,
        max_solve_time: Optional[u.Quantity] = None,
        dilution_rate: Optional[Callable[[FreckllArray], FreckllArray]] = None,
        conserved_sums: Optional[Callable[[FreckllArray], ConservedSums]] = None,
        transport: Optional[Callable[[FreckllArray], FreckllArray]] = None,
        **kwargs,
    ) -> SolverOutput:
        """Solve the ODE using the Rosenbrock method.

        Args:
            f: The function to integrate.
            jac: The Jacobian of the function.
            y0: The initial conditions.
            t0: The initial time.
            t1: The final time.
            num_species: The number of species in the system.
            atol: The absolute tolerance.
            rtol: The relative tolerance.
            df_criteria: The criteria for convergence.
            dfdt_criteria: The criteria for convergence.
            initial_step: The initial step size.
            timestep_reject_factor: The factor to reduce the timestep by when a step fails, and
                the most it is reduced by when the error is too large.
            minimum_step: The minimum step size.
            tiny: A small value to avoid division by zero.
            neval: The number of time evaluations to store.
            strict: If True, reject negative values.
            maxiter: The maximum number of iterations.
            max_solve_time: The maximum time to spend solving the ODE.
            dilution_rate: The rate at which each element of y is diluted, if jac takes it as zero.
            transport: The rate of change of y by transport alone. Needed for conserved_sums.
            conserved_sums: The sums over species that reactions do not change, for each y.
        """
        if atol < 1e-20:
            self.warning("atol of %4.2E is below what double precision can follow, the solver may stall", atol)

        h = initial_step
        y = np.copy(y0)

        f_eval = 0
        jac_eval = 0

        ys = [y]
        ts = [t0]

        track_y = deque(maxlen=3)
        track_t = deque(maxlen=3)
        track_y.append(y)
        track_t.append(t0)

        t = t0
        iterations = 0
        success = False

        # Known once y is accepted, and still valid if the step from it is rejected
        f_y = None
        jac_y = None
        conserved = None

        if max_solve_time is not None:
            max_solve_time = max_solve_time.to(u.s).value

        start_time = time.time()

        start_t = math.log10(max(t0, 1e-6))
        end_t = math.log10(t1)
        t_evals = np.logspace(start_t, end_t, nevals)
        t_eval_index = 0
        while t < t1:
            # Step the solver
            iterations += 1
            current_time = time.time() - start_time
            # Break if the maximum number of iterations is reached
            if maxiter and iterations > maxiter:
                self.info("Maximum iterations reached")
                break

            if max_solve_time is not None and current_time > max_solve_time:
                self.info("Maximum solve time reached")
                success = False
                break

            # Do not step past the end
            h = min(h, t1 - t)

            y_transform = transform.transform(y)

            # NaN marks a failed step
            error = np.nan
            try:
                if f_y is None:
                    f_y = f(t, y_transform)
                    f_eval += 1
                if jac_y is None:
                    jac_y = jac(t, y_transform)
                    jac_eval += 1
                    if conserved_sums is not None:
                        conserved = conserved_sums(y)
                f_eval += 1
                result = step_second_order_rosenbrock(
                    f, f_y, jac_y, y_transform, t, h, num_species, dilution_rate, conserved, transport
                )
                if result is not None:
                    y_new, y_error = result
                    y_new = transform.inverse_transform(y_new)

                    # If we are under strict conditions then the step fails if values are negative.
                    if not strict and isinstance(transform, UnityTransform):
                        y_new = np.maximum(y_new, tiny)

                    test_f = f(t + h, transform.transform(y_new))
                    f_eval += 1

                    if np.all(np.isfinite(y_new) & np.isfinite(test_f) & (y_new >= 0)):
                        # Convert the error from the transformed variable to y
                        y_error = y_error / np.abs(transform.derivative(y_new))
                        error = np.amax(y_error / (atol + rtol * np.maximum(y, y_new)))
            except AltitudeSolveError:
                self.info("Altitude solve error")
                self.info("Y values: %s %s", y.min(), y.max())

            if not error <= 1:
                self.info("Rejected step of %4.2E, error/tolerance: %4.2E", h, error)
                h = h * timestep_reject_factor if np.isnan(error) else update_timestep(h, error, timestep_reject_factor)
                if h < minimum_step:
                    self.info("Minimum step size reached")
                    break
                continue

            # Accept the step
            track_y.append(y_new)
            y = np.copy(y_new)
            f_y = test_f
            jac_y = None

            t += h
            track_t.append(t)

            h = update_timestep(h, error)
            output_step(t, test_f, self)

            while t_eval_index < len(t_evals) and t >= t_evals[t_eval_index]:
                # We need to interpolate if we've stepped past the t_eval point
                if len(ts) >= 2:  # Need at least two points to interpolate
                    t_prev = track_t[-2]
                    y_prev = track_y[-2]
                    # Linear interpolation between previous and current point
                    alpha = (t_evals[t_eval_index] - t_prev) / (t - t_prev)
                    y_interp = y_prev + alpha * (y - y_prev)
                    ys.append(y_interp)
                    ts.append(t_evals[t_eval_index])
                else:
                    # If this is the first step, just use the current value
                    ys.append(y)
                    ts.append(t_evals[t_eval_index])
                t_eval_index += 1
            if t >= t1:
                self.info("Reached the end of the integration range")
                success = True
                break

            if convergence_test(track_y, track_t, y0, self, atol, df_criteria, dfdt_criteria):
                self.info("Converged to the solution")
                success = True
                break
        if t != ts[-1]:
            ys.append(y)
            ts.append(t)

        extra = {}

        if not success:
            extra["dndt"] = f(t, y)
            extra["jac"] = jac(t, y)

        return {
            "num_dndt_evals": f_eval,
            "num_jac_evals": jac_eval,
            "success": success,
            "times": ts,
            "y": ys,
            **extra,
        }
