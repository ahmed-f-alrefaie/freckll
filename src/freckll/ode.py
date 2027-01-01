"""Module to construct the ODE system for the Freckll model."""

from collections import Counter

import numpy as np
from astropy import units as u
from scipy import sparse

from .distill import compensated_product, ksum
from .reactions.data import Reaction
from .species import SpeciesDict, SpeciesFormula
from .types import FreckllArray, FreckllArrayInt


def construct_reaction_terms(
    production_reactions: SpeciesDict[list[Reaction]],
    loss_reactions: SpeciesDict[list[Reaction]],
    species: list[SpeciesFormula],
    num_layers: int,
    k: int = 4,
) -> FreckllArray:
    """Construct all of the reaction terms."""

    reaction_terms = np.zeros((len(species), num_layers), dtype=np.float64)

    for spec_idx, spec in enumerate(species):
        production_spec = production_reactions.get(spec, [])
        loss_spec = loss_reactions.get(spec, [])
        productions = [p.dens_krate for p in production_spec]
        losses = [-ls.dens_krate for ls in loss_spec]

        all_reactions = productions + losses

        if not all_reactions:
            continue

        reaction_terms[spec_idx] = ksum(np.array(all_reactions), k=k)

    # reaction_terms = np.zeros(
    #     (len(reactions), num_species, num_layers), dtype=np.float64
    # )
    # for idx, r in enumerate(reactions):
    #     reaction_terms[idx, r.product_indices] = r.dens_krate
    #     reaction_terms[idx, r.reactants_indices] -= r.dens_krate

    return reaction_terms


def compute_index(species_id, layer_id, num_spec, num_layers):
    return species_id + (num_layers - layer_id - 1) * num_spec


def convert_fm_to_y(fm: FreckllArray) -> FreckllArray:
    num_species, num_layers = fm.shape
    species_idx = np.arange(0, num_species)
    layer_idx = np.arange(0, num_layers)
    X, Y = np.meshgrid(species_idx, layer_idx)

    y = np.zeros(shape=(num_species * num_layers))

    y[compute_index(X, Y, num_species, num_layers)] = fm[X, Y]
    return y


def convert_y_to_fm(y, num_species, num_layers):
    species_idx = np.arange(0, num_species)
    layer_idx = np.arange(0, num_layers)
    X, Y = np.meshgrid(species_idx, layer_idx)

    fm = np.empty(shape=(num_species, num_layers))

    fm[X, Y] = y[compute_index(X, Y, num_species, num_layers)]
    return fm


def construct_jacobian_reaction_terms(
    loss_reactions: SpeciesDict[list[Reaction]],
    species: list[SpeciesFormula],
    number_density: FreckllArray,
    k: int = 4,
) -> tuple[list[FreckllArrayInt], list[FreckllArrayInt], FreckllArray]:
    """Construct the Jacobian for the reaction terms.

    Args:
        loss_reactions: The loss reactions for the species.
        species: The list of species.
        number_density: The number density of the species.
        k: K-sum number (higher is more accurate)

    """
    from collections import defaultdict

    # Construct the reaction terms
    # df/dn dR/dn =

    rows = []
    cols = []
    data = []

    num_species = len(species)

    atmos_shape = number_density.shape

    num_layers = atmos_shape[1]

    layer_idx = np.arange(num_layers)

    for spec_idx, spec in enumerate(species):
        spec_density = number_density[spec_idx]
        all_reactions = loss_reactions.get(spec, [])
        if not all_reactions:
            continue

        chem_dict = defaultdict(list)
        for _react_idx, r in enumerate(all_reactions):
            for p in r.product_indices:
                chem_dict[p].append(r.dens_krate)
            for p in r.reactants_indices:
                chem_dict[p].append(-r.dens_krate)

        if not chem_dict:
            continue

        row_idx = compute_index(spec_idx, layer_idx, num_species, num_layers)
        for p, v in chem_dict.items():
            reaction_term = ksum(np.array(v), k=k) / spec_density
            col_idx = compute_index(p, layer_idx, num_species, num_layers)
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(reaction_term)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(data)


def construct_jacobian_vertical_terms(
    density: u.Quantity,
    planet_radius: float,
    planet_mass: float,
    altitude: u.Quantity,
    temperature: u.Quantity,
    mu: u.Quantity,
    masses: u.Quantity,
    molecular_diffusion: u.Quantity,
    kzz: u.Quantity,
):
    """Construct the Jacobian for the vertical terms."""
    from freckll import kinetics

    with np.errstate(all="ignore"):
        delta_z, delta_z_plus, delta_z_minus, inv_dz, inv_dz_plus, inv_dz_minus = kinetics.deltaz_terms(altitude)

        fd_plus, fd_minus = kinetics.finite_difference_terms(
            altitude,
            planet_radius,
            inv_dz,
            inv_dz_plus,
            inv_dz_minus,
        )

        diffusion_plus, diffusion_minus = kinetics.diffusive_terms(
            planet_radius,
            planet_mass,
            altitude,
            mu,
            temperature,
            masses,
            delta_z,
            delta_z_plus,
            delta_z_minus,
            inv_dz_plus,
            inv_dz_minus,
        )

        dens_plus, dens_minus = kinetics.general_plus_minus(density)
        mdiff_plus, mdiff_minus = kinetics.general_plus_minus(molecular_diffusion)
        kzz_plus, kzz_minus = kinetics.general_plus_minus(kzz)

        pd_same_p = dens_plus * (mdiff_plus * (0.5 * diffusion_plus - inv_dz_plus) - inv_dz_plus * kzz_plus) * fd_plus

        pd_same_m = (
            dens_minus * (mdiff_minus * (0.5 * diffusion_minus + inv_dz_minus) + inv_dz_minus * kzz_minus) * fd_minus
        )

        pd_same = pd_same_p + pd_same_m
        pd_p = dens_minus * (mdiff_minus * (0.5 * diffusion_minus - inv_dz_minus) - inv_dz_minus * kzz_minus) * fd_minus
        pd_m = dens_plus * (mdiff_plus * (0.5 * diffusion_plus + inv_dz_plus) + inv_dz_plus * kzz_plus) * fd_plus

        pd_same[:, 0] = (
            dens_plus[0]
            * (mdiff_plus[:, 0] * (0.5 * diffusion_plus[:, 0] - inv_dz[0]) - inv_dz[0] * kzz_plus[0])
            * fd_plus[0]
        )

        pd_m[:, 0] = (
            dens_plus[0]
            * (mdiff_plus[:, 0] * (0.5 * diffusion_plus[:, 0] + inv_dz[0]) + inv_dz[0] * kzz_plus[0])
            * fd_plus[0]
        )

        pd_same[:, -1] = (
            dens_minus[-1]
            * (mdiff_minus[:, -1] * (0.5 * diffusion_minus[:, -1] + inv_dz[-1]) + inv_dz[-1] * kzz_minus[-1])
            * fd_minus[-1]
        )

        pd_p[:, -1] = (
            dens_minus[-1]
            * (mdiff_minus[:, -1] * (0.5 * diffusion_minus[:, -1] - inv_dz[-1]) - inv_dz[-1] * kzz_minus[-1])
            * fd_minus[-1]
        )
        # pd_p[:,-1] =  pd_same[:, -1]
        # pd_p[:, 0] = 0.0
        # pd_m[:, 0] = pd_same[:, 0]
        # pd_m[:, -1] = 0.0

        # Now its time to construct the Jacobian
        pd_same /= density
        pd_p /= density
        pd_m /= density

    pd_same = pd_same.decompose().value
    pd_p = pd_p.decompose().value
    pd_m = pd_m.decompose().value

    num_species, num_layers = pd_same.shape

    rows = []
    columns = []

    data = []

    same_layer = np.arange(0, num_layers)
    plus_one = np.arange(1, num_layers)
    minus_one = np.arange(0, num_layers - 1)

    for x in range(num_species):
        spec_index = compute_index(x, same_layer, num_species, num_layers)
        rows.append(spec_index)
        columns.append(spec_index)
        data.append(pd_same[x])

        plus_index = compute_index(x, plus_one, num_species, num_layers)
        minus_index = compute_index(x, minus_one, num_species, num_layers)

        rows.append(spec_index[1:])
        columns.append(minus_index)
        data.append(pd_m[x, :-1])

        rows.append(spec_index[:-1])
        columns.append(plus_index)
        data.append(pd_p[x, 1:])

    return np.concatenate(rows), np.concatenate(columns), np.concatenate(data)


def construct_jacobian_vertical_terms_sparse(
    density: u.Quantity,
    planet_radius: u.Quantity,
    planet_mass: u.Quantity,
    altitude: u.Quantity,
    temperature: u.Quantity,
    mu: u.Quantity,
    masses: u.Quantity,
    molecular_diffusion: u.Quantity,
    kzz: u.Quantity,
):
    rows, columns, data = construct_jacobian_vertical_terms(
        density,
        planet_radius,
        planet_mass,
        altitude,
        temperature,
        mu,
        masses,
        molecular_diffusion,
        kzz,
    )

    neq = mu.size * masses.size

    return sparse.csc_matrix((data, (columns, rows)), shape=(neq, neq))


def construct_jacobian_reaction_terms_sparse(
    loss_reactions: SpeciesDict[list[Reaction]],
    species: list[SpeciesFormula],
    number_density: FreckllArray,
    k: int = 4,
) -> sparse.csc_matrix:
    rows, columns, data = construct_jacobian_reaction_terms(loss_reactions, species, number_density, k)
    neq = number_density.size
    return sparse.csc_matrix((data, (columns, rows)), shape=(neq, neq))


def dilution_term(dvmr_dt: FreckllArray, vmr: FreckllArray) -> FreckllArray:
    r"""Correct the VMR rate of change for the change in total number of molecules.

    At fixed pressure and temperature the total density $n$ is fixed, so when reactions
    create or destroy molecules (e.g. H2 -> 2H) the gas expands or contracts and every
    species is diluted:

    $$
    \frac{dy_i}{dt} = f_i - \frac{y_i}{\sum_j y_j} \sum_j f_j
    $$

    This keeps $\sum_i y_i$ constant.

    Args:
        dvmr_dt: Rate of change without dilution, $f$.
        vmr: The volume mixing ratio.

    Returns:
        The term to add to the rate of change.
    """
    return -vmr * ksum(dvmr_dt, k=4) / np.sum(vmr, axis=0)


def construct_dilution_jacobian_sparse(
    reaction_jacobian: sparse.csc_matrix, dvmr_dt: FreckllArray, vmr: FreckllArray
) -> sparse.csc_matrix:
    """Construct the Jacobian of the dilution term.

    The derivative of the summed vertical transport is left out. It would couple all species
    in neighbouring layers, which does not fit in the band used by the banded solvers. For eddy
    mixing it is zero for any change that preserves the VMR sum.

    Args:
        reaction_jacobian: The Jacobian of the reaction terms.
        dvmr_dt: Rate of change without dilution.
        vmr: The volume mixing ratio.
    """
    num_species, num_layers = vmr.shape
    # Sums over the species of each layer
    layer_sum = sparse.kron(sparse.eye(num_layers), np.ones((1, num_species)), format="csc")

    y = convert_fm_to_y(vmr)
    total = layer_sum @ y
    expansion = (layer_sum @ convert_fm_to_y(dvmr_dt)) / total

    d_expansion = sparse.diags(1 / total) @ (layer_sum @ reaction_jacobian - sparse.diags(expansion) @ layer_sum)

    return -(sparse.diags(layer_sum.T @ expansion) + sparse.diags(y) @ layer_sum.T @ d_expansion).tocsc()


class Stoichiometry:
    """Which species each reaction creates and destroys, as arrays.

    Sums over reactions are the slowest part of the chemistry one reaction at a time. They only
    depend on the reactants and products, so the indices are worked out once and reused.
    """

    def __init__(self, reactions: list[Reaction], num_species: int) -> None:
        """Initialize from the reactants and products of the reactions."""
        self.num_species = num_species
        # Keep the index arrays, so `matches` can compare identities
        self.indices = [(r.reactants_indices, r.product_indices) for r in reactions]

        # Net number of each species per reaction, and the same for each derivative by a reactant
        species_terms = []
        jacobian_terms = []
        for reaction, (reactants, products) in enumerate(self.indices):
            reactants = [int(i) for i in reactants]
            change = Counter(int(i) for i in products)
            change.subtract(reactants)
            for species, net in change.items():
                if net == 0:
                    continue
                species_terms.append((species, reaction, net))
                for reactant, order in Counter(reactants).items():
                    jacobian_terms.append((reactant * num_species + species, reaction, net * order))

        self.species_terms = np.array(species_terms, dtype=np.int64).T
        elements, reaction, factor = np.array(jacobian_terms, dtype=np.int64).T
        # Sorted by column and then row, as needed by the sparse matrix
        elements, position = np.unique(elements, return_inverse=True)
        self.jacobian_terms = (position, reaction, factor)
        self.jacobian_columns, self.jacobian_rows = np.divmod(elements, num_species)

    def matches(self, reactions: list[Reaction]) -> bool:
        """Whether the reactions are the same ones, only with new rates."""
        return len(reactions) == len(self.indices) and all(
            r.reactants_indices is reactants and r.product_indices is products
            for r, (reactants, products) in zip(reactions, self.indices)
        )

    def conserves(self, atoms: FreckllArray) -> np.ndarray:
        """Whether all reactions balance each element.

        Args:
            atoms: The number of atoms of each element in each species.

        """
        species, reaction, net = self.species_terms
        return np.array([not np.any(np.bincount(reaction, net * element[species])) for element in atoms])

    def reaction_terms(self, rates: FreckllArray) -> FreckllArray:
        """Production minus loss of each species.

        Args:
            rates: The density rate of each reaction in each layer.

        """
        return compensated_product(*self.species_terms, rates, self.num_species)

    def jacobian(self, rates: FreckllArray, number_density: FreckllArray) -> sparse.csc_matrix:
        """Derivative of the reaction terms by the number density of each species.

        Args:
            rates: The density rate of each reaction in each layer.
            number_density: The number density of the species.

        """
        num_layers = rates.shape[1]
        num_elements = self.jacobian_rows.size
        values = compensated_product(*self.jacobian_terms, rates, num_elements)
        values /= number_density[self.jacobian_columns]

        # One block per layer, from the last layer to the first as in `compute_index`
        offset = np.arange(num_layers)[:, None]
        rows = self.jacobian_rows + offset * self.num_species
        per_column = np.bincount(self.jacobian_columns, minlength=self.num_species)
        column_start = np.concatenate(([0], np.cumsum(np.tile(per_column, num_layers))))

        return sparse.csc_matrix(
            (values[:, ::-1].T.ravel(), rows.ravel(), column_start), shape=(number_density.size, number_density.size)
        )


def construct_vertical_jacobian(
    vmr: FreckllArray,
    density: u.Quantity,
    planet_radius: u.Quantity,
    planet_mass: u.Quantity,
    altitude: u.Quantity,
    temperature: u.Quantity,
    mu: u.Quantity,
    masses: u.Quantity,
    molecular_diffusion: u.Quantity,
    kzz: u.Quantity,
) -> u.Quantity:
    r"""Compute the diffusion flux using finite difference.

    This is the term:

    $$
    \frac{d \pi}{dz}
    $$
    """
    from scipy.sparse import csc_matrix

    from freckll.kinetics import deltaz_terms, diffusive_terms, finite_difference_terms, general_plus_minus

    # Compute the delta z terms
    delta_z, delta_z_plus, delta_z_minus, inv_dz, inv_dz_plus, inv_dz_minus = deltaz_terms(altitude)

    # Compute the diffusive terms
    diffusion_plus, diffusion_minus = diffusive_terms(
        planet_radius,
        planet_mass,
        altitude,
        mu,
        temperature,
        masses,
        delta_z,
        delta_z_plus,
        delta_z_minus,
        inv_dz_plus,
        inv_dz_minus,
    )

    # Compute the finite difference terms
    fd_plus, fd_minus = finite_difference_terms(
        altitude,
        planet_radius,
        inv_dz,
        inv_dz_plus,
        inv_dz_minus,
    )

    # Compute the general plus and minus terms
    dens_plus, dens_minus = general_plus_minus(density)
    mdiff_plus, mdiff_minus = general_plus_minus(molecular_diffusion)
    kzz_plus, kzz_minus = general_plus_minus(kzz)
    pd_same_p = dens_plus * (mdiff_plus * (0.5 * diffusion_plus - inv_dz_plus) - inv_dz_plus * kzz_plus) * fd_plus

    pd_same_m = (
        dens_minus * (mdiff_minus * (0.5 * diffusion_minus + inv_dz_minus) + inv_dz_minus * kzz_minus) * fd_minus
    )

    pd_same = pd_same_p + pd_same_m
    pd_p = dens_minus * (mdiff_minus * (0.5 * diffusion_minus - inv_dz_minus) - inv_dz_minus * kzz_minus) * fd_minus
    pd_m = dens_plus * (mdiff_plus * (0.5 * diffusion_plus + inv_dz_plus) + inv_dz_plus * kzz_plus) * fd_plus

    pd_same[:, 0] = (
        dens_plus[0]
        * (mdiff_plus[:, 0] * (0.5 * diffusion_plus[:, 0] - inv_dz[0]) - inv_dz[0] * kzz_plus[0])
        * fd_plus[0]
    )

    pd_m[:, 0] = (
        dens_plus[0]
        * (mdiff_plus[:, 0] * (0.5 * diffusion_plus[:, 0] + inv_dz[0]) + inv_dz[0] * kzz_plus[0])
        * fd_plus[0]
    )

    pd_same[:, -1] = (
        dens_minus[-1]
        * (mdiff_minus[:, -1] * (0.5 * diffusion_minus[:, -1] + inv_dz[-1]) + inv_dz[-1] * kzz_minus[-1])
        * fd_minus[-1]
    )

    pd_p[:, -1] = (
        dens_minus[-1]
        * (mdiff_minus[:, -1] * (0.5 * diffusion_minus[:, -1] - inv_dz[-1]) - inv_dz[-1] * kzz_minus[-1])
        * fd_minus[-1]
    )
    # pd_p[:,-1] =  pd_same[:, -1]

    # pd_m[:,:-1]/=density[1:]
    pd_same = (pd_same / density).to(1 / u.s).value

    pd_p = (pd_p / density).to(1 / u.s).value

    pd_m = (pd_m / density).to(1 / u.s).value

    num_species, num_layers = pd_same.shape
    same_layer = np.arange(0, num_layers)
    plus_one = np.arange(1, num_layers)
    minus_one = np.arange(0, num_layers - 1)

    neq = num_species * num_layers

    rows = []
    cols = []
    data = []
    for x in range(num_species):
        species_index = compute_index(x, same_layer, num_species, num_layers)
        rows.append(species_index)
        cols.append(species_index)
        data.append(pd_same[x, :])

        plus_index = compute_index(x, plus_one, num_species, num_layers)
        minus_index = compute_index(x, minus_one, num_species, num_layers)
        rows.append(species_index[1:])
        cols.append(minus_index)
        data.append(pd_m[x, :-1])

        rows.append(species_index[:-1])
        cols.append(plus_index)
        data.append(pd_p[x, 1:])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)
    return csc_matrix((data, (cols, rows)), shape=(neq, neq))
