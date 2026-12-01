"""Actual finite-domain steady hydraulic reference for the Step 3 controls.

The isolated baseline's complete unsplit finite-volume pressure matrix is
solved at zero time derivative.  The solution represents prior hydraulic
equilibration of the finite 64 m domain, not the transient field at 15 h.
Original project modules and data are never modified.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import lu_factor, lu_solve


def _base_imports():
    legacy = Path(__file__).resolve().parent/'base'/'legacy'
    if not legacy.is_dir():
        raise FileNotFoundError('The isolated solver/base/legacy directory is required')
    if str(legacy) not in sys.path:
        sys.path.insert(0, str(legacy))
    from pressure_implicit import PressureOperator
    from blocked_transport import flux
    return PressureOperator, flux


def _modal_inverse(lower, diagonal, upper, eigenvalues, rhs):
    """Solve (-Tx-lambda*I) for rhs and a left-node unit source.

    Each transverse eigenmode uses its own positive tridiagonal system.  The
    vectorized row operations retain explicit Thomas elimination order and
    require no large dense two-dimensional matrix factorization.
    """
    nx, ny = rhs.shape
    inverse = np.empty((nx, ny))
    up = np.empty((nx, ny))
    green = np.empty((nx, ny))
    result = rhs.copy()
    for i in range(nx):
        lo, uu = -lower[i], -upper[i]
        dd = -(diagonal[i]+eigenvalues)
        if i:
            dd = dd-lo*up[i-1]
            result[i] -= lo*result[i-1]
        if not np.all(dd > 0):
            raise ValueError('Nonpositive steady-mode Thomas pivot')
        inverse[i] = 1./dd
        up[i] = uu*inverse[i]
        result[i] *= inverse[i]
        green[i] = (np.ones(ny) if i == 0 else -lo*green[i-1])*inverse[i]
    for i in range(nx-2, -1, -1):
        result[i] -= up[i]*result[i+1]
        green[i] -= up[i]*green[i+1]
    return result, green, inverse, up


def _modal_solve(rhs, lower, inverse, up):
    """Apply an already factored modal inverse during residual refinement."""
    result = rhs.copy()
    for i in range(rhs.shape[0]):
        if i:
            result[i] += lower[i]*result[i-1]
        result[i] *= inverse[i]
    for i in range(rhs.shape[0]-2, -1, -1):
        result[i] -= up[i]*result[i+1]
    return result


def manual_darcy(reference, q):
    """Independent physical-gradient reconstruction, including inlet overlap."""
    p = reference.p
    nx, ny = q.shape
    kx, ky = p.permeability_x/p.viscosity, p.permeability_y/p.viscosity
    jump = p.p_inlet-p.p_ambient
    wx = np.zeros((nx+1, ny))
    wy = np.zeros((nx, ny+1))
    wx[0] = kx*reference.f*(jump-q[0])/reference.hx[0]
    wx[1:-1] = -kx*(q[1:]-q[:-1])/reference.hx[1:-1, None]
    wx[-1] = kx*q[-1]/reference.hx[-1]
    wy[:, 1:-1] = -ky*(q[:, 1:]-q[:, :-1])/reference.hy[None, 1:-1]
    return wx, wy


def steady(reference, operator=None, check_sparse=False):
    """Return q_ss, wx, wy, B_ss and independently checked steady statistics.

    Pass an existing transient Pressure.op as operator to share its geometry
    eigendecomposition.  check_sparse compares against a sparse direct solve
    only on meshes below 60000 unknowns, preventing accidental fine-grid fill.
    """
    PressureOperator, flux = _base_imports()
    op = operator if operator is not None else PressureOperator(reference)
    p = reference.p
    if op.shape != reference.q.shape:
        raise ValueError('Pressure operator/reference geometry mismatch')
    weighted_rhs = (op.b.reshape(op.shape)*op.sqrtvy)@op.Q
    modes, green, inverse, up = _modal_inverse(op.lower, op.diagonal, op.upper, op.eig, weighted_rhs)
    # -A=-A0+E*diag(beta)*E^T.  The transverse similarity transform
    # commutes with the physical diagonal inlet-overlap perturbation.
    beta = op.beta[op.open]
    G = (op.Qopen*green[0])@op.Qopen.T
    small = np.eye(len(op.open))+G*beta[None, :]
    boundary = modes[0]@op.Qopen.T
    small_factor = lu_factor(small, check_finite=False)
    u = lu_solve(small_factor, boundary, check_finite=False)
    modes -= green*(op.Qopen.T@(beta*u))[None, :]
    q = (modes@op.Q.T)/op.sqrtvy
    # The Neumann transverse zero mode and the very long finite domain make
    # the linear system ill-conditioned.  Three residual-correction solves
    # remove amplified eigendecomposition roundoff without changing A or b.
    refinement_residuals = []
    for unused in range(3):
        residual = op.Acsr@q.ravel()+op.b
        refinement_residuals.append(float(np.max(abs(residual))))
        correction = _modal_solve((residual.reshape(op.shape)*op.sqrtvy)@op.Q,
                                 op.lower, inverse, up)
        ub = lu_solve(small_factor, correction[0]@op.Qopen.T, check_finite=False)
        correction -= green*(op.Qopen.T@(beta*ub))[None, :]
        q += (correction@op.Q.T)/op.sqrtvy
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite steady pressure')
    jump = p.p_inlet-p.p_ambient
    if q.min() < -1e-6 or q.max() > jump+1e-6:
        raise ValueError('Steady pressure bound failed')
    # Retain the production arithmetic for returned faces; compare it with
    # the independent physical-gradient expression above.
    wx = p.storage*flux(q, reference.pxa, reference.pxb, 0, jump)
    wy = p.storage*flux(q, reference.pya, reference.pyb, 1)
    mx, my = manual_darcy(reference, q)
    divergence = ((mx[1:]-mx[:-1])/reference.vx[:, None]
                  +(my[:, 1:]-my[:, :-1])/reference.vy[None, :])
    volume = reference.vx[:, None]*reference.vy[None, :]
    incoming = float(np.dot(wx[0], reference.vy))
    outgoing = float(np.dot(wx[-1], reference.vy))
    if incoming <= 0 or outgoing <= 0:
        raise ValueError('Steady boundary discharge must be positive')
    flat = q.ravel()
    residual = op.Acsr@flat+op.b
    matrix_norm = float(np.max(np.asarray(abs(op.Acsr).sum(axis=1)).ravel()))
    scale = matrix_norm*float(np.max(abs(flat)))+float(np.max(abs(op.b)))
    scaled_residual = float(np.max(abs(residual)))/max(scale, 1e-300)
    water_mismatch = abs(incoming-outgoing)/incoming
    divergence_l1 = float(np.sum(volume*abs(divergence)))/incoming
    flux_error = max(float(np.max(abs(wx-mx))), float(np.max(abs(wy-my))))
    stats = {
        'method': 'exact finite-domain steady operator solved by transverse modes and Woodbury inlet correction',
        'prior_hydraulic_equilibration': True,
        'solute_initial_state': 'zero; hydraulic state already equilibrated',
        'mobile_content': 'theta0+Sp*q_ss, constant for all stages',
        'scaled_full_operator_residual': scaled_residual,
        'maximum_absolute_pressure_operator_residual_Pa_s': float(np.max(abs(residual))),
        'independent_max_absolute_Darcy_divergence_s_inverse': float(np.max(abs(divergence))),
        'independent_volume_L1_divergence_over_inlet_discharge': divergence_l1,
        'relative_water_in_out_mismatch': water_mismatch,
        'inlet_discharge_m2_s': incoming,
        'outlet_discharge_m2_s': outgoing,
        'independent_Darcy_face_max_difference_m_s': flux_error,
        'min_gauge_pressure_Pa': float(q.min()),
        'max_gauge_pressure_Pa': float(q.max()),
        'unknowns': int(flat.size),
        'inlet_effective_width_m': float(np.dot(reference.f, reference.vy)),
        'iterative_refinement_passes': 3,
        'absolute_operator_residual_before_each_refinement_Pa_s': refinement_residuals,
    }
    if scaled_residual >= 1e-11 or water_mismatch >= 1e-6 or divergence_l1 >= 1e-5:
        raise ValueError('Steady residual/conservation acceptance failed: '+str(stats))
    if check_sparse:
        if flat.size > 60000:
            raise ValueError('Sparse independent comparison restricted to <=60000 unknowns')
        from scipy.sparse.linalg import spsolve
        direct = spsolve(op.A, -op.b)
        weights = volume.ravel()
        error = float(np.sqrt(np.sum(weights*(flat-direct)**2)/np.sum(weights*direct**2)))
        stats['independent_sparse_direct_relative_L2'] = error
        stats['independent_sparse_direct_max_difference_Pa'] = float(np.max(abs(flat-direct)))
        if error >= 1e-8:
            raise ValueError('Steady modal/sparse agreement failed')
    return {'q_ss': q, 'wx': wx, 'wy': wy,
            'B_ss': p.porosity+p.storage*q, 'stats': stats}
