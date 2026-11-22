"""Sparse finite-volume reconstruction, diffusion, flux and pressure assembly."""
import time
import numpy as np
import jax.numpy as jnp
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
import pyamg


def build_operators(
    INLET_RAMP_TIME, N_safe, Ncells, Nfaces,
    PSEUDO_2D, Sf, USE_PERIODIC_BCS, active_faces,
    alpha, boundary_basis, boundary_normal_basis, cell_boundary_faces,
    cell_volumes, coupled_boundary, d, face_areas,
    face_entries, face_physical_ids, face_second_moment, impermeable_bc,
    interp_weight, is_connected, k, normals_oriented_unit,
    owners, periodic_faces, periodic_master, periodic_partner,
    plane_tol, pressure_dirichlet_faces, pressure_has_nullspace, pseudo_2d_faces,
    psi_dirichlet_faces, psi_neumann_faces, q_ai, q_bf,
    q_h, q_ids, q_internal, q_polymer,
    q_pressure, q_rN, q_rO, q_velocity,
    quadratic_factor, slip_faces, symmetry_faces, tilted_faces,
    topological_connected, u_bc, v_bc, velocity_dirichlet_faces,
    velocity_neumann_faces, w_bc, zero_faces,
):
    def build_velocity_boundary():
        tilted = np.asarray(tilted_faces)
        fixed_faces = np.asarray(impermeable_bc)
        cap_faces = np.asarray(pseudo_2d_faces)
        cells = np.unique(np.asarray(owners)[tilted])
        #Only cells touching tilted impermeable faces need the coupled velocity fit.
        count = len(cells)
        lookup = np.full(Ncells, -1, dtype=int)
        lookup[cells] = np.arange(count)
        inverse, lifting = (np.asarray(value[cells]) for value in q_velocity)
        samples = np.asarray(q_ai[cells])
        sample_cells = np.asarray(q_ids[cells])
        lengths = np.asarray(q_h)
        dm = np.asarray(velocity_dirichlet_faces)
        nm = np.asarray(velocity_neumann_faces)
        normal = np.asarray(normals_oriented_unit)
        areas = np.asarray(face_areas)
        old_parts = [[],[],[]]
        new_parts = [[],[],[]]
        columns = [[],[],[]]
        row_parts = [[],[],[]]

        for index, cell in enumerate(cells):
            faces = np.asarray(cell_boundary_faces[cell], dtype=int)
            groups = {}
            for slot, face in enumerate(faces):
                if PSEUDO_2D and cap_faces[face]:
                    continue
                parent = face_entries[face].get('parent', tuple(sorted(face_entries[face]['nodes'])))
                key = (parent, int(face_physical_ids[face]))
                if fixed_faces[face]:
                    key += tuple(np.round(normal[face], 12))
                groups.setdefault(key, []).append((slot, face))
            constraints, centre, values, derivatives = [], [], [], []
            for members in groups.values():
                weights = np.asarray([areas[face] for slot,face in members])
                weights /= weights.sum()
                face = members[0][1]
                value_basis = sum(w*boundary_basis[cell,slot] for w, (slot, _) in zip(weights, members))
                normal_basis = sum(w*boundary_normal_basis[cell,slot] for w, (slot, _) in zip(weights, members))
                if fixed_faces[face]:
                    n = normal[face]
                    axis = np.eye(3)[np.argmin(np.abs(n))]
                    tangent = np.cross(n, axis)
                    tangent /= np.linalg.norm(tangent)
                    directions = [(n, True),(tangent, False),(np.cross(n, tangent), False)]
                else:
                    directions = [
                        (np.eye(3)[j], bool(dm[face, j]))
                        for j in range(3)
                        if dm[face, j] or nm[face, j]
                    ]
                for direction, fixed in directions:
                    basis = value_basis if fixed else normal_basis
                    constraints.append((direction[:,None]*basis).ravel())
                    centre.append(-direction if fixed else np.zeros(3))
                    boundary_values = np.zeros((len(faces), 3))
                    boundary_derivatives = np.zeros_like(boundary_values)
                    for weight, (slot, face_id) in zip(weights, members):
                        if fixed and not fixed_faces[face]:
                            boundary_values[slot] = weight*direction
                        elif not fixed:
                            boundary_derivatives[slot] = weight*lengths[cell]*direction
                    values.append(boundary_values.ravel())
                    derivatives.append(boundary_derivatives.ravel())

            #Solve the local normal/tangential constraints for all three velocity components together.
            factor = sp.block_diag([quadratic_factor[cell].T]*3).toarray()
            constraint = np.asarray(constraints) @ factor
            scale = np.linalg.norm(constraint, axis=1)
            if np.any(scale == 0.0) or np.linalg.matrix_rank(constraint/scale[:,None]) != len(scale):
                raise ValueError(f'Cell {cell}: dependent normal/tangential velocity constraints.')
            Q, R = np.linalg.qr((constraint/scale[:,None]).T, mode='complete')
            boundary = factor @ Q[:,:len(scale)] @ la.solve_triangular(R[:len(scale)].T, np.diag(1.0/scale), lower=True)
            free = factor @ Q[:,len(scale):] @ Q[:,len(scale):].T
            old_free = sp.block_diag([inverse[index,j] for j in range(3)]).toarray()
            old_values = np.zeros((27, 3*len(faces)))
            old_derivatives = np.zeros_like(old_values)
            for j in range(3):
                old_values[9*j:9*j + 9,j::3] = lifting[index,j,:,:len(faces)]*dm[faces,j]
                old_derivatives[9*j:9*j + 9,j::3] = lifting[index,j,:,:len(faces)]*nm[faces,j]*lengths[cell]
            old_centre = -old_values.reshape(27, len(faces), 3).sum(axis=1)
            new_values = boundary @ np.asarray(values)
            new_derivatives = boundary @ np.asarray(derivatives)
            new_centre = boundary @ np.asarray(centre)

            neighbours = sample_cells[index]
            for kind, (new, old) in enumerate([(free, old_free),(new_values, old_values),(new_derivatives, old_derivatives)]):
                if kind == 0:

                    def interior(matrix, centre_term):
                        weights = np.einsum('avk,sk->asv', matrix.reshape(27, 3, 9), samples[index])
                        return np.concatenate((weights, (-weights.sum(axis=1) + centre_term)[:,None]), axis=1).reshape(27, -1)

                    new = interior(new, new_centre)
                    old = interior(old, old_centre)
                    ids = (3*np.r_[neighbours,cell][:,None] + np.arange(3)).ravel()
                else:
                    ids = (3*faces[:,None] + np.arange(3)).ravel()
                new_parts[kind].append(new.ravel())
                old_parts[kind].append(old.ravel())
                row_parts[kind].append(np.repeat(27*index + np.arange(27), len(ids)))
                columns[kind].append(np.tile(ids, 27))

        old, change = [], []
        for kind in range(3):
            shape = (27*count, 3*(Ncells if kind == 0 else Nfaces))
            rows, cols = np.concatenate(row_parts[kind]), np.concatenate(columns[kind])
            before = sp.coo_matrix((np.concatenate(old_parts[kind]), (rows, cols)), shape=shape).tocsr()
            after = sp.coo_matrix((np.concatenate(new_parts[kind]), (rows, cols)), shape=shape).tocsr()
            before.eliminate_zeros()
            after.eliminate_zeros()
            old.append(before)
            change.append(after - before)

        #Place each local three-component face block into the global sparse matrix.
        def face_blocks(ids, blocks):
            rows = np.broadcast_to(3*ids[:,None,None] + np.arange(3)[None,:,None], blocks.shape)
            cols = np.broadcast_to(3*ids[:,None,None] + np.arange(3)[None,None,:], blocks.shape)
            return sp.coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(3*Nfaces, 3*Nfaces)).tocsr()

        def stencil(rows, source_cells, basis, size):
            valid = lookup[source_cells] >= 0
            rows, source_cells, basis = rows[valid], source_cells[valid], basis[valid]
            shape = (len(rows), 3, 9)
            row = np.broadcast_to(3*rows[:,None,None] + np.arange(3)[None,:,None], shape)
            col = np.broadcast_to(27*lookup[source_cells,None,None] + 9*np.arange(3)[None,:,None] + np.arange(9)[None,None,:], shape)
            data = np.broadcast_to(basis[:,None,:], shape)
            return sp.coo_matrix((data.ravel(), (row.ravel(), col.ravel())), shape=(3*size, 27*count)).tocsr()

        #Select the existing componentwise face rows so their old contribution can be subtracted.
        def selected_base(key):
            rows, cols, data = [], [], []
            selected = np.flatnonzero(tilted)
            for j in range(3):
                part = velocity_operators_cpu[j][key][selected].tocoo()
                rows.append(3*selected[part.row] + j)
                cols.append(3*part.col + j)
                data.append(part.data)
            return sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                shape=(3*Nfaces, 3*(Ncells if key == 'I' else Nfaces))).tocsr()

        result = dict(cells=jnp.asarray(cells))
        for name, matrices in [('coefficients', change)]:
            for suffix, matrix in zip(('', 'B', 'N'), matrices):
                result[name + suffix] = matrix
        for j in range(3):
            basis = np.zeros((count, 9))
            basis[:,j] = 1.0/lengths[cells]
            derivative = stencil(cells, cells, basis, Ncells)
            for suffix, matrix in zip(('', 'B', 'N'), change):
                result['G' + str(j) + suffix] = derivative @ matrix

        owner = np.asarray(owners)
        neighbour = np.asarray(N_safe)
        inside = np.asarray(is_connected)
        affected = np.flatnonzero((lookup[owner] >= 0) | (inside & (lookup[neighbour] >= 0)))
        ro, rn = np.asarray(q_rO)[affected], np.asarray(q_rN)[affected]
        oo, nn = owner[affected], neighbour[affected]
        sides = []
        for side, cell, offset in [(0, oo, ro),(1, nn, rn)]:
            ell = np.column_stack(
                (offset/lengths[cell,None], 0.5*(hessian_pair(offset, offset) + face_second_moment[affected])/lengths[cell,None]**2)
            )
            if side:
                ell *= inside[affected,None]
            evaluation = stencil(affected, cell, ell, Nfaces)
            sides.append(evaluation)
            for suffix, matrix in zip(('', 'B', 'N'), change):
                result['E' + str(side) + suffix] = evaluation @ matrix

        selected = np.flatnonzero(tilted)
        normals = normal[selected]
        normal_projection = face_blocks(selected, normals[:,:,None]*normals[:,None,:])
        free = sp.diags((~dm).ravel().astype(float)) - normal_projection
        w = np.where(inside, np.asarray(interp_weight), 1.0)
        average = sp.diags(np.repeat(w, 3)) @ sides[0] + sp.diags(np.repeat(1.0 - w, 3)) @ sides[1]
        for suffix, matrix, key in zip(('', 'B', 'N'), change, ('I', 'IB', 'IN')):
            result['I' + suffix] = free @ average @ matrix - normal_projection @ selected_base(key)

        ww = np.where(inside[affected], np.asarray(interp_weight)[affected], 1.0)
        al, kv = np.asarray(alpha)[affected], np.asarray(k)[affected]
        lo = np.column_stack((
            ww[:,None]*kv/lengths[oo,None],
            (ww[:,None]*hessian_pair(kv, ro)
             + 0.5*al[:,None]*(hessian_pair(ro, ro) - face_second_moment[affected]*(~inside[affected])[:,None]))/lengths[oo,None]**2
        ))
        ln = np.column_stack((
            (1.0 - ww)[:,None]*kv/lengths[nn,None],
            ((1.0 - ww)[:,None]*hessian_pair(kv, rn) - 0.5*al[:,None]*(hessian_pair(rn, rn)))/lengths[nn,None]**2
        ))
        ln *= inside[affected,None]
        flux = stencil(affected, oo, lo, Nfaces) + stencil(affected, nn, ln, Nfaces)
        active = sp.diags((inside[:,None] | dm).ravel().astype(float)) + normal_projection
        source = sp.coo_matrix(
            (np.ones(3*len(selected)), ((3*selected[:,None] + np.arange(3)).ravel(), (3*owner[selected,None] + np.arange(3)).ravel())),
            shape=(3*Nfaces, 3*Ncells)
        ).tocsr()
        divergence = sp.kron(sp.diags(1.0/np.asarray(cell_volumes)) @ divergence_cpu, sp.eye(3), format='csr')
        interior_flux_rows = sp.diags(np.repeat(inside, 3).astype(float))
        normal_flux = assemble_quadratic(q_internal, impermeable_bc)['J']
        normal_flux = sp.kron(normal_flux, sp.eye(3), format='csr')
        result['boundary_L'] = divergence @ normal_projection @ normal_flux
        result['boundary_LB'] = sp.csr_matrix((3*Ncells, 3*Nfaces))
        result['boundary_LN'] = sp.csr_matrix((3*Ncells, 3*Nfaces))
        # Apply exactly the existing coupled WLS coefficient change to K too.
        sf = np.asarray(Sf)[affected]
        ko = np.column_stack((.5*sf/lengths[oo,None], .5*hessian_pair(sf, ro)/lengths[oo,None]**2))*inside[affected,None]
        kn = np.column_stack((.5*sf/lengths[nn,None], .5*hessian_pair(sf, rn)/lengths[nn,None]**2))*inside[affected,None]
        point_flux = stencil(affected, oo, ko, Nfaces) + stencil(affected, nn, kn, Nfaces)
        for suffix, matrix in zip(('', 'B', 'N'), change):
            result['K' + suffix] = divergence @ point_flux @ matrix + result['boundary_L' + suffix]
        for suffix, matrix, base in zip(('', 'B', 'N'), change, old):
            correction = interior_flux_rows @ flux @ matrix
            if suffix == '':
                correction += normal_projection @ normal_flux
            result['L' + suffix] = divergence @ correction
        if USE_PERIODIC_BCS:
            for suffix in ('', 'B', 'N'):
                owner_values, neighbour_values = result['E0' + suffix], result['E1' + suffix]
                result['E0' + suffix] = periodic_rows(owner_values, neighbour_values)
                result['E1' + suffix] = periodic_rows(neighbour_values, owner_values)
                result['I' + suffix] = periodic_rows(result['I' + suffix])
        for key, matrix in result.items():
            if sp.issparse(matrix):
                matrix.eliminate_zeros()
        return result

    #===========================================================================================================================================================
    #Hessian products and periodic sparse rows
    #Store symmetric quadratic products in the same six-component order as the Hessian.
    #===========================================================================================================================================================
    def hessian_pair(a, b):
        return np.column_stack(
            (
                a[:,0]*b[:,0],
                a[:,1]*b[:,1],
                a[:,2]*b[:,2],
                a[:,0]*b[:,1] + a[:,1]*b[:,0],
                a[:,0]*b[:,2] + a[:,2]*b[:,0],
                a[:,1]*b[:,2] + a[:,2]*b[:,1],
            )
        )

    #Copy the partner rows with the required periodic orientation.
    def periodic_rows(matrix, source=None, sign=1.0):
        source = matrix if source is None else source
        slave = np.flatnonzero(np.asarray(periodic_faces & ~periodic_master))
        width = matrix.shape[0]//Nfaces
        rows = (width*slave[:,None] + np.arange(width)).ravel()
        partners = (width*np.asarray(periodic_partner)[slave,None] + np.arange(width)).ravel()
        values = source[partners].tocoo()
        copy = sp.coo_matrix((sign*values.data, (rows[values.row], values.col)), shape=matrix.shape).tocsr()
        keep = sp.diags(np.repeat(~np.asarray(periodic_faces & ~periodic_master), width).astype(float))
        return (keep @ matrix + copy).tocsr()

    #===========================================================================================================================================================
    #Neumann boundary contributions
    #Store how prescribed normal derivatives contribute to gradients and reconstructed face values.
    #===========================================================================================================================================================
    #Add prescribed normal derivatives to the reconstruction operators.
    def add_neumann_lift(op,q_operator,nmask,component=0,dmask=None):
        qi, ql = (np.asarray(a) for a in q_operator)
        ql = ql[:,min(component, ql.shape[1] - 1)]
        bf, hc = np.asarray(q_bf), np.asarray(q_h)
        nm = np.asarray(nmask, dtype=bool)
        lift = ql*nm[bf][:,None,:]*hc[:,None,None]
        nb = bf.shape[1]
        rows = np.repeat(np.arange(Ncells), nb)
        op['GN'] = [sp.coo_matrix(((lift[:,j,:]/hc[:,None]).ravel(), (rows, bf.ravel())), shape=(Ncells, Nfaces)).tocsr() for j in range(3)]
        o, n = np.asarray(owners), np.asarray(N_safe)
        inside = np.asarray(is_connected)
        en = []
        for side, cc, dx in [(0, o, np.asarray(q_rO)),(1, n, np.asarray(q_rN))]:
            parts = []
            for begin in range(0, Nfaces, 8000):
                sl = slice(begin, min(begin + 8000, Nfaces))
                c = cc[sl]
                r = dx[sl]
                ell = np.column_stack((r/hc[c,None], .5*(hessian_pair(r, r) + face_second_moment[sl])/hc[c,None]**2))
                values = np.einsum('fi,fib->fb', ell, lift[c])
                if side:
                    values *= inside[sl,None]
                a = sp.coo_matrix((values.ravel(), (np.repeat(np.arange(len(c)), nb), bf[c].ravel())), shape=(len(c), Nfaces)).tocsr()
                a.eliminate_zeros()
                parts.append(a)
            en.append(sp.vstack(parts, format='csr'))
        if USE_PERIODIC_BCS:
            en = [periodic_rows(en[0], en[1]),periodic_rows(en[1], en[0])]
        op['EN'] = en
        free = ~np.asarray(dmask, dtype=bool)
        w = np.where(inside, np.asarray(interp_weight), 1.)
        op['IN'] = sp.diags(free*w) @ en[0] + sp.diags(free*(1 - w)) @ en[1]
        return op

    #===========================================================================================================================================================
    #Assemble the quadratic sparse operators
    #G gives cell gradients; E gives owner/neighbour face values; I interpolates face values.
    #J gives the integrated face-normal diffusion flux.
    #A B suffix stores the prescribed boundary-value contribution; N stores the normal-derivative contribution.
    #===========================================================================================================================================================
    #Assemble sparse gradients, face values and integrated normal diffusion fluxes.
    def assemble_quadratic(q_operator, dmask, component=0, pressure=False, gradients_only=False):
        """Exact homogeneous operator and Dirichlet lift; Neumann data here are zero."""
        qi, ql = (np.asarray(a) for a in q_operator)
        qi = qi[:,min(component, qi.shape[1] - 1)]
        ql = ql[:,min(component, ql.shape[1] - 1)]
        ids, ai, bf, hc = (np.asarray(a) for a in (q_ids, q_ai, q_bf, q_h))
        o, n = np.asarray(owners), np.asarray(N_safe)
        inside = np.asarray(is_connected)
        ro, rn = np.asarray(q_rO), np.asarray(q_rN)
        aa, kk = np.asarray(alpha), np.asarray(k)
        weight = np.asarray(interp_weight)
        dm = np.asarray(dmask, dtype=bool)
        ns, nb = ids.shape[1], bf.shape[1]
        cols = np.column_stack((ids, np.arange(Ncells)))
        t = np.einsum('cij,csj->csi', qi, ai, optimize=True)
        lift = ql*dm[bf][:,None,:]
        center = -t.sum(axis=1) - lift.sum(axis=2)
        t = np.concatenate((t, center[:,None,:]), axis=1)
        rows = np.repeat(np.arange(Ncells), ns + 1)
        grows = np.repeat(np.arange(Ncells), nb)
        grad, grad_bc = [], []
        for j in range(3):
            grad.append(sp.coo_matrix(((t[:,:,j]/hc[:,None]).ravel(), (rows, cols.ravel())), shape=(Ncells, Ncells)).tocsr())
            grad_bc.append(sp.coo_matrix(((lift[:,j,:]/hc[:,None]).ravel(), (grows, bf.ravel())), shape=(Ncells, Nfaces)).tocsr())
        if gradients_only:
            return dict(G=grad, GB=grad_bc)
        eval_parts = [[],[]]
        eval_bc_parts = [[],[]]
        flux_parts, flux_bc_parts = [], []
        # Assemble the existing quadratic point-gradient flux, unchanged, once.
        #KJ stores the interior point-gradient flux used by the polymer-viscosity coupling.
        viscosity_fit = q_operator is q_velocity
        viscosity_flux, viscosity_lift = [], []
        for begin in range(0, Nfaces, 8000):
            sl = slice(begin, min(begin + 8000, Nfaces))
            oo, nn, inn = o[sl], n[sl], inside[sl]
            m = len(oo)
            rr = np.repeat(np.arange(m), ns + 1)
            br = np.repeat(np.arange(m), nb)
            if viscosity_fit:
                sf = np.asarray(Sf)[sl]
                ko = np.column_stack((.5*sf/hc[oo,None], .5*hessian_pair(sf, ro[sl])/hc[oo,None]**2))*inn[:,None]
                kn = np.column_stack((.5*sf/hc[nn,None], .5*hessian_pair(sf, rn[sl])/hc[nn,None]**2))*inn[:,None]
                vo = np.einsum('fi,fsi->fs', ko, t[oo])
                vn = np.einsum('fi,fsi->fs', kn, t[nn])
                viscosity_flux.append(sp.coo_matrix((np.r_[vo.ravel(),vn.ravel()], (np.r_[rr,rr], np.r_[cols[oo].ravel(),cols[nn].ravel()])),
                    shape=(m, Ncells)).tocsr())
                bo = np.einsum('fi,fib->fb', ko, lift[oo])
                bn = np.einsum('fi,fib->fb', kn, lift[nn])
                viscosity_lift.append(sp.coo_matrix((np.r_[bo.ravel(),bn.ravel()], (np.r_[br,br], np.r_[bf[oo].ravel(),bf[nn].ravel()])),
                    shape=(m, Nfaces)).tocsr())
            if not pressure:
                for side, cc, dx in ((0, oo, ro[sl]), (1, nn, rn[sl])):
                    ell = np.column_stack((dx/hc[cc,None], .5*(hessian_pair(dx, dx) + face_second_moment[sl])/hc[cc,None]**2))
                    val = np.einsum('fi,fsi->fs', ell, t[cc])
                    val[:,-1] += 1
                    active = np.ones(m, bool) if side == 0 else inn
                    val *= active[:,None]
                    a = sp.coo_matrix((val.ravel(), (rr, cols[cc].ravel())), shape=(m, Ncells)).tocsr()
                    a.eliminate_zeros()
                    eval_parts[side].append(a)
                    val = np.einsum('fi,fib->fb', ell, lift[cc])*active[:,None]
                    a = sp.coo_matrix((val.ravel(), (br, bf[cc].ravel())), shape=(m, Nfaces)).tocsr()
                    a.eliminate_zeros()
                    eval_bc_parts[side].append(a)
            ww = np.where(inn, .5 if pressure else weight[sl], 1.)
            al, kv, xo, xn = aa[sl], kk[sl], ro[sl], rn[sl]
            lo = np.column_stack((
                ww[:,None]*kv/hc[oo,None],
                (ww[:,None]*hessian_pair(kv, xo)
                 + .5*al[:,None]*(hessian_pair(xo, xo) - face_second_moment[sl]*(~inn)[:,None]))/hc[oo,None]**2
            ))
            ln = np.column_stack((
                (1 - ww)[:,None]*kv/hc[nn,None],
                ((1 - ww)[:,None]*hessian_pair(kv, xn) - .5*al[:,None]*(hessian_pair(xn, xn)))/hc[nn,None]**2
            ))
            vo = np.einsum('fi,fsi->fs', lo, t[oo])
            vo[:,-1] -= al
            vn = np.einsum('fi,fsi->fs', ln, t[nn])
            vn[:,-1] += al
            active = inn | dm[sl]
            vo *= active[:,None]
            vn *= (active & inn)[:,None]
            a = sp.coo_matrix((np.r_[vo.ravel(),vn.ravel()], (np.r_[rr,rr], np.r_[cols[oo].ravel(),cols[nn].ravel()])),
                shape=(m, Ncells)).tocsr()
            a.eliminate_zeros()
            flux_parts.append(a)
            bo = np.einsum('fi,fib->fb', lo, lift[oo])*active[:,None]
            bn = np.einsum('fi,fib->fb', ln, lift[nn])*inn[:,None]
            a = sp.coo_matrix((
                np.r_[bo.ravel(),bn.ravel(),al*dm[sl]],
                (np.r_[br,br,np.arange(m)], np.r_[bf[oo].ravel(),bf[nn].ravel(),np.arange(begin, begin + m)])
            ), shape=(m, Nfaces)).tocsr()
            a.eliminate_zeros()
            flux_bc_parts.append(a)
        result = dict(G=grad, GB=grad_bc, J=sp.vstack(flux_parts, format='csr'), JB=sp.vstack(flux_bc_parts, format='csr'))
        if viscosity_fit:
            #Keep this point-gradient flux separate from the normal diffusion flux J.
            result['KJ'] = sp.vstack(viscosity_flux, format='csr')
            result['KJB'] = sp.vstack(viscosity_lift, format='csr')
        if not pressure:
            result['E'] = [sp.vstack(a, format='csr') for a in eval_parts]
            result['EB'] = [sp.vstack(a, format='csr') for a in eval_bc_parts]
            w = np.where(inside, weight, 1.)
            result['I'] = sp.diags((~dm)*w) @ result['E'][0] + sp.diags((~dm)*(1 - w)) @ result['E'][1]
            result['IB'] = sp.diags((~dm)*w) @ result['EB'][0] + sp.diags((~dm)*(1 - w)) @ result['EB'][1] + sp.diags(dm.astype(float))
        if USE_PERIODIC_BCS:
            result['J'] = periodic_rows(result['J'], sign=-1.0)
            result['JB'] = periodic_rows(result['JB'], sign=-1.0)
            if viscosity_fit:
                result['KJ'] = periodic_rows(result['KJ'], sign=-1.0)
                result['KJB'] = periodic_rows(result['KJB'], sign=-1.0)
            if not pressure:
                eo, en = result['E']
                bo, bn = result['EB']
                result['E'] = [periodic_rows(eo, en),periodic_rows(en, eo)]
                result['EB'] = [periodic_rows(bo, bn),periodic_rows(bn, bo)]
                result['I'] = periodic_rows(result['I'])
                result['IB'] = periodic_rows(result['IB'])
        return result

    #===========================================================================================================================================================
    #Cell-face incidence and velocity operators
    #The incidence matrix adds each internal flux to the owner and subtracts it from the neighbour.
    #Dividing by cell volume gives the finite-volume divergence or Laplacian.
    #===========================================================================================================================================================
    setup_t0 = time.perf_counter()
    owner_ids, neighbour_ids = np.asarray(owners), np.asarray(N_safe)
    connected_faces = np.asarray(is_connected)
    face_numbers = np.arange(Nfaces)
    active_np = np.asarray(active_faces)
    topology_np = np.asarray(topological_connected)
    divergence_cpu = sp.coo_matrix((
        np.r_[np.ones(np.count_nonzero(active_np)),-np.ones(np.count_nonzero(topology_np))],
        (np.r_[owner_ids[active_np],neighbour_ids[topology_np]], np.r_[face_numbers[active_np],face_numbers[topology_np]])
    ), shape=(Ncells, Nfaces)).tocsr()
    volume_matrix = sp.diags(np.asarray(cell_volumes)).tocsr()
    velocity_bc_values = jnp.stack((u_bc, v_bc, w_bc), axis=1)
    velocity_operators_cpu = []
    for component_id in range(3):
        dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:,component_id]
        matching_operator = next(
            (
                i
                for i in range(component_id)
                if np.array_equal(dirichlet_mask, np.asarray(velocity_dirichlet_faces)[:,i])
                and np.array_equal(np.asarray(velocity_neumann_faces)[:,component_id], np.asarray(velocity_neumann_faces)[:,i])
            ),
            None
        )
        if matching_operator is not None:
            velocity_operators_cpu.append(velocity_operators_cpu[matching_operator])
        else:
            current_operator = assemble_quadratic(q_velocity, dirichlet_mask, component_id)
            add_neumann_lift(current_operator, q_velocity, np.asarray(velocity_neumann_faces)[:,component_id], component_id, dirichlet_mask)
            # Quadratic Dirichlet flux: impose boundary values through the
            # two-point term; use the existing free bulk fit for its curvature.
            # Neumann fluxes and all interior reconstruction rows are unchanged.
            #Use the free bulk curvature for the Dirichlet diffusion rows; retain the prescribed face value.
            wall_operator = assemble_quadratic(q_internal, dirichlet_mask)
            wall_rows = sp.diags((dirichlet_mask & ~np.asarray(is_connected)).astype(float))
            keep_rows = sp.eye(Nfaces, format='csr') - wall_rows
            current_operator['J'] = (keep_rows @ current_operator['J'] + wall_rows @ wall_operator['J']).tocsr()
            current_operator['JB'] = (keep_rows @ current_operator['JB'] + wall_rows @ wall_operator['JB']).tocsr()
            del wall_operator
            # Added/subtracted polymer viscosity uses the same physical boundary flux.
            #L and K share the same boundary flux. Their difference therefore has no unmatched boundary term.
            boundary_sum = sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags((~np.asarray(is_connected)).astype(float))
            current_operator['boundary_L'] = (boundary_sum @ current_operator['J']).tocsr()
            current_operator['boundary_LB'] = (boundary_sum @ current_operator['JB']).tocsr()
            current_operator['L'] = sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ current_operator['J']
            current_operator['LB'] = sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ current_operator['JB']
            current_operator['K'] = (
                sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ current_operator.pop('KJ') + current_operator['boundary_L']
            ).tocsr()
            current_operator['KB'] = (
                sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ current_operator.pop('KJB') + current_operator['boundary_LB']
            ).tocsr()
            del current_operator['J'], current_operator['JB']
            normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0., np.asarray(Sf)[:,component_id])
            current_operator['C' + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ current_operator['I']
            velocity_operators_cpu.append(current_operator)
        # C differs by Cartesian component even when the scalar WLS operator is shared.
        normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0., np.asarray(Sf)[:,component_id])
        velocity_operators_cpu[-1]['C' + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ velocity_operators_cpu[-1]['I']
    velocity_boundary_cpu = build_velocity_boundary() if coupled_boundary else {}

    #===========================================================================================================================================================
    #Mass-flux interpolation
    #Build the face interpolation used by continuity and pressure coupling.
    #Correct for face centres that are offset from the line joining cell centres.
    #===========================================================================================================================================================
    normal_o = np.sum(np.asarray(q_rO)*np.asarray(Sf), axis=1)
    normal_n = -np.sum(np.asarray(q_rN)*np.asarray(Sf), axis=1)
    ham_face_weight = np.where(connected_faces, normal_n/np.where(connected_faces, normal_o + normal_n, 1.), 1.)
    mass_face_cpu = []
    mass_face_bc_cpu = []
    coefficient_face_cpu = []
    mass_gradient = assemble_quadratic(q_internal, zero_faces, gradients_only=True)
    mass_average = sp.coo_matrix(
        (np.r_[ham_face_weight,1.0 - ham_face_weight], (np.r_[face_numbers,face_numbers], np.r_[owner_ids,neighbour_ids])),
        shape=(Nfaces, Ncells)
    ).tocsr()
    mass_skew = ham_face_weight[:,None]*np.asarray(q_rO) + (1.0 - ham_face_weight[:,None])*np.asarray(q_rN)
    mass_normal = np.asarray(normals_oriented_unit)
    boundary_skew = np.asarray(q_rO) - mass_normal*np.sum(np.asarray(q_rO)*mass_normal, axis=1)[:,None]
    mass_skew = np.where(connected_faces[:,None], mass_skew, boundary_skew)
    mass_skew[np.linalg.norm(mass_skew, axis=1) <= plane_tol] = 0.0
    mass_correction = sp.csr_matrix((Nfaces, Ncells))
    for component_id in range(3):
        mass_correction += sp.diags(mass_skew[:,component_id]) @ mass_average @ mass_gradient['G'][component_id]
    for component_id in range(3):
        dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:,component_id]
        free_faces = sp.diags((~dirichlet_mask).astype(float))
        coefficient_average = free_faces @ mass_average
        face_average = coefficient_average + free_faces @ mass_correction
        face_bc = sp.diags(dirichlet_mask.astype(float)).tocsr()
        if USE_PERIODIC_BCS:
            coefficient_average = periodic_rows(coefficient_average)
            face_average = periodic_rows(face_average)
            face_bc = periodic_rows(face_bc)
        coefficient_face_cpu.append(coefficient_average.tocsr())
        mass_face_cpu.append(face_average.tocsr())
        mass_face_bc_cpu.append(face_bc)
        normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0., np.asarray(Sf)[:,component_id])
        velocity_operators_cpu[component_id]['C' + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ face_average
    del mass_gradient, mass_average, mass_skew, mass_normal, boundary_skew, mass_correction, coefficient_average

    #===========================================================================================================================================================
    #Initial continuity projection
    #For an instantaneous inlet, prepare a velocity field consistent with the prescribed boundary flux.
    #This is a one-off initial projection, not a physical timestep.
    #===========================================================================================================================================================
    initial_U_cpu = np.zeros((Ncells, 3))
    if INLET_RAMP_TIME <= 0.0 and np.any(np.asarray(velocity_bc_values) != 0.0):
        initial_volumes = np.asarray(cell_volumes)
        initial_continuity_matrices = [velocity_operators_cpu[j]['C' + str(j)] for j in range(3)]
        initial_boundary_values = np.asarray(velocity_bc_values)
        initial_boundary_flux = sum(np.asarray(Sf)[:,j]*(mass_face_bc_cpu[j] @ initial_boundary_values[:,j]) for j in range(3))
        initial_boundary_flux = np.where(np.asarray(slip_faces | symmetry_faces), 0., initial_boundary_flux)
        #The cell velocity flux must cancel the divergence of the prescribed boundary flux.
        initial_projection_rhs = -divergence_cpu @ initial_boundary_flux
        initial_gauss_matrices = []
        for component_id in range(3):
            initial_dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:,component_id]
            initial_face_average = sp.coo_matrix(
                (
                    np.r_[np.where(~initial_dirichlet_mask, np.where(connected_faces, .5, 1.), 0.),.5*connected_faces],
                    (np.r_[face_numbers,face_numbers], np.r_[owner_ids,neighbour_ids]),
                ),
                shape=(Nfaces, Ncells)
            ).tocsr()
            initial_normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0., np.asarray(Sf)[:,component_id])
            initial_gauss_matrices.append(divergence_cpu @ sp.diags(initial_normal_area) @ initial_face_average)
        initial_amg_matrix = sum(c @ sp.diags(1/initial_volumes) @ c.T for c in initial_gauss_matrices).tocsr()
        initial_amg = pyamg.smoothed_aggregation_solver(initial_amg_matrix, symmetry='symmetric',
            strength=('symmetric', {'theta': 0.0}), max_coarse=100)
        initial_gradient = lambda x: np.column_stack([(c.T @ x)/initial_volumes for c in initial_continuity_matrices])
        initial_projection_operator = sp.linalg.LinearOperator(
            (Ncells, Ncells), matvec=lambda x: sum(c @ ((c.T @ x)/initial_volumes) for c in initial_continuity_matrices), dtype=np.float64
        )
        initial_potential, initial_solver_status = sp.linalg.cg(initial_projection_operator, initial_projection_rhs,
            M=initial_amg.aspreconditioner(), rtol=1e-11, atol=0., maxiter=2000)
        # Initialization fails explicitly if its constraint cannot be prepared.
        # No per-step residual assertion is added to the production loop.
        if np.linalg.norm(initial_projection_operator @ initial_potential - initial_projection_rhs) > 1e-8*max(np.linalg.norm(initial_projection_rhs),
            1e-30):
            raise RuntimeError('Initial cell/face constraint projection did not converge.')
        initial_U_cpu = initial_gradient(initial_potential)
        del (
            initial_continuity_matrices,
            initial_boundary_values,
            initial_boundary_flux,
            initial_projection_rhs,
            initial_gauss_matrices,
            initial_face_average,
            initial_normal_area,
            initial_amg_matrix,
            initial_amg,
            initial_gradient,
            initial_projection_operator,
            initial_potential,
        )

    #===========================================================================================================================================================
    #Polymer reconstruction and pressure assembly
    #The polymer fit supplies reconstructed conformation at faces and its cell gradients.
    #===========================================================================================================================================================
    polymer_operator_cpu = assemble_quadratic(q_polymer, psi_dirichlet_faces)
    add_neumann_lift(polymer_operator_cpu, q_polymer, psi_neumann_faces, 0, psi_dirichlet_faces)
    del (polymer_operator_cpu['J'], polymer_operator_cpu['JB'], polymer_operator_cpu['I'], polymer_operator_cpu['IB'])
    pressure_operator_cpu = {}
    area_vectors_cpu = np.asarray(Sf)
    owner_normal_distance = np.sum(np.asarray(q_rO)*area_vectors_cpu, axis=1)
    neighbour_normal_distance = -np.sum(np.asarray(q_rN)*area_vectors_cpu, axis=1)
    pressure_owner_weight = np.where(
        connected_faces, neighbour_normal_distance/np.where(connected_faces, owner_normal_distance + neighbour_normal_distance, 1.), 1.
    )
    face_o = sp.coo_matrix((np.ones(Nfaces), (face_numbers, owner_ids)), shape=(Nfaces, Ncells)).tocsr()
    face_n = sp.coo_matrix((np.ones(Nfaces), (face_numbers, neighbour_ids)), shape=(Nfaces, Ncells)).tocsr()
    pressure_average = sp.diags(pressure_owner_weight) @ face_o + sp.diags(1 - pressure_owner_weight) @ face_n
    pressure_skew = pressure_owner_weight[:,None]*np.asarray(q_rO) + (1. - pressure_owner_weight[:,None])*np.asarray(q_rN)
    boundary_skew = (
        np.asarray(q_rO) - np.asarray(normals_oriented_unit)*np.sum(np.asarray(q_rO)*np.asarray(normals_oriented_unit), axis=1)[:,None]
    )
    pressure_skew = np.where(connected_faces[:,None], pressure_skew, boundary_skew)
    pressure_skew[np.linalg.norm(pressure_skew, axis=1) <= plane_tol] = 0.0
    pressure_boundary_values = sp.diags(np.asarray(pressure_dirichlet_faces, dtype=float)).tocsr()
    pressure_skew_bc = sp.csr_matrix((Nfaces, Nfaces))
    if np.any(pressure_skew):
        pressure_reconstruction = assemble_quadratic(q_pressure, pressure_dirichlet_faces, gradients_only=True)
        average_gradient = pressure_average.copy()
        for component_id in range(3):
            pressure_average += sp.diags(pressure_skew[:,component_id]) @ average_gradient @ pressure_reconstruction['G'][component_id]
            pressure_skew_bc += sp.diags(pressure_skew[:,component_id]) @ average_gradient @ pressure_reconstruction['GB'][component_id]
        del pressure_reconstruction, average_gradient
    pressure_free = sp.diags((~np.asarray(pressure_dirichlet_faces)).astype(float))
    pressure_values = pressure_free @ pressure_average
    pressure_boundary_values += pressure_free @ pressure_skew_bc
    if USE_PERIODIC_BCS:
        pressure_values = periodic_rows(pressure_values)
        pressure_boundary_values = periodic_rows(pressure_boundary_values)
    pressure_gradient_cpu = [
        (sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags(area_vectors_cpu[:,j]) @ pressure_values).tocsr() for j in range(3)
    ]
    pressure_gradient_bc_cpu = [
        (sp.diags(1/np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags(area_vectors_cpu[:,j]) @ pressure_boundary_values).tocsr()
        for j in range(3)
    ]
    #Split the pressure face flux into a centre-to-centre part and a nonorthogonal correction.
    pressure_distance_vectors = np.asarray(d)
    alpha_pressure = np.sum(area_vectors_cpu*pressure_distance_vectors, axis=1)/np.sum(pressure_distance_vectors*pressure_distance_vectors,
        axis=1)
    k_pressure = area_vectors_cpu - alpha_pressure[:,None]*pressure_distance_vectors
    pressure_active = connected_faces | np.asarray(pressure_dirichlet_faces)
    pressure_face_cpu = sp.diags(alpha_pressure*pressure_active) @ (sp.diags(connected_faces.astype(float)) @ face_n - face_o)
    # The normal derivative uses Ham's adjacent-cell average of the SAME gradient.
    gradient_average = sp.diags(np.where(connected_faces, .5, 1.)) @ face_o + sp.diags(np.where(connected_faces, .5, 0.)) @ face_n
    for component_id in range(3):
        pressure_face_cpu += sp.diags(k_pressure[:,component_id]*pressure_active) @ gradient_average @ pressure_gradient_cpu[component_id]
    if USE_PERIODIC_BCS:
        pressure_face_cpu = periodic_rows(pressure_face_cpu, sign=-1.0)
    pressure_operator_cpu['J'] = pressure_face_cpu.tocsr()
    pressure_face_bc_cpu = sp.diags(alpha_pressure*np.asarray(pressure_dirichlet_faces)).tocsr()
    for component_id in range(3):
        gradient_boundary_cpu = pressure_gradient_bc_cpu[component_id]
        pressure_face_bc_cpu += sp.diags(k_pressure[:,component_id]*pressure_active) @ gradient_average @ gradient_boundary_cpu
    if USE_PERIODIC_BCS:
        pressure_face_bc_cpu = periodic_rows(pressure_face_bc_cpu, sign=-1.)
    del pressure_face_cpu, pressure_values, pressure_average, gradient_average, face_o, face_n
    del pressure_skew, boundary_skew, pressure_skew_bc, pressure_boundary_values, pressure_free
    #The pressure matrix is minus the divergence of the pressure face flux.
    pressure_poisson_cpu = (-divergence_cpu @ pressure_operator_cpu['J']).tocsr()
    if pressure_has_nullspace:
        pressure_poisson_cpu = pressure_poisson_cpu + sp.coo_matrix(([1.0], ([0], [0])), shape=pressure_poisson_cpu.shape).tocsr()

    # Keep pressure gradients in difference form: large absolute pressures must not
    # cancel inside CSR products. This is the uploaded WLS formula contracted once.
    pressure_fit, pressure_lift = (np.asarray(a) for a in q_pressure)
    pressure_weights = jnp.asarray(
        np.einsum('cij,csj->csi', pressure_fit[:,0,:3,:], np.asarray(q_ai), optimize=True)/np.asarray(q_h)[:,None,None]
    )
    pressure_boundary = jnp.asarray(
        -np.einsum('cib,cb->ci', pressure_lift[:,0,:3,:], np.asarray(pressure_dirichlet_faces)[np.asarray(q_bf)], optimize=True)
        /np.asarray(q_h)[:,None]
    )

    #Return the assembled matrices and boundary contributions.
    return (
        setup_t0, owner_ids, neighbour_ids, topology_np,
        divergence_cpu, volume_matrix, velocity_bc_values, velocity_operators_cpu,
        current_operator, velocity_boundary_cpu, mass_face_cpu, mass_face_bc_cpu,
        coefficient_face_cpu, initial_U_cpu, polymer_operator_cpu, pressure_operator_cpu,
        pressure_gradient_cpu, pressure_gradient_bc_cpu, pressure_face_bc_cpu, pressure_poisson_cpu,
        pressure_fit, pressure_lift, pressure_weights, pressure_boundary,
    )
