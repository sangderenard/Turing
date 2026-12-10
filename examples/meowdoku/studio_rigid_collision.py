"""Tensor narrow phase for a convex rigid hull against source scene triangles.

The existing ContactTriangleIndex supplies nearby source triangles. This test
retains their finite extent, including edge separation; an obstacle triangle
is never promoted to an infinite supporting plane. Inputs are world-space
tensor columns, so candidate body/triangle pairs can execute in parallel.
"""
from src.common.tensors import AbstractTensor as T
from meowdoku.studio_rigid_dynamics import _dot, _cross


def convex_contact_features(vertices, triangles):
    """Remove only exact coplanar tessellation features from a static hull.

    The contact kernel needs one halfspace per face and real ridge edges;
    triangulation diagonals add neither. Prove equality on the native-f32
    constants with rational arithmetic before compiling. Keep all source
    geometry and every noncoplanar edge, however small its dihedral angle.
    """
    from fractions import Fraction
    import numpy as np

    points = [tuple(Fraction(float(np.float32(x))) for x in p) for p in vertices]
    planes = []
    representatives = {}
    adjacent = {}
    for index, triangle in enumerate(triangles):
        a, b, c = (points[i] for i in triangle)
        u, v = tuple(b[k]-a[k] for k in range(3)), tuple(c[k]-a[k] for k in range(3))
        normal = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        pivot = next((x for x in normal if x), None)
        if pivot is None:
            raise ValueError("native convex contact face is degenerate")
        plane = tuple(x/pivot for x in normal) + (sum(normal[k]*a[k] for k in range(3))/pivot,)
        planes.append(plane)
        representatives.setdefault(plane, tuple(triangle))
        for a, b in zip(triangle, (*triangle[1:], triangle[0])):
            adjacent.setdefault(tuple(sorted((a,b))), []).append(index)
    edges = tuple(edge for edge, owners in sorted(adjacent.items())
                  if len(owners) != 2 or planes[owners[0]] != planes[owners[1]])
    return tuple(representatives.values()), edges


def _sub(a, b):
    return (a[0]-b[0],a[1]-b[1],a[2]-b[2])


def _safe(value):
    return T.where(value != 0.0, value, value*0.0+1.0)


def contact_triangle_covers(point, normal, a, b, c, *, tolerance=1e-7):
    """Whether three selected contacts already cover this face footprint.

    Internal tessellation points must not add extra springs beneath a rigid
    face. Test in the contact plane; retain corners, other normals and genuine
    outside points. The tolerance is the same contact-coordinate tolerance
    used for clipping and duplicate removal, not a mesh modification.
    """
    same=(a[3]>0.5)&(b[3]>0.5)&(c[3]>0.5)
    for row in (a,b,c):
        delta=_sub(row[1],normal)
        same=same&(_dot(delta,delta)<1e-12)
    ab,bc,ca=_sub(b[0],a[0]),_sub(c[0],b[0]),_sub(a[0],c[0])
    area=_dot(_cross(ab,_sub(c[0],a[0])),normal)
    sign=T.where(area>=0,area*0+1,area*0-1)
    edge_lengths=tuple(_dot(edge,edge).sqrt() for edge in (ab,bc,ca))
    inside=same&(area.abs()>tolerance*sum(edge_lengths))
    for edge,origin,length in zip((ab,bc,ca),(a[0],b[0],c[0]),edge_lengths):
        inside=inside&(sign*_dot(_cross(edge,_sub(point,origin)),normal)>=-tolerance*length)
    return inside


def _segment_pair(p, q, r, s):
    """Closest points on two nondegenerate finite source edges."""
    u,v,w=_sub(q,p),_sub(s,r),_sub(p,r)
    a,b,c,e,f=_dot(u,u),_dot(u,v),_dot(u,w),_dot(v,v),_dot(v,w)
    determinant=a*e-b*b
    along=T.where(determinant>0, (b*f-c*e)/_safe(determinant), a*0).clamp(0,1)
    other=(b*along+f)/_safe(e)
    along=T.where(other<0,(-c/_safe(a)).clamp(0,1),along)
    along=T.where(other>1,((b-c)/_safe(a)).clamp(0,1),along)
    other=other.clamp(0,1)
    return tuple(p[k]+along*u[k] for k in range(3)),tuple(r[k]+other*v[k] for k in range(3))


def convex_triangle_contacts(vertices, faces, edges, triangle, *, tolerance=1e-7, margin=1e-5, inward=None, internal_edges=None):
    """Clip finite support features and reduce to four body contact points.

    Candidates come from hull vertices, triangle vertices and edge crossings.
    Face contacts retain their individual plane penetrations; edge contacts use
    the SAT touching configuration. Returned positions lie on the original
    hull for impulse lever arms. Tolerance merges coordinate duplicates; the
    contact margin admits shallow face points after SAT establishes overlap.
    """
    if tolerance<=0 or margin<0:
        raise ValueError("positive geometric tolerance and nonnegative contact margin required")
    hit,normal,depth,internal_axis=convex_triangle_sat(vertices,faces,edges,triangle,
        internal_edges=internal_edges,return_internal_axis=True)
    zero=depth*0
    tri_normal=_cross(_sub(triangle[1],triangle[0]),_sub(triangle[2],triangle[0]))
    tri_length=_dot(tri_normal,tri_normal).sqrt()
    unit=tuple(v/_safe(tri_length) for v in tri_normal)
    if inward is not None:
        # An admitted inward room wall bounds a halfspace, not a two-sided
        # sheet. SAT's shortest exit flips after the COM crosses the plane
        # and disappears once the hull is wholly outside. Preserve the
        # authored inward side through penetration; finite triangle clipping
        # below still determines the actual contact footprint.
        signed_depth=_dot(triangle[0],unit)-_dot(vertices[0],unit)
        for vertex in vertices[1:]:
            candidate=_dot(triangle[0],unit)-_dot(vertex,unit)
            signed_depth=T.where(candidate>signed_depth,candidate,signed_depth)
        hit=T.where(inward,(signed_depth>=0)&(tri_length>0),hit)
        normal=tuple(T.where(inward,u,n) for u,n in zip(unit,normal))
        depth=T.where(inward,signed_depth,depth)
    face_contact=(_dot(normal,unit).abs()>1.0-1e-6)|internal_axis
    # A face manifold clips against the triangle's actual plane. A nearly
    # parallel SAT edge axis defines a different supporting plane; using it
    # here drops incident corners at a coplanar tessellation seam. Keep the
    # chosen side, but use the face normal/depth for the face clipping path.
    facing=T.where(_dot(normal,unit)<0,zero-1,zero+1)
    plane=_dot(triangle[0],unit)
    low=high=_dot(vertices[0],unit)
    for vertex in vertices[1:]:
        projection=_dot(vertex,unit)
        low=T.where(projection<low,projection,low);high=T.where(projection>high,projection,high)
    # An internal edge's SAT side can be lateral. Its owning plane supplies
    # the two-sided exit; an authored inward room remains explicitly inward.
    facing=T.where(internal_axis,T.where(plane-low<=high-plane,zero+1,zero-1),facing)
    if inward is not None:facing=T.where(inward,zero+1,facing)
    normal=tuple(T.where(face_contact,facing*u,n) for u,n in zip(unit,normal))
    face_depth=T.where(facing>0,plane-low,high-plane)
    depth=T.where(face_contact,face_depth,depth)
    shifted=tuple(tuple(v[k]+normal[k]*depth for k in range(3)) for v in vertices)
    support=_dot(triangle[0],normal)
    for v in triangle[1:]:
        projection=_dot(v,normal)
        support=T.where(projection>support,projection,support)
    on_support=lambda v: (_dot(v,normal)-support).abs()<=tolerance
    sides=[]
    for i in range(3):
        side=_cross(unit,_sub(triangle[(i+1)%3],triangle[i]))
        length=_dot(side,side).sqrt()
        sides.append((triangle[i],tuple(v/_safe(length) for v in side)))
    def in_triangle(v):
        inside=(_dot(_sub(v,triangle[0]),unit)).abs()<=tolerance
        for origin,side in sides:
            inside=inside & (_dot(_sub(v,origin),side)>=-tolerance)
        return inside
    center=tuple(sum(v[k] for v in shifted)/float(len(shifted)) for k in range(3))
    planes=[]
    for a,b,c in faces:
        n=_cross(_sub(shifted[b],shifted[a]),_sub(shifted[c],shifted[a]))
        length=_dot(n,n).sqrt()
        sign=T.where(_dot(n,_sub(center,shifted[a]))>0,zero-1,zero+1)
        planes.append((shifted[a],tuple(sign*v/_safe(length) for v in n)))
    def in_hull(v):
        inside=hit
        for origin,n in planes:
            inside=inside & (_dot(_sub(v,origin),n)<=tolerance)
        return inside
    # Translating the entire hull to its deepest support point leaves just
    # one corner when a resting face is slightly tilted. Keep each point's
    # own plane penetration for a face contact; this retains its footprint
    # and allows the impulse solver to stop rocking without angular damping.
    projected=[]
    candidates=[]
    for original,moved in zip(vertices,shifted):
        own_depth=support-_dot(original,normal)
        projection=tuple(original[k]+normal[k]*own_depth for k in range(3))
        projected.append(projection)
        point=tuple(T.where(face_contact,original[k],moved[k]-normal[k]*depth) for k in range(3))
        valid=T.where(face_contact,(own_depth>=-margin) & in_triangle(projection),
                      on_support(moved) & in_triangle(moved))
        candidates.append((point,T.where(face_contact,own_depth,depth),hit & valid))
    for vertex in triangle:
        # Clip the line through this triangle vertex against every hull
        # halfspace. Its entering point is the actual incident hull surface,
        # including a small scene triangle wholly inside a larger body face.
        enter,leave=zero-1e30,zero+1e30
        line_valid=hit
        for moved_origin,n in planes:
            origin=tuple(moved_origin[k]-normal[k]*depth for k in range(3))
            denominator=_dot(n,normal)
            numerator=_dot(_sub(origin,vertex),n)
            distance=numerator/_safe(denominator)
            enter=T.where((denominator<0) & (distance>enter),distance,enter)
            leave=T.where((denominator>0) & (distance<leave),distance,leave)
            line_valid=line_valid & ((denominator!=0) | (numerator>=-tolerance))
        point=tuple(T.where(face_contact,vertex[k]+normal[k]*enter,vertex[k]-normal[k]*depth) for k in range(3))
        valid=T.where(face_contact,line_valid & (enter<=leave+tolerance) & (enter<=margin),
                      hit & on_support(vertex) & in_hull(vertex))
        candidates.append((point,T.where(face_contact,-enter,depth),valid))
    for a,b in edges:
        for i in range(3):
            c,d=triangle[i],triangle[(i+1)%3]
            edge_a=tuple(T.where(face_contact,projected[a][k],shifted[a][k]) for k in range(3))
            edge_b=tuple(T.where(face_contact,projected[b][k],shifted[b][k]) for k in range(3))
            p,q=_segment_pair(edge_a,edge_b,c,d)
            delta=_sub(p,q)
            direction=_sub(edge_b,edge_a)
            fraction=(_dot(_sub(p,edge_a),direction)/_safe(_dot(direction,direction))).clamp(0,1)
            original=tuple(vertices[a][k]+fraction*(vertices[b][k]-vertices[a][k]) for k in range(3))
            own_depth=support-_dot(original,normal)
            point=tuple(T.where(face_contact,original[k],p[k]-normal[k]*depth) for k in range(3))
            valid=hit & T.where(face_contact,own_depth>=-margin,on_support(p)) & (_dot(delta,delta)<=tolerance*tolerance)
            candidates.append((point,T.where(face_contact,own_depth,depth),valid))
    distances=[zero for _ in candidates]
    available=[valid for _,_,valid in candidates]
    contacts=[]
    for slot in range(4):
        best=zero-1e30
        point=(zero,zero,zero)
        selected_depth=zero
        found=zero>1
        for i,(candidate,own_depth,_) in enumerate(candidates):
            score=own_depth if slot==0 else distances[i]
            take=available[i] & (score>best)
            best=T.where(take,score,best)
            point=tuple(T.where(take,candidate[k],point[k]) for k in range(3))
            selected_depth=T.where(take,own_depth,selected_depth)
            found=found | take
        contacts.append((point,normal,selected_depth,T.where(found,zero+1,zero)))
        for i,(candidate,_,_) in enumerate(candidates):
            delta=_sub(candidate,point)
            distance=_dot(delta,delta)
            distances[i]=distance if slot==0 else T.where(distance<distances[i],distance,distances[i])
            available[i]=available[i] & (distance>tolerance*tolerance)
    return tuple(contacts)


def convex_triangle_sat(vertices, faces, edges, triangle, *, internal_edges=None, return_internal_axis=False):
    """Return (intersects, outward translation normal, penetration).

    ``faces`` and ``edges`` index the immutable convex body hull. Separating
    axes include both face sets and every hull-edge/triangle-edge cross.
    The normal is the shortest translation direction for moving the body
    out of the triangle. This is a narrow-phase predicate/axis, not a contact
    manifold: callers must clip features before assigning impulse lever arms.
    """
    if len(vertices) < 4 or len(triangle) != 3 or len(faces) == 0 or len(edges) == 0:
        raise ValueError("convex hull topology and one scene triangle are required")
    zero = vertices[0][0] * 0.0
    triangle_normal = _cross(_sub(triangle[1],triangle[0]), _sub(triangle[2], triangle[0]))
    intersects = _dot(triangle_normal, triangle_normal) > 0.0
    internal_axis=zero>1
    edge_start=1+len(faces)
    best_depth = zero + 1.0e30
    best_normal = (zero, zero, zero)
    # Traverse the same ordered axis set directly from resident topology.
    # Keep only the current axis instead of allocating every face/ridge cross.
    for axis_index in range(edge_start+3*len(edges)):
        if axis_index==0:
            axis_x,axis_y,axis_z=triangle_normal
        elif axis_index<edge_start:
            a,b,c=faces[axis_index-1]
            axis_x,axis_y,axis_z=_cross(_sub(vertices[b],vertices[a]),_sub(vertices[c],vertices[a]))
        else:
            a,b=edges[(axis_index-edge_start)//3]
            triangle_edge=(axis_index-edge_start)%3
            axis_x,axis_y,axis_z=_cross(_sub(vertices[b],vertices[a]),
                _sub(triangle[(triangle_edge+1)%3],triangle[triangle_edge]))
        axis=(axis_x,axis_y,axis_z)
        length2 = _dot(axis, axis)
        valid = length2 > 0.0
        length = T.where(valid, length2, zero + 1.0).sqrt()
        unit = (axis[0]/length, axis[1]/length, axis[2]/length)
        def interval(points):
            low = high = _dot(points[0], unit)
            for point_index in range(1,len(points)):
                projection = _dot(points[point_index], unit)
                low = T.where(projection < low, projection, low)
                high = T.where(projection > high, projection, high)
            return low, high
        low_a, high_a = interval(vertices)
        low_b, high_b = interval(triangle)
        positive, negative = high_b-low_a, high_a-low_b
        forward = positive <= negative
        depth = T.where(forward, positive, negative)
        intersects = intersects & ((depth >= 0.0) | (length2 == 0.0))
        take = valid & (depth < best_depth)
        feature=internal_edges[(axis_index-edge_start)%3] if internal_edges is not None and axis_index>=edge_start else zero>1
        internal_axis=T.where(take,feature,internal_axis)
        best_depth = T.where(take, depth, best_depth)
        best_normal = (
            T.where(take,T.where(forward,unit[0],-unit[0]),best_normal[0]),
            T.where(take,T.where(forward,unit[1],-unit[1]),best_normal[1]),
            T.where(take,T.where(forward,unit[2],-unit[2]),best_normal[2]))
    result=(intersects,best_normal,best_depth)
    return result+(internal_axis,) if return_internal_axis else result
