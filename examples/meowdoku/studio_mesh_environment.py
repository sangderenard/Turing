"""Exact authored feature boundaries in the incumbent fountain environment ABI.

This is an opt-in native-law environment, never a default-law change. The
complete mesh snapshot is admitted before compilation. Vertex inputs remain
named ABI fields, but changing this validated snapshot requires rebaking.
Geometry/sign/feature failures enter the existing n_out diagnostic rather
than silently dropping a contact and declaring a hidden first frame ready.
"""
from meowdoku import fountain3d as F
from meowdoku.studio_contacts import room_planes,closest_triangle
from meowdoku.studio_environment import StudioEnvironment,Part,ROOM_NAMES,SCHEMA,_points
from meowdoku.studio_mesh_manifold import NativeMeshBoundary
from meowdoku.studio_cuboid_union import native_feature_capacity
import copy

CONTACT_MODEL="native-local-features-v1"
SOUP_CONTACT_MODEL="nearest-source-triangle-v1"
BODY_BOUNDARY_PAIR_BUDGET=50000


def coplanar_internal_edges(parts):
    """Mark only paired, exactly coplanar native edges of the same body.

    This changes contact feature ownership, never vertices or the collision
    surface. Open edges, folds, different bodies and ambiguous multi-face
    edges retain their ordinary finite-edge contacts.
    """
    import numpy as np
    rows={};count=0
    for part in parts:
        for triangle in part.triangles:
            p=tuple(tuple(float(np.float32(x)) for x in part.vertices[i]) for i in triangle)
            for edge in range(3):
                a,b=p[edge],p[(edge+1)%3]
                rows.setdefault((part.body_id,tuple(sorted((a,b)))),[]).append((count,edge,p))
            count+=1
    flags=np.zeros(count,np.float32)
    for neighbors in rows.values():
        if len(neighbors)!=2:continue
        (left,le,a),(right,re,b)=neighbors
        if a[le]!=b[(re+1)%3] or a[(le+1)%3]!=b[re]:continue
        a,b=np.asarray(a,np.float64),np.asarray(b,np.float64)
        n=np.cross(a[1]-a[0],a[2]-a[0]);other=np.cross(b[1]-b[0],b[2]-b[0])
        if np.dot(n,other)>0 and np.all(np.cross(n,other)==0) and np.all((b-a[0])@n==0):
            flags[left]+=1<<le;flags[right]+=1<<re
    return flags


def disjoint_body_boundaries(parts,boundaries):
    """Prove separate boundaries of one static body cannot double a surface.

    Merely having different part IDs is insufficient. Boundaries may neither
    cross nor touch; closed volumes may not contain another component. Exact
    alternative ray directions change only the proof query, never a vertex or
    seed. Ambiguity at every bounded direction refuses the compound.
    """
    from meowdoku.studio_mesh_embedding import verify_native_embedding
    from meowdoku.studio_mesh_bake import StudioMeshBake
    from meowdoku.studio_mesh_certificate import component_seed_certificate
    groups={};proofs=[]
    for i,part in enumerate(parts):groups.setdefault(part.body_id,[]).append(i)
    for body,indices in groups.items():
        if len(indices)<2:continue
        vertices=[];triangles=[];ids=[]
        for i in indices:
            boundary=boundaries[i];offset=len(vertices)
            vertices.extend(boundary.vertices)
            triangles.extend(tuple(v+offset for v in tri) for tri in boundary.triangles)
            ids.extend(f"{parts[i].id}/{source}" for source in boundary.source_ids)
        # The measured complete 1,208-triangle underlight needs 46,544 BVH
        # leaf pairs (13,996 exact pairs). This explicit bounded allowance
        # executes every pair; no intersection is skipped to fit a budget.
        proof=verify_native_embedding(vertices,triangles,ids,max_pairs=BODY_BOUNDARY_PAIR_BUDGET)
        containment=[]
        for i in indices:
            boundary=boundaries[i]
            if not boundary.closed:continue
            faces=[[*[boundary.vertices[v] for v in tri],parts[i].materials[t]] for t,tri in enumerate(boundary.triangles)]
            bake=StudioMeshBake.from_faces(faces,source_ids=boundary.source_ids,frame_id="native-compound:"+proof.digest)
            for j in indices:
                if i==j:continue
                certificate=None
                for direction in ((1,0,0),(0,1,0),(0,0,1),(1,2,3),(2,3,5)):
                    result=component_seed_certificate(bake,tuple(range(len(faces))),boundaries[j].vertices[0],
                        component_id=parts[i].id,closed=True,embedded_boundary_evidence=boundary.embedded_boundary_evidence,
                        direction=direction)
                    if result["certified"]:certificate=result;break
                if certificate is None or certificate["position"]!="outside":
                    raise ValueError(f"{body}: separate boundary {parts[j].id} is inside or uncertified against {parts[i].id}; exact union required")
                containment.append({"container":parts[i].id,"component":parts[j].id,
                    "position":"outside","direction":certificate["direction"]})
        proofs.append({"bodyId":body,"partIds":[parts[i].id for i in indices],
                       "embedding":proof.to_data(),"containment":containment})
    return proofs


class StudioMeshEnvironment(StudioEnvironment):
    def __init__(self,packet):
        if packet.get("schema")!=SCHEMA or packet.get("contact_model")!=CONTACT_MODEL:
            raise ValueError("explicit native feature-mesh scene contract required")
        bounds=_points([packet["room"]["low"],packet["room"]["high"]],"room bounds")
        if any(a>=b for a,b in zip(*bounds)):
            raise ValueError("room bounds must strictly increase")
        self.bounds=tuple(map(tuple,bounds))
        parts=[];boundaries=[]
        for record in packet.get("parts",()):
            ident=record.get("id");body=record.get("bodyId",ident)
            if not isinstance(ident,str) or not ident:
                raise ValueError("a feature boundary needs a stable part identity")
            boundary=NativeMeshBoundary(record.get("vertices"),record.get("triangles"),record.get("sourceTriangleIds",()),
                closed=record.get("closed"),body_id=body,
                embedded_boundary_evidence=record.get("embeddedBoundaryEvidence"),
                max_features=native_feature_capacity(record))
            materials=record.get("materialIds")
            if not isinstance(materials,(list,tuple)) or len(materials)!=len(boundary.triangles) or any(type(m) is not int or m<0 for m in materials):
                raise ValueError("every feature triangle must retain its source material identity")
            parts.append(Part(ident,body,boundary.closed,boundary.vertices,boundary.triangles,tuple(materials)))
            boundaries.append(boundary)
        if len({p.id for p in parts})!=len(parts):
            raise ValueError("native boundary part IDs must be unique")
        compound_proofs=disjoint_body_boundaries(parts,boundaries)
        self.parts=tuple(parts);self.boundaries=tuple(boundaries)
        self.input_names=ROOM_NAMES+tuple(self.vertex_name(i,j,k) for i,p in enumerate(parts) for j in range(len(p.vertices)) for k in range(3))
        self.geometry_contract={"contact_model":CONTACT_MODEL,"snapshot_vertices":"immutable-native-f32",
            "bodyBoundaryPairBudget":BODY_BOUNDARY_PAIR_BUDGET,
            "disjointBodyBoundaries":compound_proofs,
            "boundaries":[{"id":p.id,"bodyId":p.body_id,"digest":b.digest,
                           "sourceTriangleIds":list(b.source_ids),"embeddedBoundaryEvidence":b.embedded_boundary_evidence,
                           "maxCoordinateRounding":b.max_coordinate_rounding,
                           "sourceProvenance":copy.deepcopy(record.get("sourceProvenance"))}
                          for p,b,record in zip(self.parts,self.boundaries,packet.get("parts",()))]}

    def _vertices(self,i,a):
        return tuple(tuple(a[self.vertex_name(i,j,k)] for k in range(3)) for j in range(len(self.parts[i].vertices)))

    def contacts(self,p,radius,live,a,wall):
        low,high=tuple(a[k] for k in ROOM_NAMES[:3]),tuple(a[k] for k in ROOM_NAMES[3:])
        for distance,normal in room_planes(p,low,high):
            wall(F._cap(radius-distance,6.0*radius),live,normal)
        for i,boundary in enumerate(self.boundaries):
            boundary.apply(p,radius,live,wall,self._vertices(i,a))

    def contains(self,p,radius,a):
        inside=p[0]*0.0+1.0
        for k in range(3):
            inside=inside*F.as_float(p[k]>=a[ROOM_NAMES[k]]-radius)*F.as_float(p[k]<=a[ROOM_NAMES[k+3]]+radius)
        # Admission is for these exact rounded vertices. Runtime setters may
        # not alter a validated surface while an old product is still in use.
        for i,(part,boundary) in enumerate(zip(self.parts,self.boundaries)):
            for j,vertex in enumerate(part.vertices):
                for k,value in enumerate(vertex):
                    inside=inside*F.as_float(a[self.vertex_name(i,j,k)]==float(value))
            _,diag=boundary.query(p,self._vertices(i,a))
            inside=inside*diag["finite"]*diag["geometry_valid"]*diag["nearest_found"]
            inside=inside*F.as_float(diag["sign_ambiguous"]==0.0)*F.as_float(diag["singular_features"]==0.0)
            inside=inside*F.as_float(diag["nearest_distance"]>=-radius)
        return inside


#: Studio's values of the contact law's two blends and of EVERY scaling constant it uses (studio_rigid_dynamics.CONTACT_NAMES beyond the
#: body's own), in metres and seconds. All are uniforms of the rigid law: required, and changeable without a rebuild. The blends are off
#: (Studio has no Hertz or cohesion control). The slip speed, spin reference, Hertz reference, cohesion range and friction share are the
#: fountain's numbers read in Studio's units; the cohesion gravity is Studio's 9.81 m/s^2. These numbers are a starting point, not a
#: measured calibration for Studio.
STUDIO_CONTACT={"contact_hertz":0.0,"contact_cohesion":0.0,"contact_slip_speed":0.02,"contact_spin_reference":2.0,
    "contact_hertz_reference":0.04,"contact_cohesion_range":0.1,"contact_friction_share":0.15,"contact_cohesion_gravity":9.81}


class StudioTriangleSoupEnvironment(StudioEnvironment):
    """One nearest two-sided source surface for arbitrary Studio mesh parts.

    Outside a union of overlapping source solids, the nearest source triangle
    is necessarily exterior: a segment to an interior triangle crosses the
    union boundary first. This exact unsigned surface rule also accepts open,
    disconnected and nonmanifold imported meshes. It does not infer enclosed
    volume or resolve a body already started inside a solid. Rigid captures
    use finite convex/triangle manifolds and one pose solve. The legacy sphere
    environment remains available only to its existing non-Studio callers.
    """
    def __init__(self,packet):
        import numpy as np
        from meowdoku.studio_environment import Part

        if packet.get("schema")!=SCHEMA or packet.get("contact_model")!=SOUP_CONTACT_MODEL:
            raise ValueError("explicit source-triangle Studio contact contract required")
        room=packet.get("room")
        if room is None:
            self.bounds=None
        else:
            bounds=_points([room["low"],room["high"]],"room bounds")
            if np.any(bounds[0]>=bounds[1]):raise ValueError("room bounds must strictly increase")
            self.bounds=tuple(map(tuple,bounds))
        parts=[];provenance=[]
        for record in packet.get("parts",()):
            ident=record.get("id");body=record.get("bodyId",ident)
            group=record.get("contactGroup","environment")
            vertices=_points(record.get("vertices"),ident or "source part")
            triangles=record.get("triangles");materials=record.get("materialIds")
            sources=record.get("sourceTriangleIds")
            if (not isinstance(ident,str) or not ident or not isinstance(body,str) or not body or
                not isinstance(group,str) or not group or
                not isinstance(triangles,list) or not triangles or
                not isinstance(materials,list) or len(materials)!=len(triangles) or
                not isinstance(sources,list) or len(sources)!=len(triangles) or len(set(sources))!=len(sources)):
                raise ValueError("source triangle part needs complete identity, materials and faces")
            if any(len(t)!=3 or any(type(i) is not int or not 0<=i<len(vertices) for i in t)
                   for t in triangles):
                raise ValueError(f"{ident}: invalid native source triangle indices")
            if any(type(m) is not int or m<0 for m in materials) or any(not isinstance(s,str) or not s for s in sources):
                raise ValueError(f"{ident}: invalid source material or triangle identity")
            parts.append(Part(ident,body,False,tuple(map(tuple,vertices)),tuple(map(tuple,triangles)),tuple(materials)))
            provenance.append({"id":ident,"bodyId":body,"contactGroup":group,"sourceTriangleIds":list(sources),
                "sourceProvenance":copy.deepcopy(record.get("sourceProvenance"))})
        if not parts or len({p.id for p in parts})!=len(parts):
            raise ValueError("source-triangle scene needs distinct nonempty parts")
        self.parts=tuple(parts)
        self.input_names=(ROOM_NAMES if self.bounds is not None else ())+tuple(
            self.vertex_name(i,j,k) for i,p in enumerate(parts) for j in range(len(p.vertices)) for k in range(3))
        self.geometry_contract={"contact_model":SOUP_CONTACT_MODEL,"snapshot_vertices":"immutable-native-f32",
            "surface_rule":"nearest-two-sided-source-triangle","enclosed_volume_sign":False,
            "room_contacts":self.bounds is not None,
            "boundaries":provenance}
        self.rigid_body=copy.deepcopy(packet.get("rigid_body"))
        if self.rigid_body is not None:
            from meowdoku.studio_rigid_dynamics import RigidContactProgram
            self.triangle_count=sum(len(p.triangles) for p in self.parts)
            self.internal_edge_flags=coplanar_internal_edges(self.parts)
            self.dynamic_input_names=tuple(f"scene_triangle_{v}{k}" for v in range(3) for k in range(3))+("scene_triangle_seams",)
            self.input_names=(ROOM_NAMES if self.bounds is not None else ())+self.dynamic_input_names
            self.geometry_contract.update(surface_rule="finite-convex-triangle-manifold",
                triangle_lanes=self.triangle_count,manifold_slots=8,room_contact_side="authored-inward",
                contact_coordinates="world-oriented-com-relative")
            self.geometry_contract["internal_edge_rule"]="paired-exact-coplanar-native-body"
            self.room_triangle_ranges=[]
            offset=0
            for part,source in zip(self.parts,provenance,strict=True):
                end=offset+len(part.triangles)
                if self.bounds is not None and (source.get("sourceProvenance") or {}).get("authoredConstruction")=="inward-room-plane":
                    self.room_triangle_ranges.append((offset,end))
                offset=end
            self.state_names=RigidContactProgram.state_names
            self.constant_names=("pid",)
            # Every column the contact law reads is a named uniform of this law: the body's own values and ALL of the law's
            # scaling constants and blends (STUDIO_CONTACT). None is a constant of the fountain's law here.
            self.uniform_names=("grav_x","grav_y","grav_z","inverse_mass","friction","restitution","body_radius","contact_frequency","rolling_resistance")+tuple(
                f"inverse_inertia_{i}{j}" for i in range(3) for j in range(3))+tuple(STUDIO_CONTACT)+("physics_scale",)
            self.geometry_contract["contact_response"]="fountain-contact-forces-at-lever-arms"
            self.runtime_input_names=("grav_x","grav_y","grav_z")
            self.iota_names=("pid",)
            self.diagnostic_names=F.DIAGNOSTICS
            self.output_names=tuple(f"{name}_next" for name in self.state_names)+("cr","cg","cb","rad","shown")+F.DIAGNOSTICS

    @property
    def arguments(self):
        if self.rigid_body is not None:
            return self.state_names+self.constant_names+self.uniform_names+self.input_names
        return super().arguments

    def law(self,pad,active=None,*,dt=F.DT):
        if self.rigid_body is None:
            return super().law(pad,active,dt=dt)
        if pad!=max(2,self.triangle_count) or active!=1:
            raise ValueError("the displayed Studio subject owns exactly one rigid state")
        from src.common.tensors import AbstractTensor as T
        from meowdoku.studio_rigid_collision import convex_triangle_contacts,contact_triangle_covers
        from meowdoku.studio_rigid_dynamics import _dot,_rotation,_matvec,_world_inverse_inertia,rigid_force_step,contact_arguments
        hull=self.rigid_body["hull"]
        def step(*values):
            a=dict(zip(self.arguments,values,strict=True))
            # One authoritative body in lane zero; lanes are finite scene
            # triangles, not particles. The existing gather/pass compiler
            # broadcasts its pose before the parallel narrow phase.
            original=dict(a)
            zero=a["pid"]*0.0;one=zero+1.0
            for name in self.state_names:a[name]=a[name].index_select(0,zero)
            p=tuple(a[k] for k in ("x","y","z"));q=tuple(a[k] for k in ("qx","qy","qz","qw"))
            live=F.as_float(a["pid"]<active)
            # Geometry and mechanics are uniform inputs to a body-lane law.
            # Lift them onto that lane before the finite-feature comparisons.
            for name in self.uniform_names+self.input_names:a[name]=zero+a[name]
            rotation=_rotation(q)
            # Translation-invariant contact math stays near the body COM.
            # Adding a millimetre hull to metre-scale scene coordinates before
            # SAT/clipping loses plane/lever-arm precision in the f32 contract.
            vertices=tuple(tuple(_dot(rotation[k],vertex) for k in range(3)) for vertex in hull["vertices"])
            triangle=tuple(tuple(a[f"scene_triangle_{v}{k}"]-p[k] for k in range(3)) for v in range(3))
            inward=zero>1
            for first,last in self.room_triangle_ranges:
                inward=inward|((a["pid"]>=first)&(a["pid"]<last))
            seams=a["scene_triangle_seams"]
            internal=tuple(((seams/(2**k)).floor()-2*(seams/(2**(k+1))).floor())>0.5 for k in range(3))
            pool=convex_triangle_contacts(vertices,hull.get("contactFaces",hull["triangles"]),
                hull.get("contactEdges",hull["edges"]),triangle,inward=inward,internal_edges=internal)
            available=[(row[3]>0.5)&(a["pid"]<self.triangle_count) for row in pool]
            distances=[zero for row in pool]
            contacts=[]
            # The fountain's existing fixed-order gather reduction selects
            # contacts across ALL source triangle lanes. No truncation of
            # scene candidates and no copy of the solver per triangle.
            for slot in range(8):
                best_score=zero-1e30
                best=(zero,)*8
                for j,row in enumerate(pool):
                    score=row[2] if slot==0 else distances[j]
                    take=available[j]&(score>best_score)
                    best_score=T.where(take,score,best_score)
                    flat=row[0]+row[1]+(row[2],row[3])
                    best=tuple(T.where(take,value,old) for value,old in zip(flat,best))
                for shift in F.reduction_shifts(pad):
                    partner=(a["pid"]+float(shift)).clamp(0.0,float(pad-1))
                    other=best_score.index_select(0,partner)
                    take=(a["pid"]+shift<pad)&(other>best_score)
                    best_score=T.where(take,other,best_score)
                    best=tuple(T.where(take,value.index_select(0,partner),value) for value in best)
                best=tuple(value.index_select(0,zero) for value in best)
                contacts.append((best[:3],best[3:6],best[6],best[7]))
                for j,row in enumerate(pool):
                    delta=tuple(row[0][k]-best[k] for k in range(3))
                    normals=tuple(row[1][k]-best[k+3] for k in range(3))
                    d=_dot(delta,delta)+a["body_radius"]**2*_dot(normals,normals)
                    available[j]=available[j]&(d>1e-14)
                    distances[j]=d if slot==0 else T.where(d<distances[j],d,distances[j])
                    # Once extreme contacts span a face footprint, its mesh
                    # seams/interior points add no independent support. Do not
                    # change stiffness merely by triangulating the table.
                    for first in range(slot):
                        for second in range(first+1,slot):
                            covered=contact_triangle_covers(row[0],row[1],contacts[first],contacts[second],contacts[-1])
                            available[j]=available[j]&(covered==False)
            # RESPONSE: every selected contact writes a force at its lever arm through the fountain's contact law, the forces
            # sum and the integrator integrates them (rigid_force_step). The selection above is geometry and is unchanged.
            result=rigid_force_step(p,q,tuple(a[k] for k in ("vx","vy","vz")),
                tuple(a[k] for k in ("wx","wy","wz")),a["inverse_mass"],
                tuple(tuple(a[f"inverse_inertia_{i}{j}"] for j in range(3)) for i in range(3)),contacts,
                dt=dt,gravity=tuple(a[k] for k in self.runtime_input_names),friction=a["friction"],
                restitution=a["restitution"],body_inertia=self.rigid_body["inertiaKgM2"],
                contact_points_relative=True,**contact_arguments(a))
            state=tuple(T.where(live>0.5,c,original[name]) for name,c in zip(self.state_names,
                (c for row in result for c in row),strict=True))
            finite=one
            for c in state:finite=finite*F.as_float((c==c)&(c.abs()/2.0**127<2.0))
            inside=one
            if self.bounds is not None:
                for k in range(3):
                    inside=inside*F.as_float(result[0][k]>=a[ROOM_NAMES[k]]-a["body_radius"])
                    inside=inside*F.as_float(result[0][k]<=a[ROOM_NAMES[k+3]]+a["body_radius"])
            speed2=_dot(result[2],result[2])
            inertia=_world_inverse_inertia(result[1],self.rigid_body["inertiaKgM2"])
            energy=.5*(speed2/a["inverse_mass"]+_dot(result[3],_matvec(inertia,result[3])))
            diagnostics={name:zero for name in F.DIAGNOSTICS}
            diagnostics.update(ke=energy,vmax2=speed2,n_nan=one-finite,
                               n_out=finite*(one-inside),n_live=finite*inside,n_parked=zero+pad-active)
            return state+(one,one,one,zero+a["body_radius"],live)+tuple(diagnostics[k] for k in F.DIAGNOSTICS)
        return step

    def contacts(self,p,radius,live,a,wall):
        from src.common.tensors import AbstractTensor as T
        if self.bounds is not None:
            low,high=tuple(a[k] for k in ROOM_NAMES[:3]),tuple(a[k] for k in ROOM_NAMES[3:])
            for distance,normal in room_planes(p,low,high):
                wall(F._cap(radius-distance,6.0*radius),live,normal)
        zero=p[0]*0.0;distance=zero+1.0e30;valid=zero;normal=(zero,zero,zero)
        for i,part in enumerate(self.parts):
            for triangle in self._triangles(i,a):
                candidate,candidate_normal,_,okay=closest_triangle(p,*triangle)
                take=(okay>0.0)&((valid<0.5)|(candidate<distance))
                distance=T.where(take,candidate,distance)
                normal=tuple(T.where(take,candidate_normal[k],normal[k]) for k in range(3))
                valid=valid+F.as_float(take)*(1.0-valid)
        wall(F._cap(radius-distance,6.0*radius),live*valid,normal)

    def uniforms(self):
        values={}
        if self.bounds is not None:
            values.update(zip(ROOM_NAMES,(v for side in self.bounds for v in side)))
        if self.rigid_body is None:
            values.update({self.vertex_name(i,j,k): vertex[k]
                           for i,part in enumerate(self.parts)
                           for j,vertex in enumerate(part.vertices) for k in range(3)})
        if self.rigid_body is not None:
            body=self.rigid_body
            values.update(inverse_mass=body["inverseMass"],friction=body["contact"]["friction"],
                          restitution=body["contact"]["restitution"],body_radius=body["radiusM"],
                          contact_frequency=body["contact"]["frequency"],rolling_resistance=body["contact"]["rollingResistance"])
            values.update({f"inverse_inertia_{i}{j}":body["inverseInertia"][i][j] for i in range(3) for j in range(3)})
            values.update(STUDIO_CONTACT)
            # The subject's OPTIONAL physics scale (1 when the packet names none): see studio_rigid_dynamics.rigid_force_step.
            physics_scale=body.get("physicsScale",1.0)
            if type(physics_scale) not in (int,float) or not physics_scale>0 or physics_scale==float("inf"):
                raise ValueError("invalid Studio physics scale")
            values["physics_scale"]=physics_scale
        return {name:F._f32(value) for name,value in values.items()}

    def static_feeds(self,pad):
        import numpy as np
        triangles=np.zeros((pad,3,3),dtype=np.float32)
        triangles[:self.triangle_count]=[tuple(part.vertices[i] for i in tri)
            for part in self.parts for tri in part.triangles]
        feeds={f"scene_triangle_{v}{k}":triangles[:,v,k].copy() for v in range(3) for k in range(3)}
        feeds["scene_triangle_seams"]=np.zeros(pad,np.float32)
        feeds["scene_triangle_seams"][:self.triangle_count]=self.internal_edge_flags
        return feeds

    def contains(self,p,radius,a):
        if self.bounds is None:
            return p[0]*0.0+1.0
        return super().contains(p,radius,a)
