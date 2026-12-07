"""Exact-region admission must be authored, authenticated, and fail closed."""
import copy
import hashlib
import json
import struct
import numpy as np
import pytest
from examples.meowdoku.marble_spheres import saved_analytic_spheres, preflight_triangle_budget


@pytest.fixture
def sphere():
    # Same full-v1 shell counts and outward orientation, independently built.
    theta=np.linspace(0,np.pi,97);phi=np.arange(128)*2*np.pi/128
    points=np.stack(np.broadcast_arrays(np.sin(theta[:,None])*np.cos(phi),
        np.sin(theta[:,None])*np.sin(phi),np.cos(theta[:,None])),axis=-1)
    faces=[]
    for i in range(96):
        for j in range(128):
            k=(j+1)%128
            if i:faces.append([points[i,j],points[i+1,j],points[i,k]])
            if i<95:faces.append([points[i,k],points[i+1,j],points[i+1,k]])
    vertices=np.asarray(faces,np.float32)
    assert len(vertices)==24320
    regions={'version':1,'spheres':[{'start':0,'count':24320,'center':[0,0,0],'radius':1}]}
    saved={'generator':'meowdoku-marble-object-v1','materials':{'index':{'glass':0}},
           'design':{'base-shape':'marble','coverage':0,'band-count':0,'bubble-count':0,
                     'shell':'glass','analytic_spheres':regions}}
    return saved,vertices,np.zeros(len(vertices),np.int32),np.zeros((1,16),np.float32)


def test_declared_uniform_sphere_admitted_without_mutating_mechanical_mesh(sphere):
    saved,v,ids,pbr=sphere;before=v.copy()
    result=saved_analytic_spheres(saved,v,ids,pbr,{'sphere_coverage':'exact'})
    assert result==saved['design']['analytic_spheres'] and result is not saved['design']['analytic_spheres']
    np.testing.assert_array_equal(v,before)


@pytest.mark.parametrize('key,value',[('coverage',.1),('band-count',1),('base-shape','dice')])
def test_unsupported_design_rejected_before_geometry_processing(sphere,key,value):
    saved,v,ids,pbr=sphere;saved['design'][key]=value
    with pytest.raises(ValueError,match='uncoated spherical marble'):
        saved_analytic_spheres(saved,v,ids,pbr,{'sphere_coverage':'exact'})


def test_legacy_mesh_does_not_require_or_infer_analytic_metadata(sphere):
    saved,v,ids,pbr=sphere;saved['design'].pop('analytic_spheres')
    assert saved_analytic_spheres(saved,v,ids,pbr,{}) is None
    with pytest.raises(ValueError,match='Save this design again'):
        saved_analytic_spheres(saved,v,ids,pbr,{'sphere_coverage':'exact'})


def test_bad_saved_descriptor_and_emission_fail_closed(sphere):
    saved,v,ids,pbr=sphere
    saved['design']['analytic_spheres']['spheres'][0]['radius']=.9
    with pytest.raises(ValueError):saved_analytic_spheres(saved,v,ids,pbr,{'sphere_coverage':'exact'})
    saved['design']['analytic_spheres']['spheres'][0]['radius']=1;pbr[0,8]=1
    with pytest.raises(ValueError,match='nonemissive'):
        saved_analytic_spheres(saved,v,ids,pbr,{'sphere_coverage':'exact'})


def test_budget_lower_bound_excludes_only_declared_exact_shell(sphere):
    saved,v,ids,pbr=sphere
    config={'triangle_budget':1000,'scale_m':.01,'object_center_m':[0,0,.18]}
    with pytest.raises(ValueError,match='exposure budget is 1000'):preflight_triangle_budget(v,config)
    assert preflight_triangle_budget(v,config,saved['design']['analytic_spheres'])==0


def test_region_bubble_exact_spheres_survive_full_decode(sphere, tmp_path):
    from tests.test_meowdoku_marble_photo import _saved_object, _wire, objects, photos
    _, outer, _, _ = sphere
    vertices = np.concatenate((outer * .1, outer))
    ids = np.zeros(len(vertices), np.uint32)
    normals = vertices / np.linalg.norm(vertices, axis=2, keepdims=True)
    saved = _saved_object(vertices, normals, ids)
    saved['design'].update(shell='glass', **{'bubble-count': 1})
    n = len(outer)
    saved['design']['region_media'] = {'version': 1, 'regions': [
        {'start': n, 'count': n, 'mode': 'host', 'material': 0},
        {'start': 0, 'count': n, 'mode': 'air_bubble', 'material': -1}]}
    saved['design']['optical_media'] = {'version': 1, 'materials': [
        {'material': 0, 'wavelengths_nm': [380, 780], 'transmittance': [.99, .99],
         'reference_thickness_mm': 1, 'concentration': 1}]}
    saved['design']['analytic_spheres'] = {'version': 1, 'spheres': [
        {'start': 0, 'count': n, 'center': [0, 0, 0], 'radius': .1},
        {'start': n, 'count': n, 'center': [0, 0, 0], 'radius': 1}]}
    store = objects.Store(tmp_path / 'region-spheres')
    digest = store.put(saved)['digest']
    config = photos.decode_upload(_wire(digest, vertices, normals, ids, sphere_coverage='exact'), store)[3]
    assert config['boundary_transport'] == 'studio-region-media-v1'
    assert config['analytic_spheres'] == saved['design']['analytic_spheres']
    assert 'boundary_media' not in config
    live_config = photos.decode_upload(_wire(digest,vertices,normals,ids,transport='fixed:3',
        live={'session_id':'a'*32},sphere_coverage='exact'),store)[3]
    assert live_config['region_media'] == config['region_media']
    assert live_config['optical_media'] == config['optical_media']
    assert live_config['analytic_spheres'] == config['analytic_spheres']
    # A matching mesh span is not enough: the region must really own air.
    saved['design']['region_media']['regions'][1].update(mode='injection_dye', material=0)
    with pytest.raises(ValueError, match='explicit volume region'):
        saved_analytic_spheres(saved, vertices, ids, np.asarray(saved['materials']['tables']['pbr']['data']).reshape(-1,16), {'sphere_coverage':'exact'})


def test_saved_fit_is_resolved_for_its_exact_sphere_photo_and_live(sphere, tmp_path):
    from examples.meowdoku import marble_objects as objects, marble_photo as photos
    _, vertices, _, _ = sphere
    ids = np.zeros(len(vertices), np.uint32)
    normals = vertices / np.linalg.norm(vertices, axis=2, keepdims=True)
    packed = np.empty(len(ids), dtype=[('positions','<f4',(9,)),
        ('normals','<f4',(9,)),('id','<u4')])
    packed['positions'] = vertices.reshape(-1, 9)
    packed['normals'] = normals.reshape(-1, 9)
    packed['id'] = ids
    pbr = np.zeros((1, 16), np.float32)
    pbr[0, :3] = .9
    pbr[0, 5:7] = [1., 1.5]
    tables = {name:{'stride':16,'data':pbr.ravel().tolist()}
              for name in ('pbr','phong','enamel','texstack')}
    saved = {'v':1,'name':'Calibration sphere','generator':'meowdoku-marble-object-v1',
        'design':{'base-shape':'marble','kind':'cat_eye','seed':5,
            'coverage':0,'band-count':0,'bubble-count':0,'shell':'glass',
            'analytic_spheres':sphere[0]['design']['analytic_spheres']},
        'materials':{'index':{'glass':0,'eye':0},
            'extra':{'coated':0,'paintA':0,'paintB':0},'tables':tables},
        'physical':{'radius-mm':25},'derived':{'massKg':.02},
        'geometry_sha256':hashlib.sha256(packed.tobytes()).hexdigest()}
    store = objects.Store(tmp_path / 'objects')
    digest = store.put(saved)['digest']
    record = {'schema':'studio-clear-sphere-index-v1', 'object_digest':digest,
              'sphere_radius_m':.025, 'boundary_radius_m':.026,
              'frequency_hz':[4.6e14, 6.6e14], 'n_real':[1.48, 1.52],
              'measurements':32, 'holdout':{'measurements':8,'index_rms':0.,
                  'exit_point_rms_m':0.,'exit_angle_rms_rad':0.},
              'source_runs':[{'run':'native-scan','manifest_sha256':'b'*64,
                              'gimbal_pose':{'yaw_deg':0}}]}
    raw = json.dumps(record).encode()
    model_id = 'clear-sphere-' + hashlib.sha256(raw).hexdigest()
    root = tmp_path / 'optical'
    model_path = root / digest / 'models' / (model_id + '.json')
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(raw)
    def wire(**options):
        data = {'object_digest':digest,'exposure_seconds':30,
            'transport':'fixed:3','sphere_coverage':'exact',
            'optical_model_id':model_id,**options}
        if data['optical_model_id'] is None:
            del data['optical_model_id']
        config = json.dumps(data).encode()
        return (b'MRP1'+struct.pack('<III',len(config),len(ids),0)+config+
                vertices.astype('<f4').tobytes()+normals.astype('<f4').tobytes()+
                ids.astype('<u4').tobytes())
    for options in ({}, {'live':{'session_id':'a'*32}}):
        config = photos.decode_upload(wire(**options), store, optical_model_root=root)[3]
        assert config['calibrated_sphere_index'] == record
        assert config['calibrated_model_id'] == model_id
    with pytest.raises(photos.PhotoError, match='saved exact-sphere object'):
        photos.decode_upload(wire(), store)
    with pytest.raises(photos.PhotoError, match='optical'):
        photos.decode_upload(wire(), store, optical_model_root=tmp_path / 'other-account')

    run = '1796630000000-' + 'a' * 32
    point_record = {'schema':'studio-boundary-point-kernel-v1',
                    'object_digest':digest,
                    'source_runs':[{'run':run,'manifest_sha256':'b'*64,
                                    'gimbal_pose':{'yaw_deg':0}}]}
    point_raw = json.dumps(point_record).encode()
    point_id = 'point-kernel-' + hashlib.sha256(point_raw).hexdigest()
    (model_path.parent / (point_id + '.json')).write_bytes(point_raw)
    fixture = {'vertices':[0.,0.,.2,.01,0.,.2,0.,.01,.2],
               'material_ids':[0], 'pbr':pbr.ravel().tolist()}
    point_options = {'optical_model_id':None, 'point_model_id':point_id,
                     'camera_estimator':'native-t5',
                     'surface_transport':'studio-pbr-mixture-v1',
                     'bounce_mode':'manual', 'fixtures':fixture,
                     'object_center_m':[0.,0.,.18],
                     'object_rotation':[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]}
    calibrated = photos.decode_upload(wire(**point_options), store,
                                      optical_model_root=root)[3]['calibrated_point_boundary']
    assert calibrated['model_id'] == point_id
    assert calibrated['record'] == point_record
    assert calibrated['run_folders'] == [str(root / digest / 'runs' / run)]
    assert calibrated['object_rotation'] == point_options['object_rotation']
    with pytest.raises(photos.PhotoError, match='native T5 camera'):
        photos.decode_upload(wire(**{**point_options, 'camera_estimator':None}),
                             store, optical_model_root=root)
