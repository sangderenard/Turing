"""The House shutter's autofocus against Marble Studio's own marble_autofocus.js."""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.meowdoku import house_autofocus as house

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = [
    (dict(focus_distance_m=.1, aperture_radius_m=.002, fov_degrees=50.), 1080, 1., .001),
    (dict(focus_distance_m=2.7, aperture_radius_m=.0042857, fov_degrees=53.), 288, 16 / 9, .45),
    (dict(focus_distance_m=1., aperture_radius_m=.01, fov_degrees=20., lens_tilt=[.1, .2], tilt_shift=[.1, -.1]), 720, 1.5, .2),
]
DEPTHS = [.8, 1.1, 1.1, 2.4, 2.5, 2.6, 6., 7., 7.5]


@pytest.mark.skipif(shutil.which('node') is None, reason='the website module needs Node')
def test_the_laws_are_the_websites(tmp_path):
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, (45, 80, 4), dtype=np.uint8)
    script = '''
import {readFileSync} from 'node:fs';
import {autofocusSamples,autofocusCandidates,autofocusCoverage,autofocusContrast} from './examples/meowdoku/web/marble_autofocus.js';
const input=JSON.parse(readFileSync(process.argv[1])),samples=autofocusSamples();
console.log(JSON.stringify({samples,contrast:autofocusContrast({data:input.image,width:80,height:45}),
 runs:input.cameras.map(([camera,height,aspect,min])=>{const s=samples.map((x,i)=>({...x,depth:input.depths[i]}));
  return {candidates:autofocusCandidates(s,camera,{height,aspect,min}),at:[.5,1,3].map(f=>autofocusCoverage(s,camera,f,height,aspect))};})}));
'''
    (tmp_path / 'input.json').write_text(
        json.dumps(dict(image=image.ravel().tolist(), cameras=CAMERAS, depths=DEPTHS)), encoding='utf-8')
    web = json.loads(subprocess.run(
        ['node', '--experimental-default-type=module', '--input-type=module', '-e', script,
         str(tmp_path / 'input.json')],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    samples = house.autofocus_samples()
    for ours, theirs in zip(samples, web['samples'], strict=True):
        assert ours == pytest.approx(theirs)
    assert house.autofocus_contrast(image) == pytest.approx(web['contrast'], rel=1e-12)
    samples = [dict(s, depth=d) for s, d in zip(samples, DEPTHS)]
    for (camera, height, aspect, nearest), run in zip(CAMERAS, web['runs'], strict=True):
        found = house.autofocus_candidates(samples, camera, height=height, aspect=aspect, nearest=nearest)
        assert [c['focus'] for c in found] == pytest.approx([c['focus'] for c in run['candidates']], rel=1e-12)
        assert [c['coverage'] for c in found] == pytest.approx([c['coverage'] for c in run['candidates']], rel=1e-12)
        assert [house.autofocus_coverage(samples, camera, f, height, aspect) for f in (.5, 1, 3)] == pytest.approx(run['at'])


def test_contrast_chooses_and_refines_within_the_sharpest_coverage():
    camera, height, aspect, nearest = CAMERAS[1]
    samples = [dict(s, depth=d) for s, d in zip(house.autofocus_samples(), DEPTHS)]
    ask = dict(height=height, aspect=aspect, nearest=nearest)
    allowed = house.autofocus_candidates(samples, camera, **ask)
    asked = []

    def contrasts(distances):
        asked.append(len(distances))
        return [1 / (1 + abs(1 / f - 1 / 1.9)) for f in distances]

    best = house.search(samples, camera, contrasts=contrasts, **ask)
    assert best['coverage'] == pytest.approx(max(c['coverage'] for c in allowed))
    assert len(asked) <= 3 and best['frames'] == sum(asked)
    assert abs(1 / best['focus'] - 1 / 1.9) <= min(abs(1 / c['focus'] - 1 / 1.9) for c in allowed)
    assert house.search(samples, camera, contrasts=lambda d: [0.] * len(d), **ask) is None
