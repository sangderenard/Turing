"""Completed-frame capture controller; real browser encoding is checked separately."""
from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.parametrize('name',['meowdoku_phong_capture_check.mjs','meowdoku_phong_frame_encoder_check.mjs'])
def test_phong_capture_controller(name):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the browser capture controller')
    script = Path(__file__).with_name(name)
    subprocess.run([node, str(script)], check=True, timeout=30, cwd=script.parent.parent)


def test_phong_capture_runs_after_final_composite_and_is_exported():
    root = Path(__file__).resolve().parents[1]
    studio = (root / 'examples/meowdoku/web/marble_studio.js').read_text(encoding='utf8')
    assert studio.index('await phongCapture.frame(recordingSample)') > studio.index('studioDof.finish(dofCamera')
    assert 'phongCapture.fail(error)' in studio
    assert '"marble_phong_capture.js"' in (root / 'examples/meowdoku/web_export.py').read_text(encoding='utf8')
    export=(root / 'examples/meowdoku/web_export.py').read_text(encoding='utf8')
    for asset in ('marble_frame_encoder.js','mediabunny.js','MEDIABUNNY_LICENSE.txt'):
        assert f'"{asset}"' in export and (root / 'examples/meowdoku/web' / asset).is_file()
    html = (root / 'examples/meowdoku/web/marble_studio.html').read_text(encoding='utf8')
    for element in ['photo', 'start', 'stop', 'fps', 'status', 'png', 'video']:
        assert f'id="phong-capture-{element}"' in html
