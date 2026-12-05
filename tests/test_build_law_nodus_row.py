"""A state output may share its physical law buffer with a signal output."""

from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_law_nodus_row import build  # noqa: E402
import src.compiler.native_package as native_package  # noqa: E402


def test_repeated_signal_and_state_value_uses_one_output_feed(tmp_path, monkeypatch):
    dll = tmp_path / "law.dll"
    dll.write_bytes(b"placeholder")
    piece = SimpleNamespace(
        argument_names=("u", "z"), argument_ids=(0, 1),
        output_names=("lowpass", "z_next", "highpass"),
        output_ids={"lowpass": 2, "z_next": 2, "highpass": 3},
        constant_outputs={},
        artifact=SimpleNamespace(buffer_order=(0, 1, 2, 3),
            buffer_shapes=((1,),) * 4, buffer_dtypes=("double",) * 4,
            extent_order=(), library_path=dll, name="law__law"),
    )
    monkeypatch.setattr(native_package, "pieces_from_equations",
                        lambda *_args, **_kwargs: {"law": piece})
    receipt = build("law", (), {"z": "z_next"}, ("u",), {"z": 0.0}, tmp_path / "row")
    manifest = Path(receipt["manifest"]).read_text(encoding="utf-8").splitlines()
    assert receipt["outputs"] == ["lowpass", "highpass"]
    assert receipt["output_aliases"] == {"z_next": "lowpass"}
    assert "output 2 2 lowpass sample" in manifest
    assert "output 3 3 highpass sample" in manifest
    assert "state 2 1" in manifest
    assert not any(line.startswith("output ") and "z_next" in line for line in manifest)
