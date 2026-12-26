"""Exercise a packaged camera exposure on a disposable native Nodus canvas."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodus', type=Path, required=True)
    parser.add_argument('--headless-lib', type=Path, required=True)
    parser.add_argument('--spectral', type=Path, required=True)
    parser.add_argument('--native-module-dir', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--camera', required=True)
    parser.add_argument('--resolution', type=int, default=32)
    parser.add_argument('--detents', type=int, nargs=4)
    parser.add_argument('--subject')
    parser.add_argument('--full-lamps', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sensor-output', type=Path, help='also keep the native linear sensor channels as NPY')
    args = parser.parse_args()
    sys.path[:0] = [str(path.resolve()) for path in (args.nodus, args.native_module_dir, args.spectral)]
    os.environ['NODUS_HOUSE_CAMERA_PACKAGE'] = str(args.package.resolve(strict=True))
    from nodus_graph import (ExecutionContract, FifoConfig, Graph, Input, Output, PluginTool,
                             pack_tensor_handle, unpack_tensor_handle)

    if os.name == 'nt':
        dll_directory = os.add_dll_directory(str(args.headless_lib.resolve().parent))
    try:
        with ExitStack() as stack:
            scratch = stack.enter_context(tempfile.TemporaryDirectory())
            graph = stack.enter_context(Graph(lib_path=str(args.headless_lib.resolve())))
            descriptor = Path(scratch) / 'house-camera.pyrow'
            source = Path(__file__).resolve().parents[1] / 'examples/meowdoku/house_camera_exposure.py'
            descriptor.write_text('\n'.join((
                'NODUSPYROW 2', 'MODE INTERPRETED', 'TOOL_ID "nodus.studio.camera.exposure"',
                'TOOL_NAME "Studio camera exposure"', f'SOURCE "{source.as_posix()}"',
                'MODULE "_nodus_house_camera_exposure"', 'CALLABLE "camera_tick"',
                'INPUT "command" bytes', 'OUTPUT "receipt" bytes', '',
            )), encoding='utf-8')
            tool, _ = graph.deploy_python_row(descriptor, target='cpython', nodus_root=args.nodus.resolve(),
                                               module_library_root=Path(scratch) / 'module_library')
            stack.callback(graph.unload_plugin, tool)
            stack.callback(graph.close)
            module = graph.add_module(args.camera)
            module.set_rows(Input(1), PluginTool(tool, 1, contract=ExecutionContract.ABSTRACT_TENSOR_POINTER), Output(1))
            fifo = FifoConfig(token_bytes=8, slots=2, top_k=0, type_id=graph.abstract_tensor_type_id, dtype=7)
            graph.bind_input('shutter', module.input(0), fifo=fifo)
            graph.bind_output('photo', module.output(0), fifo=fifo)

            def send(command):
                message = json.dumps(dict(ticket=1, **command)).encode()
                arg = graph.create_tensor(7, (len(message),), message)
                graph.push_bytes('shutter', pack_tensor_handle(arg))
                # The harness owns this disposable canvas clock. The row never steps a graph.
                graph.step(.001)
                token = graph.pull_bytes('photo', 8)
                if token is None:
                    raise AssertionError('Exposure row did not publish a receipt')
                result = unpack_tensor_handle(token)
                try:
                    reply = graph.read_tensor(result)
                finally:
                    graph.destroy_tensor(result)
                size, = struct.unpack_from('<I', reply)
                receipt = json.loads(reply[4:4+size])
                assert receipt['ticket'] == 1
                return receipt, reply[4+size:]

            receipt, _ = send(dict(action='capture', camera=args.camera, resolution=args.resolution,
                                   detents=args.detents, subject=args.subject, full_lamps=args.full_lamps,
                                   retain_sensor=args.sensor_output is not None))
            for tick in range(20000):
                assert receipt['state'] == 'tracing', receipt
                stages = receipt['eligible']
                receipt, png = send(dict(action='tick', stage=stages[tick % len(stages)]))
                if receipt['state'] == 'ready':
                    assert png.startswith(b'\x89PNG\r\n\x1a\n') and receipt['lit_pixels'] > 0
                    wrong_camera, _ = send(dict(action='capture', camera='another-camera', resolution=32))
                    assert wrong_camera['state'] == 'refused' and wrong_camera['camera'] == args.camera
                    if args.sensor_output is not None:
                        import numpy as np
                        png_size = receipt['png_bytes']
                        raw = np.frombuffer(png[png_size:], dtype='<f4').reshape(receipt['sensor_shape'])
                        if not np.isfinite(raw).all() or raw.max() <= 0:
                            raise AssertionError('The native sensor capture is empty or invalid')
                        np.save(args.sensor_output, raw, allow_pickle=False)
                        png = png[:png_size]
                    args.output.write_bytes(png)
                    print(json.dumps(receipt))
                    break
            else:
                raise AssertionError('The camera did not finish its exposure')
    finally:
        if os.name == 'nt':
            dll_directory.close()


if __name__ == '__main__':
    main()
