// Built-in version of the measured three-laser Studio light table.
// The original authoring fixture is engine_toy/artifacts/light-table-native-worker-gate/canonical-lighting-three-lasers.json.
// The added bench supply powers its three MachineSim channels; atmosphere controls make the beam visible.
export const THREE_LASER_LIGHT_TABLE = {
  "version": 1,
  "controls": {
    "key-shape": "snoot",
    "light-x": -180,
    "light-y": 220,
    "light-z": 220,
    "key-filter-left": "#ffffff",
    "key-filter-right": "#ffffff",
    "light-strength-left": 0,
    "light-strength-right": 0,
    "light-bg-strength": 0,
    "background-filter": "#ffffff",
    "light-kicker-left-strength": 0,
    "kicker-left-filter": "#ffffff",
    "light-kicker-right-strength": 0,
    "kicker-right-filter": "#ffffff",
    "light-fill-upper-strength": 0,
    "fill-upper-filter": "#ffffff",
    "light-fill-lower-strength": 0,
    "fill-lower-filter": "#ffffff",
    "floor-pattern": "solid",
    "floor-material-a": "white_plaster",
    "floor-material-b": "white_plaster",
    "light-table-left-strength": 0,
    "table-left-filter": "#ffffff",
    "light-table-right-strength": 0,
    "table-right-filter": "#ffffff",
    "light-under-strength": 0,
    "under-filter": "#ffffff",
    "wall-pattern": "solid",
    "wall-material-a": "white_plaster",
    "wall-material-b": "white_plaster",
    "ceiling-pattern": "solid",
    "ceiling-material-a": "white_plaster",
    "ceiling-material-b": "white_plaster",
    "backdrop-layers": 0,
    "backdrop-material": "stone_onyx",
    "backdrop-sweep": false,
    "checker": true,
    "window-glass": false,
    "room-scale": 6,
    "stage-programmer-enabled": true,
    "laser-haze": 25,
    "atmosphere-extinction": 0.4,
    "atmosphere-albedo": 80,
    "atmosphere-g": 20
  },
  "poses": {
    "version": 1,
    "poses": [
      {
        "id": "key-left",
        "pos": [
          -10.121707368689751,
          2.2,
          21.706071499527766
        ],
        "yaw": 25,
        "pitch": -5.248349256500561,
        "aimAtSubject": true
      },
      {
        "id": "key-right",
        "pos": [
          10.121707368689751,
          2.2,
          21.706071499527766
        ],
        "yaw": -25,
        "pitch": -5.248349256500561,
        "aimAtSubject": true
      },
      {
        "id": "background",
        "pos": [
          0,
          -4.449013159341953,
          -17.347821378419123
        ],
        "yaw": 0,
        "pitch": 28.810793742973065,
        "aimAtSubject": false
      },
      {
        "id": "kicker-left",
        "pos": [
          -13.116830791010456,
          -0.7800000000000002,
          -13.116830791010457
        ],
        "yaw": 135,
        "pitch": 2.407784207180302,
        "aimAtSubject": true
      },
      {
        "id": "kicker-right",
        "pos": [
          13.116830791010456,
          -0.7800000000000002,
          -13.116830791010457
        ],
        "yaw": -135,
        "pitch": 2.407784207180302,
        "aimAtSubject": true
      },
      {
        "id": "fill-lower",
        "pos": [
          0,
          -3.309698411464744,
          21.019651327914833
        ],
        "yaw": 0,
        "pitch": 8.948173635512457,
        "aimAtSubject": true
      },
      {
        "id": "fill-upper",
        "pos": [
          0,
          5.2,
          0.3
        ],
        "yaw": 0,
        "pitch": -86.69813432556505,
        "aimAtSubject": true
      },
      {
        "id": "table-left",
        "pos": [
          -1.85,
          -0.72,
          0.1
        ],
        "yaw": 86.90594194108289,
        "pitch": 21.23721443680523,
        "aimAtSubject": true
      },
      {
        "id": "table-right",
        "pos": [
          1.85,
          -0.72,
          0.1
        ],
        "yaw": -86.90594194108289,
        "pitch": 21.23721443680523,
        "aimAtSubject": true
      },
      {
        "id": "underlight",
        "pos": [
          0,
          -1.6,
          0
        ],
        "yaw": 180,
        "pitch": 90,
        "aimAtSubject": false
      }
    ]
  },
  "backdrops": [
    {
      "material": "",
      "width": 8,
      "height": 8
    },
    {
      "material": "",
      "width": 7.56,
      "height": 7.56
    },
    {
      "material": "",
      "width": 7.12,
      "height": 7.12
    },
    {
      "material": "",
      "width": 6.68,
      "height": 6.68
    },
    {
      "material": "",
      "width": 6.24,
      "height": 6.24
    },
    {
      "material": "",
      "width": 5.8,
      "height": 5.8
    }
  ],
  "fixtureSizes": {
    "version": 1,
    "lights": [
      {
        "id": "key-left",
        "width": 2,
        "height": 2
      },
      {
        "id": "key-right",
        "width": 2,
        "height": 2
      },
      {
        "id": "background",
        "width": 1
      },
      {
        "id": "kicker-left",
        "width": 1,
        "snoot": true,
        "snootLength": 0.44000000000000006
      },
      {
        "id": "kicker-right",
        "width": 1,
        "snoot": true,
        "snootLength": 0.44000000000000006
      },
      {
        "id": "fill-lower",
        "width": 6.666666666666667,
        "height": 3.3333333333333335
      },
      {
        "id": "fill-upper",
        "width": 13.333333333333334,
        "height": 13.333333333333334
      },
      {
        "id": "table-left",
        "width": 1
      },
      {
        "id": "table-right",
        "width": 1
      },
      {
        "id": "underlight",
        "width": 2,
        "height": 2,
        "grid": true,
        "gridCellsX": 6,
        "gridCellsY": 8,
        "gridDepth": 0.2,
        "gridThickness": 0.025
      }
    ]
  },
  "lightTools": {
    "version": 1,
    "attachments": [
      {
        "id": "background-snoot",
        "lightId": "background",
        "kind": "snoot",
        "enabled": true,
        "offset": 0,
        "settings": {
          "length": 1.2,
          "mountRatio": 1.25,
          "mountAperture": 0.75,
          "exitAperture": 0.75
        }
      },
      {
        "id": "kicker-left-snoot",
        "lightId": "kicker-left",
        "kind": "snoot",
        "enabled": true,
        "offset": 0,
        "settings": {
          "length": 0.44000000000000006,
          "mountRatio": 1.1,
          "mountAperture": 0,
          "exitAperture": 0.44000000000000006
        }
      },
      {
        "id": "kicker-right-snoot",
        "lightId": "kicker-right",
        "kind": "snoot",
        "enabled": true,
        "offset": 0,
        "settings": {
          "length": 0.44000000000000006,
          "mountRatio": 1.1,
          "mountAperture": 0,
          "exitAperture": 0.44000000000000006
        }
      },
      {
        "id": "table-left-snoot",
        "lightId": "table-left",
        "kind": "snoot",
        "enabled": true,
        "offset": 0,
        "settings": {
          "length": 0.36,
          "mountRatio": 1.25,
          "mountAperture": 0.225,
          "exitAperture": 0.225
        }
      },
      {
        "id": "table-right-snoot",
        "lightId": "table-right",
        "kind": "snoot",
        "enabled": true,
        "offset": 0,
        "settings": {
          "length": 0.36,
          "mountRatio": 1.25,
          "mountAperture": 0.225,
          "exitAperture": 0.225
        }
      },
      {
        "id": "underlight-grid",
        "lightId": "underlight",
        "kind": "grid",
        "enabled": true,
        "offset": 0,
        "settings": {
          "cellsX": 6,
          "cellsY": 8,
          "depth": 0.2,
          "thickness": 0.025,
          "interiorMaterial": "polished_silver",
          "outerMaterial": "housing"
        }
      },
      {
        "id": "fill-upper-grid",
        "lightId": "fill-upper",
        "kind": "grid",
        "enabled": true,
        "offset": 0,
        "settings": {
          "cellsX": 8,
          "cellsY": 8,
          "depth": 1,
          "thickness": 0.025,
          "interiorMaterial": "polished_silver",
          "outerMaterial": "housing"
        }
      }
    ]
  },
  "sceneEngines": {
    "version": 1,
    "stage": "legacy",
    "room": "legacy"
  },
  "materialEdits": {
    "version": 1,
    "materials": []
  },
  "lightStands": {
    "version": 1,
    "enabled": true,
    "material": "black_matte_paint",
    "upperSupport": "ceiling",
    "wideSupports": true,
    "backdropSupport": true
  },
  "shopLights": {
    "version": 1,
    "backingMaterial": "metal_silver",
    "topMaterial": "black_matte_paint",
    "fixtures": [
      {
        "emitterProfile": "fluorescent_cool_white",
        "id": "shop-long",
        "model": "8ft-2tube",
        "enabled": true,
        "source": "tubes",
        "x": -6,
        "z": 0,
        "yaw": 0,
        "ceilingDropFeet": 0.5,
        "sourceLevel": 1,
        "dimmer": 0.5,
        "filter": [
          1,
          1,
          1
        ],
        "exposureMode": "off"
      },
      {
        "emitterProfile": "fluorescent_cool_white",
        "id": "shop-wide",
        "model": "4ft-4tube",
        "enabled": true,
        "source": "tubes",
        "x": 6,
        "z": 0,
        "yaw": 0,
        "ceilingDropFeet": 0.5,
        "sourceLevel": 1,
        "dimmer": 0.5,
        "filter": [
          1,
          1,
          1
        ],
        "exposureMode": "off"
      }
    ]
  },
  "table": {
    "version": 1,
    "enabled": true,
    "material": "marble_milk_glass",
    "width": 8,
    "length": 4,
    "height": 4,
    "skirt": {
      "enabled": true,
      "material": "black_felt"
    }
  },
  "scale": {
    "version": 1,
    "mode": "fixed",
    "unitMm": 304.8
  },
  "gobos": {
    "version": 1,
    "gobos": []
  },
  "strengths": {
    "version": 1,
    "lights": [
      {
        "id": "key-left",
        "exposure": null
      },
      {
        "id": "key-right",
        "exposure": null
      },
      {
        "id": "background",
        "exposure": null
      },
      {
        "id": "kicker-left",
        "exposure": null
      },
      {
        "id": "kicker-right",
        "exposure": null
      },
      {
        "id": "fill-lower",
        "exposure": null
      },
      {
        "id": "fill-upper",
        "exposure": null
      },
      {
        "id": "table-left",
        "exposure": null
      },
      {
        "id": "table-right",
        "exposure": null
      },
      {
        "id": "underlight",
        "exposure": null
      }
    ]
  },
  "surfaces": {
    "version": 1,
    "concentric": false,
    "inverted": false,
    "shape": "ellipse",
    "surfaceBackup": null,
    "backdropBackup": null
  },
  "materialGlow": 0,
  "opticsStation": {
    "version": 1,
    "bench": true,
    "parts": [
      {
        "id": "bench-supply",
        "part": "bench-supply",
        "enabled": true,
        "support": "bench",
        "mount": null,
        "x": -0.5,
        "z": 0.3,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "violet-post",
        "part": "post-mount",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0.10227128118813608,
        "z": -0.7874015748031495,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "violet",
        "part": "laser-module/laser_405nm_violet",
        "enabled": true,
        "support": "part",
        "mount": "violet-post",
        "x": 0,
        "z": 0,
        "yaw": -9.7,
        "level": 1
      },
      {
        "id": "green-post",
        "part": "post-mount",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0.03361672678013545,
        "z": -0.6561679790026247,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "green",
        "part": "laser-module/laser_532nm_green",
        "enabled": true,
        "support": "part",
        "mount": "green-post",
        "x": 0,
        "z": 0,
        "yaw": -4.35,
        "level": 1
      },
      {
        "id": "red-post",
        "part": "post-mount",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0.0021457327750339754,
        "z": -0.5249343832020997,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "red",
        "part": "laser-module/laser_633nm_HeNe",
        "enabled": true,
        "support": "part",
        "mount": "red-post",
        "x": 0,
        "z": 0,
        "yaw": -0.9,
        "level": 1
      },
      {
        "id": "prism-block",
        "part": "optical-block/prism-at-laser-axis",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0,
        "z": -0.13123359580052493,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "prism",
        "part": "equilateral-prism",
        "enabled": true,
        "support": "part",
        "mount": "prism-block",
        "x": 0,
        "z": 0,
        "yaw": -123.5,
        "level": 1
      },
      {
        "id": "lens-post",
        "part": "post-mount/housing-at-laser-axis",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0.42650918635170604,
        "z": 0.22965879265091865,
        "yaw": 0,
        "level": 1
      },
      {
        "id": "lens",
        "part": "optical-housing/plano-convex-f100",
        "enabled": true,
        "support": "part",
        "mount": "lens-post",
        "x": 0,
        "z": 0,
        "yaw": 50,
        "level": 1
      },
      {
        "id": "screen",
        "part": "gobo-screen",
        "enabled": true,
        "support": "table",
        "mount": null,
        "x": 0.6791338582677164,
        "z": 0.43963254593175854,
        "yaw": 0,
        "level": 1
      }
    ]
  }
};
