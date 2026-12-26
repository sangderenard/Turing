# submit_all.sh [row ...]: submit the named rows (all when none is named) to the compiler, strictly one after another.
HERE=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)   # run from a Turing checkout
ONLY=" $* "
run() { case "$ONLY" in "  "|*" $1 "*) ;; *) return;; esac; echo "=== $1 $(date +%H:%M:%S)"; shift; python -u $HERE/submit_row.py "$@" 2>&1 | grep -E -A3 "^LOWERED|^EMITTED|^STOP|^WATCH|^STOPPED" | cut -c1-1500; }
run sheet_cycle C:/dev/Powershell/nodus/module_library/products/house/sheet-motion/2/module_library/source/tools/fab_chips.pyabi fab_kpath,pcb
run sheet_cutter_cycle C:/dev/Powershell/nodus/module_library/products/house/sheet-motion/1/module_library/source/tools/fab_chips.pyabi fab_kpath,pcb
run printer_cycle C:/dev/Powershell/nodus/module_library/products/house/sheet-motion/0/module_library/source/tools/fab_chips.pyabi fab_kpath,pcb
run three_phase_plant C:/dev/Powershell/nodus/module_library/source/tools/generator_engine_chip.pyabi engine_abi,engine_cycle_sim,engines,engine_state,pcb
run sampled_visibility C:/dev/Powershell/nodus/module_library/source/tools/_nodus_studio_sampled_visibility.pyabi material_db=C:/dev/Powershell/spectral-analyzer/material_db.py C:/dev/Powershell/spectral-analyzer
run fabricator_pickup_row C:/dev/Powershell/nodus/module_library/products/house/fabricator-server/module_library/source/tools/fab_chips.pyabi fab_kpath,pcb,server_os,workbench,house_stock,stock
run speaktome_bridge C:/dev/Powershell/nodus/module_library/products/house/speaktome-bridge/module_library/source/tools/speaktome_bridge.pyabi speaktome_mcp.rest=C:/dev/Powershell/speaktome/speaktome_mcp/rest.py,speaktome_mcp.server=C:/dev/Powershell/speaktome/speaktome_mcp/server.py C:/dev/Powershell/speaktome
run dt_policy C:/dev/Powershell/nodus/module_library/source/tools/_nodus_dt_policy.pyabi
run print_packet "C:/dev/Powershell/nodus/module_library/products/house/printer-wifi/paper/module_library/chip.office-laser.laser.pyrow/source/tools/office_printer.pyabi" pcb
run slime_stage C:/dev/Powershell/nodus/module_library/source/tools/_nodus_slime_stage.pyabi
run freight_lift C:/dev/Powershell/nodus/module_library/products/house/freight-lift/module_library/source/tools/freight_lift_control.pyabi actuators,bench,freight_access,machines
echo SUBMITDONE
