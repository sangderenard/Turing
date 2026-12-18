#pragma once
// The Antenna Driver's receiver and transmitter, the Joystick Reader and the Game I/O controller chip. Built in the machine target: none can
// see the shell, and none reads SDL. Each reads only its pins and its own table.
struct ITool;

namespace studio::machines {
inline constexpr char sdl_input_tool[]="nodus.studio.sdl.input";
inline constexpr char sdl_transmitter_tool[]="nodus.studio.sdl.transmitter";
inline constexpr char joystick_reader_tool[]="nodus.studio.joystick_reader";
inline constexpr char game_controller_tool[]="nodus.studio.game.controllers";
inline constexpr char joystick_schema[]="nodus.table-class.v1\nclass JoystickReader\nfield select int64 1\n";
ITool* make_sdl_input();
// The transmitter carries one video wire through, newest frame first; frame_bytes is the wire's frame size.
ITool* make_sdl_transmitter(unsigned frame_bytes);
// Joystick Reader pins: 0/1 pads in (PadState), 2 control out (PlayerControl), 3 positions to the Phong board
// (PAD SELECT: the panel-position signal, record_out.h).
ITool* make_joystick_reader();
ITool* make_game_controller();
}
