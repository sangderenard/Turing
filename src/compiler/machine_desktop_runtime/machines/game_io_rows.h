#pragma once
// The Joystick Reader and the Game I/O controller chip. Built in the machine target: neither can see the shell.
struct ITool;

namespace studio::machines {
inline constexpr char joystick_reader_tool[]="nodus.studio.joystick_reader";
inline constexpr char game_controller_tool[]="nodus.studio.game.controllers";
inline constexpr char joystick_schema[]="nodus.table-class.v1\nclass JoystickReader\nfield select int64 1\n";
ITool* make_joystick_reader();
ITool* make_game_controller();
}
