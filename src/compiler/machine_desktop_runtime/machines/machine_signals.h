#pragma once
// The signal formats that travel on the house's wires: what a machine's pin carries. Machines and the shell's
// canvas ports both speak these; nothing here holds state or reaches any object.
#include <array>
#include <cstdint>

namespace studio::signals {
// A player control frame: forward, strafe, look x/y in mouse counts, look x/y in radians, action flags, present.
using PlayerControl = std::array<double,8>;
// What the window's main thread hands the Game I/O: mouse motion x/y and whether the game holds the cursor.
using MouseHand = std::array<double,3>;
// Action flags; sprint and jump as Walk / Collide's walk reads them, crouch and bend as its posture codes.
inline constexpr int64_t player_sprint=1, player_jump=2, player_crouch=4, player_bend=8;

// Two control frames on one input become one: the newest stick position, look summed, flags combined.
inline PlayerControl merge_control(PlayerControl into, const PlayerControl& next) {
    into[0]=next[0];
    into[1]=next[1];
    for (int i=2;i<6;++i) into[i]+=next[i];
    into[6]=double(int64_t(into[6])|int64_t(next[6]));
    into[7]=1.;
    return into;
}
}
