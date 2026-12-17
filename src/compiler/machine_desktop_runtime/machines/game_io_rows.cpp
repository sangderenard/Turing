// The Joystick Reader and the Game I/O controller chip. Machine code: compiled with STUDIO_MACHINE_ROW, so no
// shell header opens here. Each reads its pins, its own table and the system calls it is a driver for.
#include "game_io_rows.h"
#include "machine_signals.h"

#include "tool_api.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace studio::machines {
namespace {
constexpr double stick_dead_zone=.12, stick_look_rate=2.4;   // look rate in radians a second at full stick

// The Joystick Reader's chip: reads the connected gamepads itself (SDL's gamepad calls are safe from any thread);
// its PAD selector picks which one it passes on. Pad 1 is the first connected, pad 2 the second.
class JoystickReaderTool final : public ITool {
public:
    ~JoystickReaderTool() override { close(); }
    const char* id_cstr() const noexcept override { return joystick_reader_tool; }
    const char* name_cstr() const noexcept override { return "Joystick Reader"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override { close(); }
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 1; }
    ToolRowPort row_port(int32_t) const override {
        return {ToolPortKind::Return,1.f,.5f,"control",sizeof(signals::PlayerControl)};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded=true;
        if (!context.row_ports || !context.object) return;
        const auto& object=*context.object;
        uint64_t count{};
        const char* storage{};
        const auto* select=static_cast<const int64_t*>(object.field(object.host,"select",&count,&storage));
        open();
        const auto slot=select?*select:0;
        auto* pad=slot==1||slot==2?pads_[std::size_t(slot-1)]:nullptr;
        const bool south=pad && SDL_GetGamepadButton(pad,SDL_GAMEPAD_BUTTON_SOUTH);
        const bool jump=south && !south_;
        south_=south;
        if (!pad) return;
        const auto axis=[pad](SDL_GamepadAxis index) {
            const double value=SDL_GetGamepadAxis(pad,index)/32768.;
            return std::abs(value)<stick_dead_zone?0.:value;
        };
        const double turn=std::max(context.dt,0.)*stick_look_rate;
        const auto flags=(SDL_GetGamepadButton(pad,SDL_GAMEPAD_BUTTON_LEFT_STICK)?signals::player_sprint:0)|
                         (jump?signals::player_jump:0);
        const signals::PlayerControl control{-axis(SDL_GAMEPAD_AXIS_LEFTY),axis(SDL_GAMEPAD_AXIS_LEFTX),0.,0.,
                                    axis(SDL_GAMEPAD_AXIS_RIGHTX)*turn,axis(SDL_GAMEPAD_AXIS_RIGHTY)*turn,
                                    double(flags),1.};
        const auto& ports=*context.row_ports;
        if (ports.can_publish(ports.host,0,1)) ports.publish(ports.host,0,&control,sizeof(control));
    }
private:
    void open() {
        int count=0;
        SDL_JoystickID* ids=SDL_GetGamepads(&count);
        for (int i=0;i<2;++i) {
            const SDL_JoystickID wanted=ids && i<count?ids[i]:0;
            auto*& pad=pads_[std::size_t(i)];
            if (pad && SDL_GetGamepadID(pad)==wanted) continue;
            if (pad) SDL_CloseGamepad(std::exchange(pad,nullptr));
            if (wanted) pad=SDL_OpenGamepad(wanted);
        }
        SDL_free(ids);
    }
    void close() { for (auto*& pad:pads_) if (pad) SDL_CloseGamepad(std::exchange(pad,nullptr)); }
    std::array<SDL_Gamepad*,2> pads_{};
    bool south_{};
};

// The Game I/O controller chip: input A is the keyboard, which the chip reads itself, with the mouse motion and
// play flag the window hands in; input B is the Joystick Reader. It adds them into one control frame a tick.
class GameControllerTool final : public ITool {
public:
    const char* id_cstr() const noexcept override { return game_controller_tool; }
    const char* name_cstr() const noexcept override { return "Game I/O controllers"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double,HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 3; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin==0) return {ToolPortKind::Argument,0.f,.3f,"input A",sizeof(signals::MouseHand)};
        if (pin==1) return {ToolPortKind::Argument,0.f,.7f,"input B",sizeof(signals::PlayerControl)};
        return {ToolPortKind::Return,1.f,.5f,"control",sizeof(signals::PlayerControl)};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded=true;
        if (!context.row_ports) return;
        const auto& ports=*context.row_ports;
        std::size_t used{};
        double dx{}, dy{};
        for (signals::MouseHand hand{}; ports.consume(ports.host,0,&hand,sizeof(hand),&used);) {
            if (used!=sizeof(hand)) throw std::runtime_error("Invalid Game I/O mouse input");
            dx+=hand[0];
            dy+=hand[1];
            play_=hand[2]!=0.;
        }
        signals::PlayerControl pad{};
        for (signals::PlayerControl frame{}; ports.consume(ports.host,1,&frame,sizeof(frame),&used);) {
            if (used!=sizeof(frame)) throw std::runtime_error("Invalid Joystick Reader input");
            pad=signals::merge_control(pad,frame);
        }
        const bool* keys=SDL_GetKeyboardState(nullptr);
        const auto key=[keys](SDL_Scancode code) { return keys && keys[code]?1.:0.; };
        const bool space=key(SDL_SCANCODE_SPACE)!=0.;
        const bool jump=space && !space_;
        space_=space;
        if (!play_) return;
        auto flags=int64_t(pad[6]);
        if (key(SDL_SCANCODE_LSHIFT) || key(SDL_SCANCODE_RSHIFT)) flags|=signals::player_sprint;
        if (jump) flags|=signals::player_jump;
        if (key(SDL_SCANCODE_LCTRL) || key(SDL_SCANCODE_RCTRL)) flags|=signals::player_crouch;
        else if (key(SDL_SCANCODE_C)) flags|=signals::player_bend;
        const signals::PlayerControl control{std::clamp(key(SDL_SCANCODE_W)-key(SDL_SCANCODE_S)+pad[0],-1.,1.),
                                    std::clamp(key(SDL_SCANCODE_D)-key(SDL_SCANCODE_A)+pad[1],-1.,1.),
                                    dx,dy,pad[4],pad[5],double(flags),1.};
        if (ports.can_publish(ports.host,2,1)) ports.publish(ports.host,2,&control,sizeof(control));
    }
private:
    bool play_{}, space_{};
};
}

ITool* make_joystick_reader() { return new JoystickReaderTool; }
ITool* make_game_controller() { return new GameControllerTool; }
}
