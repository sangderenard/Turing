// The Avatar Projector. Machine code: compiled with STUDIO_MACHINE_ROW, so no shell header opens here.
#include "avatar_projector.h"
#include "walk_signals.h"

#include "tool_api.h"

#include <cmath>

namespace studio::machines {
namespace {
class AvatarProjector final : public ITool {
public:
    explicit AvatarProjector(const char* id) : id_(id) {}
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return "Avatar Projector"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 2; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin == 0) return {ToolPortKind::Argument,0.f,.5f,"pose",8*sizeof(double)};
        return {ToolPortKind::Return,1.f,.5f,"avatar pose",sizeof(WalkEdit)};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded = true;
        if (!context.row_ports) return;
        const auto& ports = *context.row_ports;
        std::array<double,8> receipt{};
        std::size_t size{};
        bool fresh = false;
        while (ports.consume(ports.host,0,receipt.data(),sizeof(receipt),&size)) {
            if (size != sizeof(receipt)) { context.succeeded = false; return; }
            if (receipt[1] == -3.) continue;   // the Resident is absent: no pose to show
            // The authored body's front is +Z: heading and stance in its instance transform.
            constexpr double eye_height = 1.65;
            const double c = std::sin(receipt[6]), s = -std::cos(receipt[6]);
            edit_ = {WalkEdit::pose,-1,0,{c,0,s,0, 0,receipt[7]/eye_height,0,0, -s,0,c,0,
                                             receipt[3],receipt[4],receipt[5],1}};
            fresh = true;
        }
        pending_ = pending_ || fresh;
        if (pending_ && ports.can_publish(ports.host,1,1) &&
            ports.publish(ports.host,1,&edit_,sizeof(edit_))) pending_ = false;
    }
private:
    const char* id_;
    WalkEdit edit_{};
    bool pending_{};
};
} // namespace

ITool* make_avatar_projector(const char* id) { return new AvatarProjector(id); }
} // namespace studio::machines
