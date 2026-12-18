// Game I/O relays and terrain fibers. Machine code: compiled with STUDIO_MACHINE_ROW, so no shell header opens here.
#include "signal_relays.h"

#include "tool_api.h"

#include <bit>
#include <cstring>
#include <optional>
#include <vector>

namespace studio::machines {
namespace {
class Relay final : public ITool {
public:
    Relay(const char* id, const SignalRelay& config) : id_(id), c_(config) {}
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return id_; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return c_.kind==SignalRelay::ai_route ? 3 : 2; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin==2) return {ToolPortKind::Argument,0.f,.9f,"receivers swapped",1};
        return {pin?ToolPortKind::Return:ToolPortKind::Argument,float(pin),.5f,pin?"event out":"event in",
                pin?c_.out_bytes:c_.in_bytes};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded=true;
        if (!context.row_ports) return;
        const auto& port=*context.row_ports;
        std::size_t used{};
        for (std::uint8_t swap{}; c_.kind==SignalRelay::ai_route && port.consume(port.host,2,&swap,1,&used);)
            if (used==1) swapped_=swap!=0;
        if (!port.can_publish(port.host,1,1)) return;
        if (pending_.empty()) {
            std::vector<unsigned char> in(c_.in_bytes);
            if (!port.consume(port.host,0,in.data(),in.size(),&used) || used!=in.size()) return;
            pending_.assign(c_.out_bytes,0);
            std::memcpy(pending_.data(),in.data(),std::min<std::size_t>(in.size(),pending_.size()));
            if (c_.kind==SignalRelay::dispatch && in[0]==c_.popup_kind &&
                in.size()>=c_.header_bytes+sizeof(std::uint32_t)) {
                std::uint32_t offered{};
                std::memcpy(&offered,in.data()+c_.header_bytes,sizeof(offered));
                const auto eligible=offered & ((std::uint32_t{1}<<c_.popup_none)-1);
                const std::uint32_t chosen=eligible?std::uint32_t(std::countr_zero(eligible)):c_.popup_none;
                std::memcpy(pending_.data()+c_.header_bytes,&chosen,sizeof(chosen));
            }
            if (c_.kind==SignalRelay::ai_route && pending_.size()>=in.size()+sizeof(std::int64_t)) {
                const std::int64_t resident=c_.resident_capable && !swapped_;
                std::memcpy(pending_.data()+in.size(),&resident,sizeof(resident));
            }
        }
        if (port.publish(port.host,1,pending_.data(),pending_.size())) pending_.clear();
    }
private:
    const char* id_;
    SignalRelay c_;
    std::vector<unsigned char> pending_;
    bool swapped_{};
};

class Terrain final : public ITool {
public:
    Terrain(const char* id, std::uint32_t bytes, bool receiver, bool forward)
        : id_(id), bytes_(bytes), receiver_(receiver), forward_(forward) {}
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return "Terrain geometry"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return receiver_ ? 3 : 4; }
    ToolRowPort row_port(int32_t pin) const override {
        constexpr const char* sender[]{"Topology in","Pond","Irrigation","Soil"};
        constexpr const char* receiver[]{"Topology in","Ground","Report"};
        return {pin?ToolPortKind::Return:ToolPortKind::Argument,float(pin),.5f,
                receiver_?receiver[pin]:sender[pin],bytes_};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded=true;
        if (!context.row_ports) return;
        const auto& ports=*context.row_ports;
        std::vector<unsigned char> packet(bytes_);
        std::size_t used{};
        std::uint64_t newest_revision{};
        while (ports.consume(ports.host,0,packet.data(),packet.size(),&used)) {
            std::uint64_t revision{};
            if (used!=packet.size()) continue;
            std::memcpy(&revision,packet.data(),sizeof(revision));
            if (revision>newest_revision) { newest_revision=revision; newest_=packet; }
        }
        if (!newest_revision) return;
        if (!receiver_) {
            for (int pin=1;pin<4;++pin)
                if (ports.can_publish(ports.host,pin,1)) ports.publish(ports.host,pin,newest_.data(),newest_.size());
            return;
        }
        if (forward_ && ports.can_publish(ports.host,1,1)) ports.publish(ports.host,1,newest_.data(),newest_.size());
        if (ports.can_publish(ports.host,2,1)) ports.publish(ports.host,2,newest_.data(),newest_.size());
    }
private:
    const char* id_;
    std::uint32_t bytes_;
    bool receiver_, forward_;
    std::vector<unsigned char> newest_;
};
} // namespace

ITool* make_signal_relay(const char* id, const SignalRelay& config) { return new Relay(id,config); }
ITool* make_terrain_relay(const char* id, std::uint32_t bytes, bool receiver, bool forward) {
    return new Terrain(id,bytes,receiver,forward);
}
} // namespace studio::machines
