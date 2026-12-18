// The HAL source panel and its NN input board. Machine code: compiled with STUDIO_MACHINE_ROW.
#include "hal_panel.h"

#include "tool_api.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace studio::machines {
namespace {
constexpr const char* source_names[]{"hal_video","hal_control","hal_geometry","hal_ethernet","hal_fiber"};
bool finite(const auto& values) { return std::ranges::all_of(values,[](double v) { return std::isfinite(v); }); }

class Mux final : public ITool {
public:
    Mux(const char* id, const HalLampModes& lamps, const std::array<std::array<double,3>,7>& pins)
        : id_(id), lamps_(lamps) { status_.pins = pins; status_.revision = 1; }
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return "Frame multiplexer"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 10; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin == 0) return {ToolPortKind::Argument,0.f,.5f,"Keys",sizeof(std::int64_t)};
        if (pin <= 5) return {ToolPortKind::Argument,float(pin),.5f,source_names[pin-1],sizeof(HalSource)};
        if (pin == 6) return {ToolPortKind::Return,6.f,.5f,"DB25",sizeof(HalPacket)};
        if (pin == 7) return {ToolPortKind::Argument,7.f,.5f,"LED pins",sizeof(HalLampPins)};
        if (pin == 8) return {ToolPortKind::Argument,8.f,.5f,"supply",sizeof(HalSupply)};
        return {ToolPortKind::Return,9.f,.5f,"status",sizeof(HalStatus)};
    }
    void execute_stack(ToolStackContext& ctx) override {
        ctx.succeeded = true;
        if (!ctx.row_ports) return;
        const auto& ports = *ctx.row_ports;
        std::size_t got{};
        for (HalSupply supply{}; ports.consume(ports.host,8,&supply,sizeof(supply),&got);)
            if (got == sizeof(supply)) supply_ = supply;
        const bool powered = supply_.powered, live = powered && supply_.connected && supply_.socket;
        if (!(supply_ == applied_)) {
            if (supply_.connected != applied_.connected) { ++status_.revision; dirty_ = true; }
            applied_ = supply_;
        }
        if (!live && status_.enabled) { ++status_.revision; status_.enabled = 0; }
        if (!powered) { latest_ = {}; order_.clear(); }
        for (HalLampPins lamp{}; ports.consume(ports.host,7,&lamp,sizeof(lamp),&got);) {
            if (!powered || got != sizeof(lamp) || lamp.key < 0 || lamp.key >= 7 || !finite(lamp.values)) continue;
            const auto mode = lamps_[std::size_t(lamp.key)];
            if (mode < 0) continue;
            for (int i = 0; i < 3; ++i) lamp.values[i] = std::clamp(lamp.values[i],0.,i == 0 && mode == 1 ? 360. : 1.);
            status_.pins[std::size_t(lamp.key)] = lamp.values;
        }
        for (std::int64_t key{}; ports.consume(ports.host,0,&key,sizeof(key),&got);) {
            if (!powered || got != sizeof(key) || key < 0 || key > 6) continue;
            if (key == 6) status_.enabled = !status_.enabled && supply_.connected;
            else if (key == 5) { order_.clear(); latest_ = {}; status_.enabled = 0; }
            else if (std::erase(order_,int(key)) == 0) order_.push_back(int(key));
            ++status_.revision;
            dirty_ = true;
        }
        for (int i = 0; i < 5; ++i)
            for (HalSource frame{}; ports.consume(ports.host,1+i,&frame,sizeof(frame),&got);) {
                if (got != sizeof(frame) || !powered || !frame.sequence || !finite(frame.values)) continue;
                frame.channel = i;
                latest_[std::size_t(i)] = frame;
                if (std::ranges::find(order_,i) != order_.end()) dirty_ = true;
            }
        if (dirty_ && supply_.connected && powered && !order_.empty() && ports.can_publish(ports.host,6,1)) {
            HalPacket packet{status_.revision};
            bool complete = true;
            for (const auto i : order_) {
                if (!latest_[std::size_t(i)].sequence) { complete = false; break; }
                packet.frames[std::size_t(packet.count++)] = latest_[std::size_t(i)];
            }
            if (complete && ports.publish(ports.host,6,&packet,sizeof(packet))) dirty_ = false;
        }
        status_.count = int(order_.size());
        status_.order = {};
        std::copy(order_.begin(),order_.end(),status_.order.begin());
        for (std::size_t i = 0; i < 5; ++i) status_.sequence[i] = latest_[i].sequence;
        if (!(status_ == sent_) && ports.can_publish(ports.host,9,1) &&
            ports.publish(ports.host,9,&status_,sizeof(status_))) sent_ = status_;
    }
private:
    const char* id_;
    HalLampModes lamps_;
    HalSupply supply_{}, applied_{0,1,0,0};
    HalStatus status_{}, sent_{};
    std::vector<int> order_;
    std::array<HalSource,5> latest_{};
    bool dirty_{};
};

class Receiver final : public ITool {
public:
    explicit Receiver(const char* id) : id_(id) {}
    const char* id_cstr() const noexcept override { return id_; }
    const char* name_cstr() const noexcept override { return "HAL NN input"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 3; }
    ToolRowPort row_port(int32_t pin) const override {
        if (pin == 1) return {ToolPortKind::Argument,0.f,.8f,"supply",sizeof(HalSupply)};
        return {pin ? ToolPortKind::Return : ToolPortKind::Argument,float(pin),.5f,pin ? "NN input" : "DB25",
                sizeof(HalPacket)};
    }
    void execute_stack(ToolStackContext& ctx) override {
        ctx.succeeded = true;
        if (!ctx.row_ports) return;
        const auto& ports = *ctx.row_ports;
        std::size_t got{};
        for (HalSupply supply{}; ports.consume(ports.host,1,&supply,sizeof(supply),&got);)
            if (got == sizeof(supply)) supply_ = supply;
        for (HalPacket packet{}; ports.consume(ports.host,0,&packet,sizeof(packet),&got);)
            if (supply_.powered && supply_.connected && got == sizeof(packet)) pending_ = packet;
        if (pending_.revision && ports.can_publish(ports.host,2,1) &&
            ports.publish(ports.host,2,&pending_,sizeof(pending_))) pending_ = {};
    }
private:
    const char* id_;
    HalSupply supply_{};
    HalPacket pending_{};
};
} // namespace

ITool* make_hal_mux(const char* id, const HalLampModes& lamps, const std::array<std::array<double,3>,7>& pins) {
    return new Mux(id,lamps,pins);
}
ITool* make_hal_receiver(const char* id) { return new Receiver(id); }
} // namespace studio::machines
