// A board's timing card. Machine code: compiled with STUDIO_MACHINE_ROW, so no shell header opens here.
#include "board_timing_card.h"

#include "canvas_hook.h"
#include "common/tensors/abstraction/tensor_abi.h"
#include "tool_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <string_view>

namespace studio::machines {
namespace {
class BoardTimingCard final : public ITool {
public:
    BoardTimingCard(std::string id, TimingCardLayout layout, std::string step_field)
        : id_(std::move(id)), step_field_(std::move(step_field)), layout_(std::move(layout)), fields_(layout_.initial) {
        buffers_.reserve(layout_.buffer_slot.size());
        for (const int slot : layout_.buffer_slot) buffers_.push_back(&fields_.at(static_cast<std::size_t>(slot)));
        // The divisor becomes the table's skip count; the law gates on its clock alone.
        if (layout_.divisor >= 0) {
            const double d = field(layout_.divisor);
            skip_ = std::isfinite(d) && d > 1. ? static_cast<int32_t>(std::floor(d)) - 1 : 0;
            field(layout_.divisor) = 1.;
        }
    }
    ~BoardTimingCard() override { for (const auto t : outbox_) nodus_tensor_destroy(t); }
    const char* id_cstr() const noexcept override { return id_.c_str(); }
    const char* name_cstr() const noexcept override { return "Board timing card"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    // A Break row: a turn it declines skips the rest of the board's table.
    ToolFlow flow_role() const override { return ToolFlow::Break; }
    int32_t row_port_count() const override { return 3; }
    ToolRowPort row_port(int32_t idx) const override {
        if (idx == 1) return {ToolPortKind::Return, 1.f, .3f, "hooks", 8};
        if (idx == 2) return {ToolPortKind::Argument, 0.f, .8f, "results", 8};
        return {ToolPortKind::Argument, 0.f, .5f, "room clock", static_cast<std::uint32_t>(sizeof(ClockSample))};
    }
    void execute_stack(ToolStackContext& context) override {
        context.flow_taken = true;
        context.succeeded = true;
        if (!context.row_ports || !layout_.law) return;
        const auto& ports = *context.row_ports;
        settings(ports);
        double step{};
        bool granted{};
        std::size_t used{};
        for (ClockSample sample{}; ports.consume(ports.host, 0, &sample, sizeof(sample), &used);) {
            if (used != sizeof(sample)) continue;
            field(layout_.clock) = sample.seconds;
            field(layout_.opportunity) = sample.opportunity;
            const int32_t scalar_extent{};
            layout_.law(buffers_.data(), &scalar_extent);
            for (const auto& [state, next] : layout_.retained) field(state) = field(next);
            if (field(layout_.run) != 0.) {
                granted = true;
                step += field(layout_.elapsed);
            }
        }
        if (!granted || !context.object) return;
        const auto& table = *context.object;
        std::uint64_t count{};
        const char* storage{};
        auto* dt = static_cast<double*>(table.field(table.host, step_field_.c_str(), &count, &storage));
        if (!dt || !storage || std::string_view(storage) != "float64") return;
        std::fill(dt, dt + count, step);
        context.flow_taken = false;
    }
private:
    // The board table's own Nodus settings, through the hook port (table -1: this table); results are only checked.
    void settings(const ToolRowPortAccess& ports) {
        std::size_t used{};
        for (std::uint64_t handle{}; ports.consume(ports.host, 2, &handle, sizeof(handle), &used);) {
            nodus::canvas_hook::Result r{};
            if (used == sizeof(handle) && handle &&
                nodus_tensor_read(handle, 0, &r, sizeof(r)) == static_cast<int64_t>(sizeof(r)) &&
                r.magic == nodus::canvas_hook::kResultMagic && r.status != 1)
                std::fprintf(stderr, "[timing card] %s: the board's canvas refused its skip count\n", id_.c_str());
            if (handle) nodus_tensor_destroy(handle);
        }
        if (skip_ != applied_) {
            const auto bytes = nodus::canvas_hook::request(nodus::canvas_hook::Op::SetSkipCount, 1, -1, -1, skip_, 0,
                                                           "", nullptr, 0);
            const std::uint64_t shape[1] = {bytes.size()};
            if (const auto t = nodus_tensor_create(NODUS_DTYPE_U8, 1, shape)) {
                if (nodus_tensor_write(t, 0, bytes.data(), bytes.size()) == static_cast<int64_t>(bytes.size()))
                    outbox_.push_back(t);
                else
                    nodus_tensor_destroy(t);
            }
            applied_ = skip_;
        }
        while (!outbox_.empty() && ports.publish(ports.host, 1, &outbox_.front(), sizeof(std::uint64_t)))
            outbox_.pop_front();
    }
    double& field(int slot) { return fields_.at(static_cast<std::size_t>(slot)); }
    int32_t skip_{}, applied_{};
    std::deque<std::uint64_t> outbox_;
    std::string id_, step_field_;
    TimingCardLayout layout_;
    std::vector<double> fields_;
    std::vector<void*> buffers_;
};
}  // namespace

ITool* make_board_timing_card(std::string id, TimingCardLayout layout, std::string step_field) {
    return new BoardTimingCard(std::move(id), std::move(layout), std::move(step_field));
}
}
