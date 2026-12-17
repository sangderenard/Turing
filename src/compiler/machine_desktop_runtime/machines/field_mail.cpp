// A table's mail slot. Machine code: compiled with STUDIO_MACHINE_ROW, so no shell header opens here.
#include "field_mail.h"

#include "tool_api.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <string_view>

namespace studio::machines {
namespace {

class FieldMailRow final : public ITool {
public:
    FieldMailRow(std::string id, std::vector<std::string> drained) : id_(std::move(id)), drained_(std::move(drained)) {}
    const char* id_cstr() const noexcept override { return id_.c_str(); }
    const char* name_cstr() const noexcept override { return "Mail slot"; }
    void initialize(const ToolInitContext&) override {}
    void shutdown() override {}
    void tick(double, HostAPI&) override {}
    void render(RenderContext&) override {}
    int32_t row_port_count() const override { return 2; }
    ToolRowPort row_port(int32_t pin) const override {
        return pin == 0 ? ToolRowPort{ToolPortKind::Argument, 0.f, .5f, "mail", sizeof(FieldMail)}
                        : ToolRowPort{ToolPortKind::Return, 1.f, .5f, "reports", sizeof(FieldReport)};
    }
    void execute_stack(ToolStackContext& context) override {
        context.succeeded = true;
        context.flow_taken = false;
        if (!context.row_ports || !context.object) return;
        const auto& ports = *context.row_ports;
        const auto& table = *context.object;
        const auto field = [&](const char* name, std::string_view storage) -> std::span<char> {
            std::uint64_t count{};
            const char* kind{};
            auto* data = static_cast<char*>(table.field(table.host, name, &count, &kind));
            if (!data || !kind || storage != kind) return {};
            const std::size_t width = storage == "uint8" ? 1 : 8;
            return {data, std::size_t(count) * width};
        };
        std::size_t used{};
        for (FieldMail mail{}; ports.consume(ports.host, 0, &mail, sizeof(mail), &used);) {
            if (used != sizeof(mail)) continue;
            mail.field.back() = 0;
            const std::string_view text(mail.text.data(), std::min<std::size_t>(mail.length, mail.text.size()));
            bool done = false;
            if (mail.op == FieldMail::append_text || mail.op == FieldMail::set_text) {
                auto box = field(mail.field.data(), "uint8");
                if (!box.empty()) {
                    const auto at = mail.op == FieldMail::set_text ? 0 :
                        std::size_t(std::find(box.begin(), box.end(), 0) - box.begin());
                    if (at + text.size() < box.size()) {
                        if (mail.op == FieldMail::set_text) std::ranges::fill(box, 0);
                        std::ranges::copy(text, box.begin() + std::ptrdiff_t(at));
                        done = true;
                    }
                }
            } else if (mail.op == FieldMail::set_i64) {
                if (auto f = field(mail.field.data(), "int64"); f.size() >= 8) { std::memcpy(f.data(), &mail.i, 8); done = true; }
            } else if (mail.op == FieldMail::set_f64 && std::isfinite(mail.d)) {
                if (auto f = field(mail.field.data(), "float64"); f.size() >= 8) { std::memcpy(f.data(), &mail.d, 8); done = true; }
            }
            if (!done) {
                FieldReport refusal{mail.field, FieldReport::refused, 0, mail.tag, {}};
                ports.publish(ports.host, 1, &refusal, sizeof(refusal));
            }
        }
        // The reply mailboxes, drained whole: cleared only once every piece is on the wire.
        for (const auto& name : drained_) {
            auto box = field(name.c_str(), "uint8");
            const auto length = std::size_t(std::find(box.begin(), box.end(), 0) - box.begin());
            if (!length) continue;
            const std::size_t pieces = (length + FieldReport{}.text.size() - 1) / FieldReport{}.text.size();
            if (!ports.can_publish(ports.host, 1, int32_t(pieces))) continue;
            for (std::size_t at = 0; at < length;) {
                FieldReport report{};
                std::strncpy(report.field.data(), name.c_str(), report.field.size() - 1);
                report.kind = FieldReport::drained;
                report.length = std::uint32_t(std::min(report.text.size(), length - at));
                std::memcpy(report.text.data(), box.data() + at, report.length);
                ports.publish(ports.host, 1, &report, sizeof(report));
                at += report.length;
            }
            std::ranges::fill(box, 0);
        }
    }

private:
    std::string id_;
    std::vector<std::string> drained_;
};

} // namespace

ITool* make_field_mail(std::string id, std::vector<std::string> drained) {
    return new FieldMailRow(std::move(id), std::move(drained));
}

} // namespace studio::machines
