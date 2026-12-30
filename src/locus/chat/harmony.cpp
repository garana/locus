#include "locus/chat/harmony.hpp"

#include <span>
#include <string_view>

namespace locus::chat {

std::optional<HarmonyReply> HarmonyReply::from(const tok::Tokenizer& t) {
    HarmonyReply r(t);
    auto one = [&](std::string_view marker, tok::TokenId& id) {
        const auto ids = t.encode(std::string(marker), false);
        if (ids.size() != 1) {
            return false;
        }
        id = ids[0];
        return true;
    };
    if (!one("<|start|>", r.start_) || !one("<|channel|>", r.channel_) ||
        !one("<|message|>", r.message_) || !one("<|end|>", r.end_) ||
        !one("<|return|>", r.return_) || !one("<|call|>", r.call_)) {
        return std::nullopt;
    }
    return r;
}

HarmonyReply::Part HarmonyReply::push(tok::TokenId id) {
    if (done_) {
        return Part::kNone;
    }
    if (id == return_ || id == call_) {
        done_ = true;
        return Part::kNone;
    }
    if (id == start_) {
        in_header_ = true;
        in_channel_ = false;
        channel_ids_.clear();
        return Part::kNone;
    }
    if (in_header_) {
        if (id == channel_) {
            in_channel_ = true;
            channel_ids_.clear();
        } else if (id == message_) {
            // A channel name may span tokens and carry a suffix such as
            // " to=functions.f" or " json"; its first word decides.
            std::string name = tok_->decode(channel_ids_);
            name = name.substr(0, name.find_first_of(" \t\n"));
            body_ = name == "final" ? Part::kContent : Part::kReasoning;
            saw_final_ = saw_final_ || body_ == Part::kContent;
            in_header_ = false;
            in_channel_ = false;
        } else if (in_channel_) {
            channel_ids_.push_back(id);
        }
        return Part::kNone;
    }
    if (id == end_) {
        body_ = Part::kNone;
        return Part::kNone;
    }
    return body_;
}

void HarmonyReply::split(std::span<const tok::TokenId> ids,
                         std::vector<tok::TokenId>& reasoning,
                         std::vector<tok::TokenId>& content) {
    for (const tok::TokenId id : ids) {
        switch (push(id)) {
            case Part::kReasoning: reasoning.push_back(id); break;
            case Part::kContent: content.push_back(id); break;
            case Part::kNone: break;
        }
    }
}

}  // namespace locus::chat
