// The encoder routes of OpenAiServer (i#1761): POST /v1/embeddings,
// /v1/classify and /v1/rerank.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
#include "locus/backend/registry.hpp"
#include "locus/http/json_body.hpp"
#include "locus/image/classifier.hpp"
#include "locus/image/cnn.hpp"
#include "locus/image/image_input.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/server.hpp"

namespace locus::server {

using nlohmann::json;

// OpenAI embeddings, L2-normalized. `input` is a string or an array
// of strings. With --embedding-model, the embedding model serves
// every request whose model is not the chat model's name (clients
// often send an OpenAI model name), in one batch; else the chat
// model's last-token hidden state, one input at a time. Auth runs
// in the head stage.
void OpenAiServer::handle_embeddings(const http::Request& req,
                                     http::ServerResponse& res,
                                     const http::RequestContext& ctx) {
    auth_event("create", "embeddings", ctx.identity);
    try {
        const json body = http::parse_json(req.body);
        std::vector<std::string> inputs;
        if (body.contains("input") &&
            body["input"].is_string()) {
            inputs.push_back(
                body["input"].get<std::string>());
        } else if (body.contains("input") &&
                   body["input"].is_array()) {
            if (body["input"].size() >
                opt_.max_embeddings_inputs) {
                throw std::invalid_argument(
                    "input array exceeds the " +
                    std::to_string(
                        opt_.max_embeddings_inputs) +
                    "-element limit");
            }
            for (const auto& s : body["input"]) {
                inputs.push_back(s.get<std::string>());
            }
        }
        if (inputs.empty()) {
            throw std::invalid_argument(
                "input must be a string or array of "
                "strings");
        }
        // The image classifier's name: each input is an image
        // (base64 or a data: URL), its pooled CNN feature out.
        if (classifier_ && body.contains("model") &&
            body["model"].is_string() &&
            body["model"].get<std::string>() ==
                classifier_->name()) {
            image::DecodeLimits lim;
            lim.max_bytes = opt_.max_body_bytes;
            json data = json::array();
            // Once for the whole array, so a busy model is a 503
            // before the first input, never halfway.
            const auto lease = take_model(classifier_gate_, res,
                                          ctx, 1, "image classifier");
            if (!lease.held()) return;
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto img = image::decode_image(
                    image_input_bytes(json(inputs[i]),
                                      opt_.max_body_bytes),
                    lim);
                // Its convs run on Vulkan only (not CUDA).
                std::vector<float> e =
                    classifier_->run(img, classify_on_gpu())
                        .embedding;
                data.push_back({{"object", "embedding"},
                                {"index", i},
                                {"embedding", std::move(e)}});
            }
            set_model_headers(res, classify_headers_);
            res.set_content(
                json{{"object", "list"},
                     {"data", data},
                     {"model", classifier_->name()},
                     {"usage",
                      {{"prompt_tokens", 0}, {"total_tokens", 0}}}}
                    .dump(-1, ' ', false, kLossy),
                "application/json");
            return;
        }
        const bool chat = !bert_ ||
                          (body.contains("model") &&
                           body["model"].is_string() &&
                           body["model"].get<std::string>() ==
                               opt_.model_name);
        json data = json::array();
        if (chat) {
            // Every input tokenized first: the token cap is a
            // 400 before any forward runs and before the model
            // gate is taken (i#1746).
            std::vector<std::vector<tok::TokenId>> ids;
            ids.reserve(inputs.size());
            std::size_t total = 0;
            for (const auto& s : inputs) {
                ids.push_back(embed_tokens(s));
                total += ids.back().size();
            }
            if (opt_.max_embedding_tokens != 0 &&
                total > opt_.max_embedding_tokens) {
                throw std::invalid_argument(
                    "embedding inputs are " +
                    std::to_string(total) +
                    " tokens; one request takes at most " +
                    std::to_string(opt_.max_embedding_tokens));
            }
            // One lease for the whole request (i#1745), so a
            // long input array cannot get a 503 halfway.
            const auto lease =
                take_model(embed_gate_, res, ctx, 1, "embedding");
            if (!lease.held()) return;
            const auto& alive = ctx.client_alive;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (alive && !alive()) {
                    // The client left: a diagnosable 499
                    // rather than the default 200/empty.
                    res.status = 499;
                    return;
                }
                auto e = embed_text(ids[i], alive);
                if (e.empty()) {
                    res.status = 499;  // left mid-input
                    return;
                }
                data.push_back({{"object", "embedding"},
                                {"index", i},
                                {"embedding", std::move(e)}});
            }
            set_model_headers(res, text_headers_);
            res.set_content(
                json{{"object", "list"},
                     {"data", data},
                     {"model", opt_.model_name}}
                    .dump(-1, ' ', false, kLossy),
                "application/json");
            return;
        }
        std::size_t tokens = 0;
        std::vector<std::vector<float>> vectors;
        {
            const auto lease =
                take_model(bert_gate_, res, ctx, 1, "embedding");
            if (!lease.held()) return;
            vectors = bert_->embed(inputs,
                                   backend::best_backend().ops,
                                   &tokens, encoder_gpu_ops());
        }
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            data.push_back({{"object", "embedding"},
                            {"index", i},
                            {"embedding", std::move(vectors[i])}});
        }
        set_model_headers(res, embed_headers_);
        res.set_content(
            json{{"object", "list"},
                 {"data", data},
                 {"model", bert_->name()},
                 {"usage",
                  {{"prompt_tokens", tokens},
                   {"total_tokens", tokens}}}}
                .dump(-1, ' ', false, kLossy),
            "application/json");
    } catch (const std::exception& e) {
        res.status = 400;
        res.set_content(
            make_error(e.what()).dump(-1, ' ', false, kLossy),
            "application/json");
    }
}

// POST /v1/classify, Hugging Face's image-classification shape:
// {image, top_k?} -> [{label, score}], the highest softmax
// probabilities first, top_k of them (5 by default). The image is
// base64 or a data: URL; locus never fetches one. 503 without
// --image-classifier.
void OpenAiServer::handle_classify(const http::Request& req,
                                   http::ServerResponse& res,
                                   const http::RequestContext& ctx) {
    auth_event("create", "classify", ctx.identity);
    const auto fail = [&](int status, const std::string& msg) {
        res.status = status;
        res.set_content(make_error(msg).dump(-1, ' ', false, kLossy),
                        "application/json");
    };
    if (!classifier_) {
        fail(503, "no image classifier loaded (start locus-server "
                  "with --image-classifier)");
        return;
    }
    try {
        const json body = http::parse_json(req.body);
        if (!body.contains("image")) {
            throw std::invalid_argument("image is required");
        }
        if (body.contains("model") &&
            (!body["model"].is_string() ||
             body["model"].get<std::string>() !=
                 classifier_->name())) {
            throw std::invalid_argument(
                "model must be " + classifier_->name());
        }
        std::int64_t k = 5;
        if (body.contains("top_k")) {
            if (!body["top_k"].is_number_integer()) {
                throw std::invalid_argument(
                    "top_k must be an integer");
            }
            k = body["top_k"].get<std::int64_t>();
        }
        if (k < 1 || k > classifier_->num_classes()) {
            throw std::invalid_argument(
                "top_k must be 1 to " +
                std::to_string(classifier_->num_classes()));
        }
        image::DecodeLimits lim;
        lim.max_bytes = opt_.max_body_bytes;
        const auto img = image::decode_image(
            image_input_bytes(body["image"], opt_.max_body_bytes),
            lim);
        std::vector<float> logits;
        {
            const auto lease = take_model(classifier_gate_, res, ctx,
                                          1, "image classifier");
            if (!lease.held()) return;
            // The convs on the GPU where it shares host memory
            // (Apple), as the embedding encoders (#512); they
            // run on Vulkan only, so not on CUDA.
            logits = classifier_
                         ->run(img, classify_on_gpu())
                         .logits;
        }
        json out = json::array();
        for (const auto& [c, p] : image::cnn::top_k(
                 logits, static_cast<std::uint32_t>(k))) {
            out.push_back(
                {{"label", classifier_->label(c)}, {"score", p}});
        }
        res.set_content(out.dump(-1, ' ', false, kLossy),
                        "application/json");
    } catch (const std::exception& e) {
        fail(400, e.what());
    }
}

// POST /v1/rerank (and /rerank), the shape Jina, Cohere and
// llama-server share: {query, documents, top_n?, return_documents?}
// -> {results: [{index, relevance_score[, document]}]}, best first,
// top_n of them (all by default). The score is the reranker's raw
// logit, as llama-server gives it. 503 without --rerank-model.
void OpenAiServer::handle_rerank(const http::Request& req,
                                 http::ServerResponse& res,
                                 const http::RequestContext& ctx) {
    auth_event("create", "rerank", ctx.identity);
    const auto fail = [&](int status, const std::string& msg) {
        res.status = status;
        res.set_content(make_error(msg).dump(-1, ' ', false, kLossy),
                        "application/json");
    };
    if (!rerank_) {
        fail(503, "no reranker loaded (start with --rerank-model)");
        return;
    }
    try {
        const json body = http::parse_json(req.body);
        if (!body.contains("query") || !body["query"].is_string()) {
            throw std::invalid_argument("query must be a string");
        }
        if (!body.contains("documents") ||
            !body["documents"].is_array() ||
            body["documents"].empty()) {
            throw std::invalid_argument(
                "documents must be a non-empty array");
        }
        if (body["documents"].size() > opt_.max_rerank_documents) {
            throw std::invalid_argument(
                "documents exceeds the " +
                std::to_string(opt_.max_rerank_documents) +
                "-document limit");
        }
        // A document is a string or, as Jina sends it, {text}.
        std::vector<std::string> docs;
        for (const auto& d : body["documents"]) {
            if (d.is_string()) {
                docs.push_back(d.get<std::string>());
            } else if (d.is_object() && d.contains("text") &&
                       d["text"].is_string()) {
                docs.push_back(d["text"].get<std::string>());
            } else {
                throw std::invalid_argument(
                    "a document must be a string or {\"text\": "
                    "string}");
            }
        }
        std::size_t top_n = docs.size();
        if (body.contains("top_n") && !body["top_n"].is_null()) {
            if (!body["top_n"].is_number_integer() ||
                body["top_n"].get<std::int64_t>() < 1) {
                throw std::invalid_argument(
                    "top_n must be a positive integer");
            }
            top_n = std::min(
                top_n, static_cast<std::size_t>(
                           body["top_n"].get<std::int64_t>()));
        }
        const bool with_docs =
            body.value("return_documents", false) == true;
        std::size_t tokens = 0;
        std::vector<float> scores;
        {
            const auto lease =
                take_model(rerank_gate_, res, ctx, 1, "rerank");
            if (!lease.held()) return;
            scores = rerank_->rank(body["query"].get<std::string>(),
                                   docs, backend::best_backend().ops,
                                   &tokens, encoder_gpu_ops());
        }
        std::vector<std::size_t> order(docs.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) {
                             return scores[a] > scores[b];
                         });
        json results = json::array();
        for (std::size_t k = 0; k < top_n; ++k) {
            const std::size_t i = order[k];
            json r{{"index", i}, {"relevance_score", scores[i]}};
            if (with_docs) r["document"] = {{"text", docs[i]}};
            results.push_back(std::move(r));
        }
        res.set_content(
            json{{"object", "list"},
                 {"model", rerank_->name()},
                 {"results", results},
                 {"usage",
                  {{"prompt_tokens", tokens},
                   {"total_tokens", tokens}}}}
                .dump(-1, ' ', false, kLossy),
            "application/json");
    } catch (const std::exception& e) {
        fail(400, e.what());
    }
}

}  // namespace locus::server
