#include "serve/internal.h"

#include "core/fetch.h"
#include "core/perf.h"
#include "engine/pipeline.h"
#include "serve/auth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {

namespace serve_detail {

nlohmann::json openai_error(int status, const std::string& message, std::optional<std::string> param,
                            std::optional<std::string> code) {
  const char* type = status == 401 ? "authentication_error" : status == 429 ? "rate_limit_error"
                     : status == 503 ? "service_unavailable_error" : status >= 500 ? "server_error" : "invalid_request_error";
  const char* def_code = status == 401 ? "invalid_api_key" : status == 404 ? "not_found" : status == 405 ? "method_not_allowed"
                         : status == 409 ? "conflict" : status == 413 ? "payload_too_large" : status == 429 ? "rate_limit_exceeded"
                         : status == 503 ? "service_unavailable" : status >= 500 ? "server_error" : "invalid_request";
  return {{"error", {{"message", message}, {"type", type},
                     {"param", param ? nlohmann::json(*param) : nlohmann::json(nullptr)},
                     {"code", code ? nlohmann::json(*code) : nlohmann::json(def_code)}}}};
}

void send_json(httplib::Response& res, int status, const nlohmann::json& body) {
  res.status = status;
  res.set_content(body.dump(), "application/json");
}

}

namespace {

namespace fs = std::filesystem;
using serve_detail::ArtifactFile;
using serve_detail::Clock;
using serve_detail::VideoRecord;
using serve_detail::openai_error;
using serve_detail::send_json;
using serve_detail::since_ms;

constexpr std::size_t k_stream_chunk_bytes = 64u << 10;

nlohmann::json parse_json_object(std::string_view body) {
  nlohmann::json j;
  try { j = nlohmann::json::parse(body); }
  catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw BadRequest("JSON body must be an object");
  return j;
}

void stream_artifact(httplib::Response& res, std::shared_ptr<ArtifactFile> file, const std::string& content_type,
                     const std::string& disposition_name = {}) {
  auto stream = std::make_shared<std::ifstream>(file->path, std::ios::binary);
  if (!*stream) { send_json(res, 404, openai_error(404, "artifact file missing")); return; }
  stream->seekg(0, std::ios::end);
  const auto end_pos = stream->tellg();
  if (end_pos < 0) { send_json(res, 404, openai_error(404, "artifact file unreadable")); return; }
  stream->seekg(0, std::ios::beg);
  if (!disposition_name.empty() && !has_header_crlf(disposition_name) &&
      disposition_name.find('"') == std::string::npos && disposition_name.find('\\') == std::string::npos)
    res.set_header("Content-Disposition", "inline; filename=\"" + disposition_name + "\"");
  res.status = 200;
  res.set_content_provider(
      static_cast<std::size_t>(end_pos), content_type,
      [file = std::move(file), stream = std::move(stream)](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
        (void)file;
        std::vector<char> buf(std::min<std::size_t>(length, k_stream_chunk_bytes));
        stream->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        for (std::size_t rem = length; rem > 0;) {
          stream->read(buf.data(), static_cast<std::streamsize>(std::min<std::size_t>(rem, buf.size())));
          const std::size_t got = static_cast<std::size_t>(stream->gcount());
          if (got == 0 || !sink.write(buf.data(), got)) return false;
          rem -= got;
        }
        return true;
      });
}

constexpr const char* k_openai_ignored_image_keys[] = {
    "quality", "background", "style", "user", "partial_images", "input_fidelity", "moderation",
    "safety_identifier", "complexity",
};

std::string option_key(std::string_view key) {
  std::string out = ascii_lower(key);
  std::replace(out.begin(), out.end(), '_', '-');
  return out;
}

int read_json_int_in_range(const nlohmann::json& v, const char* param, int lo, int hi) {
  if (!v.is_number_integer() || v.is_boolean())
    throw BadRequest("'" + std::string(param) + "' must be an integer in " + std::to_string(lo) + ".." +
                         std::to_string(hi),
                     param);
  if (v.is_number_unsigned()) {
    const std::uint64_t u = v.get<std::uint64_t>();
    if ((lo >= 0 && u < static_cast<std::uint64_t>(lo)) || hi < 0 || u > static_cast<std::uint64_t>(hi))
      throw BadRequest("'" + std::string(param) + "' must be in " + std::to_string(lo) + ".." + std::to_string(hi),
                       param);
    return static_cast<int>(u);
  }
  const std::int64_t iv = v.get<std::int64_t>();
  if (iv < lo || iv > hi)
    throw BadRequest("'" + std::string(param) + "' must be in " + std::to_string(lo) + ".." + std::to_string(hi),
                     param);
  return static_cast<int>(iv);
}

std::optional<std::string_view> find_multipart_field_ci(const httplib::FormFields& fields, std::string_view key_lower) {
  std::optional<std::string_view> found;
  for (const auto& [k, f] : fields) {
    if (ascii_lower(k) == key_lower) found = f.content;
  }
  return found;
}

std::string_view field_content_type(const httplib::FormField& field) noexcept {
  const auto it = field.headers.find("Content-Type");
  return it != field.headers.end() ? std::string_view(it->second) : std::string_view{};
}

bool is_binary_upload_content_type(std::string_view ct) {
  const std::string low = ascii_lower(parse::trim(ct.substr(0, ct.find(';'))));
  return low.starts_with("image/") || low.starts_with("video/") || low.starts_with("audio/") ||
         low == "application/octet-stream" || low == "application/x-safetensors" ||
         low == "application/vnd.safetensors";
}

bool looks_like_binary_media(std::string_view bytes) noexcept {
  if (bytes.empty() || bytes.starts_with("data:")) return false;
  if (bytes.starts_with("\x89PNG\r\n\x1A\n") || bytes.starts_with("\xFF\xD8\xFF") ||
      bytes.starts_with("\x1A\x45\xDF\xA3") ||
      (bytes.size() >= 12 && bytes.starts_with("RIFF") &&
       (bytes.substr(8, 4) == "WEBP" || bytes.substr(8, 4) == "WAVE" || bytes.substr(8, 4) == "AVI ")))
    return true;
  const std::size_t probe = std::min<std::size_t>(bytes.size(), 512u);
  for (std::size_t i = 0; i < probe; ++i) {
    const unsigned char c = static_cast<unsigned char>(bytes[i]);
    if (c == 0 || (c < 0x20 && c != '\t' && c != '\n' && c != '\r')) return true;
  }
  return false;
}

bool is_binary_field(const httplib::FormField& field) {
  return is_binary_upload_content_type(field_content_type(field)) || looks_like_binary_media(field.content);
}

std::string materialize_or_resolve_field(const MediaResolver& resolver, const httplib::FormField& field,
                                         std::string_view param, std::string_view fallback_ext = ".png") {
  if (is_binary_field(field))
    return resolver.materialize_upload(param, field.content, {}, field_content_type(field), fallback_ext);
  return resolver.resolve_media(param, field.content, fallback_ext);
}

bool is_image_ref_field(std::string_view norm) noexcept {
  return norm == "image" || norm == "image[]" || norm == "images" || norm == "ref" || norm == "refs";
}

std::optional<std::string_view> video_ref_fallback_ext(std::string_view norm) noexcept {
  if (norm == "input_reference" || is_image_ref_field(norm)) return ".png";
  if (norm == "video" || norm == "videos") return ".mp4";
  if (norm == "audio" || norm == "audios") return ".wav";
  return std::nullopt;
}

void apply_multipart_upload_option(RenderSpec& spec, const MediaResolver& resolver, std::string_view raw_key,
                                   std::string_view bytes, std::string_view filename, std::string_view content_type,
                                   const engine::Family* family) {
  const std::string key = option_key(raw_key);
  const engine::OptionDef* def = find_known_option(key, family);
  if (!def) throw BadRequest("unknown option '" + key + "'", std::string(raw_key), 400, "unknown_parameter");
  if (def->http != engine::HttpPolicy::upload_only)
    throw BadRequest("option '" + key + "' does not accept file uploads", std::string(raw_key), 400, "invalid_value");
  const std::string saved = resolver.materialize_upload(raw_key, bytes, filename, content_type, ".png");
  apply_spec_field(spec, raw_key, saved, SpecPolicy::http_upload, family, &resolver, true);
}

std::optional<std::string_view> single_segment_suffix(std::string_view path, std::string_view prefix) noexcept {
  if (path.size() <= prefix.size() || !path.starts_with(prefix)) return std::nullopt;
  const std::string_view id = path.substr(prefix.size());
  return id.find('/') == std::string_view::npos ? std::optional<std::string_view>(id) : std::nullopt;
}

std::optional<std::string_view> single_segment_between(std::string_view path, std::string_view prefix,
                                                       std::string_view suffix) noexcept {
  if (path.size() <= prefix.size() + suffix.size() || !path.starts_with(prefix) || !path.ends_with(suffix))
    return std::nullopt;
  const std::string_view id = path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
  return id.find('/') == std::string_view::npos ? std::optional<std::string_view>(id) : std::nullopt;
}

bool is_openai_ignored_image_key(std::string_view key) noexcept {
  for (const char* k : k_openai_ignored_image_keys) {
    if (key == k) return true;
  }
  return false;
}

std::string safe_url_base(const httplib::Request& req) {
  std::string proto = ascii_lower(parse::trim(req.get_header_value("X-Forwarded-Proto")));
  if (const std::size_t comma = proto.find(','); comma != std::string::npos) proto.erase(comma);
  if (has_header_crlf(proto)) throw BadRequest("invalid X-Forwarded-Proto header", "X-Forwarded-Proto");
  if (proto != "http" && proto != "https") proto = "http";
  std::string host = std::string(parse::trim(req.get_header_value("Host")));
  if (has_header_crlf(host)) throw BadRequest("invalid Host header", "Host");
  return proto + "://" + (host.empty() ? std::string("127.0.0.1") : host);
}

std::string read_file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read generated output: " + path.string());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<parse::ModelRoot> active_roots(const serve_detail::ServerCore& s) {
  if (!s.backend.model_roots.empty()) return s.backend.model_roots;
  if (s.backend.models_dir.empty()) return {};
  return {parse::ModelRoot{s.backend.models_dir, "explicit"}};
}

std::string next_id(serve_detail::ServerCore& s, const char* prefix) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%s_%08llu_%08x", prefix,
                static_cast<unsigned long long>(s.seq.fetch_add(1, std::memory_order_relaxed) + 1),
                static_cast<unsigned>(random_seed()));
  return buf;
}

void apply_cors(const serve_detail::ServerCore& s, httplib::Response& res) {
  if (s.backend.cors_origin.empty()) return;
  res.set_header("Access-Control-Allow-Origin", s.backend.cors_origin);
  res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
  res.set_header(
      "Access-Control-Allow-Headers",
      "Authorization, Content-Type, X-API-Key, X-Request-Id, OpenAI-Organization, OpenAI-Project, "
      "x-stainless-arch, x-stainless-lang, x-stainless-os, x-stainless-package-version, "
      "x-stainless-retry-count, x-stainless-runtime, x-stainless-runtime-version, x-stainless-timeout");
  res.set_header("Access-Control-Max-Age", "86400");
}

bool attach_request_id(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, std::string& req_id) {
  const std::string incoming = req.get_header_value("X-Request-Id");
  if (!incoming.empty() && has_header_crlf(incoming)) {
    send_json(res, 400, openai_error(400, "invalid X-Request-Id header", "X-Request-Id"));
    return false;
  }
  req_id = incoming.empty() ? next_id(s, "req") : incoming;
  res.set_header("X-Request-Id", req_id);
  return true;
}

bool authorize(const serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, std::string_view path) {
  if (s.backend.api_key.empty() || !auth::route_needs_key(path)) return true;
  if (auth::keys_match(auth::presented_key(req.get_header_value("x-api-key"), req.get_header_value("Authorization")),
                       s.backend.api_key))
    return true;
  res.set_header("WWW-Authenticate", "Bearer");
  send_json(res, 401, openai_error(401, "missing or invalid API key", std::nullopt, "invalid_api_key"));
  return false;
}

const engine::Family* resolve_family_for(const serve_detail::ServerCore& s, std::string_view model) {
  if (s.backend.resolve_family)
    if (const engine::Family* f = s.backend.resolve_family(model)) return f;
  if (const engine::Family* f = probe_family_in_roots(model, active_roots(s))) return f;
  const auto fams = engine::families();
  return fams.empty() ? nullptr : &fams[0];
}

std::string resolve_verified_model(const serve_detail::ServerCore& s, std::string_view requested,
                                   const engine::Family** out_family = nullptr,
                                   std::optional<engine::ModelSpec>* out_spec = nullptr) {
  const auto roots = active_roots(s);
  const std::string def_model = s.current_default_model();
  if (requested.empty()) {
    if (out_family) *out_family = resolve_family_for(s, def_model);
    if (out_spec && s.backend.resolve_spec) *out_spec = s.backend.resolve_spec({});
    return {};
  }
  validate_model_id(requested);
  const std::string low = ascii_lower(requested);
  if (low == "default" || low == "tela" || requested == def_model ||
      (std::string(requested) + ".safetensors") == def_model) {
    if (out_family) *out_family = resolve_family_for(s, def_model);
    if (out_spec && s.backend.resolve_spec) *out_spec = s.backend.resolve_spec(def_model);
    return def_model;
  }
  const nlohmann::json catalog = s.backend.list_models ? s.backend.list_models() : scan_diffusion_models(roots, def_model);
  const auto hit = find_model_entry(catalog, requested);
  if (!hit) throw BadRequest("model not found: " + std::string(requested), "model", 404, "model_not_found");
  const std::string id = (*hit)["id"].get<std::string>();
  const std::optional<engine::ModelSpec> sp =
      s.backend.resolve_spec ? s.backend.resolve_spec(id) : probe_model_in_roots(id, roots);
  if (sp && sp->is_upscaler)
    throw BadRequest("'" + id + "' is an upscaler — pass it via 'upscaler' instead of 'model'", "model", 400,
                     "invalid_value");
  if (out_family) *out_family = resolve_family_for(s, id);
  if (out_spec) *out_spec = sp;
  return id;
}

std::optional<engine::ModelSpec> probe_upscaler_opt_spec(const serve_detail::ServerCore& s,
                                                         std::span<const std::string> opts) {
  const std::string raw = find_option_value(opts, "upscaler");
  const std::string low = ascii_lower(raw);
  if (raw.empty() || low == "off" || low == "none") return std::nullopt;
  try {
    const engine::UpscalerSpec us = engine::parse_upscaler_spec("upscaler", raw);
    const fs::path ckpt = engine::resolve_upscaler_path(us.checkpoint, active_roots(s), false);
    if (const auto p = probe_cached(ckpt)) return p->spec;
  } catch (...) {}
  return std::nullopt;
}

bool validate_http_upscaler_and_prompt(const serve_detail::ServerCore& s, const RenderSpec& spec,
                                       const std::optional<engine::ModelSpec>& mspec, const engine::Family* family,
                                       bool has_prompt, bool is_video, bool is_json) {
  const auto up_spec = probe_upscaler_opt_spec(s, spec.options);
  const bool standalone_up = spec.model.empty() && up_spec.has_value();
  const bool require_prompt = standalone_up ? up_spec->requires_prompt : (mspec ? mspec->requires_prompt : true);
  if (require_prompt && !has_prompt && !has_prompt_source(spec.options, family)) {
    throw BadRequest(is_json ? "missing required string field 'prompt'" : "missing required field 'prompt'", "prompt");
  }
  if (up_spec) {
    if (is_video && !up_spec->supports_video)
      throw BadRequest("upscaler does not support multi-frame video output", "upscaler");
    if (!is_video && !up_spec->supports_image)
      throw BadRequest("upscaler does not support single-frame image output", "upscaler");
  }
  return standalone_up;
}

std::string take_json_geometry_dim(nlohmann::json& j, const char* key) {
  const auto& v = j[key];
  std::string out;
  if (v.is_string()) out = v.get<std::string>();
  else if (v.is_number_integer()) out = std::to_string(v.get<std::int64_t>());
  else if (v.is_number_unsigned()) out = std::to_string(v.get<std::uint64_t>());
  else throw BadRequest("'" + std::string(key) + "' must be a positive integer", key);
  j.erase(key);
  return out;
}

void apply_http_geometry(RenderSpec& spec, const std::optional<std::string>& size_val,
                         const std::optional<std::string>& width_val,
                         const std::optional<std::string>& height_val, const engine::Family* family,
                         const MediaResolver& resolver) {
  if (size_val) apply_spec_field(spec, "size", *size_val, SpecPolicy::http_upload, family, &resolver);
  if (width_val.has_value() != height_val.has_value()) {
    const char* param = width_val ? "width" : "height";
    const char* missing = width_val ? "height" : "width";
    throw BadRequest("'" + std::string(param) + "' requires '" + missing + "'", param);
  }
  if (width_val && height_val) {
    apply_spec_field(spec, "width", *width_val, SpecPolicy::http_upload, family, &resolver);
    apply_spec_field(spec, "height", *height_val, SpecPolicy::http_upload, family, &resolver);
    spec.size = std::to_string(spec.width) + "x" + std::to_string(spec.height);
    spec.options.erase(std::remove_if(spec.options.begin(), spec.options.end(), [](const std::string& o) {
                         return parse::split_pair(o, true).key == "megapixels";
                       }),
                       spec.options.end());
  }
}

void extract_json_geometry(nlohmann::json& j, std::optional<std::string>& size_val,
                           std::optional<std::string>& width_val, std::optional<std::string>& height_val) {
  if (j.contains("size") && !j["size"].is_null()) {
    if (!j["size"].is_string()) throw BadRequest("'size' must be a string", "size");
    size_val = j["size"].get<std::string>();
    j.erase("size");
  }
  if (j.contains("width") && !j["width"].is_null()) width_val = take_json_geometry_dim(j, "width");
  if (j.contains("height") && !j["height"].is_null()) height_val = take_json_geometry_dim(j, "height");
}

void apply_multipart_options(RenderSpec& spec, std::string_view raw, const engine::Family* family,
                             const MediaResolver& resolver) {
  const std::string_view trimmed = parse::trim(raw);
  auto push_pair = [&](std::string_view pair) {
    const auto [k, v, has_eq] = parse::split_pair(pair, true);
    if (k.empty() || !has_eq) throw BadRequest("option entry must have key=value form", "options");
    apply_spec_field(spec, k, v, SpecPolicy::http_upload, family, &resolver, false, "options");
  };
  if (trimmed.starts_with("[")) {
    nlohmann::json arr;
    try { arr = nlohmann::json::parse(trimmed); }
    catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options"); }
    if (!arr.is_array()) throw BadRequest("'options' must be an array of strings", "options");
    for (const auto& item : arr) {
      if (!item.is_string()) throw BadRequest("'options' entries must be strings", "options");
      push_pair(item.get<std::string>());
    }
    return;
  }
  push_pair(trimmed);
}

void wire_mask(serve_detail::ServerCore& s, RenderSpec& spec, std::string mask_path, ScopedTempFiles& temps,
               const engine::Family* family, std::string_view mask_suffix = {}, bool promote_first_ref = false) {
  if (mask_path.empty()) return;
  const fs::path converted = s.work_dir / ("mask_alpha_" + std::to_string(s.seq.fetch_add(1, std::memory_order_relaxed) + 1) +
                                           "_" + std::to_string(random_seed()) + ".png");
  if (engine::convert_openai_rgba_mask(mask_path, converted)) {
    temps.paths.push_back(converted);
    mask_path = parse::utf8_from_path(converted);
  }
  const engine::OptionDef* canvas_def = find_known_role(engine::OptionRole::edit_canvas, family);
  const engine::OptionDef* mask_def = find_known_role(engine::OptionRole::edit_mask, family);
  if (!mask_def || (promote_first_ref && !canvas_def))
    throw BadRequest("edit mask unsupported by active model family", "mask");
  if (promote_first_ref && !has_option_key(spec.options, canvas_def->key) && !spec.refs.empty()) {
    spec.options.push_back(std::string(canvas_def->key) + "=" + parse::utf8_from_path(parse_ref_spec(spec.refs.front()).path));
    spec.refs.erase(spec.refs.begin());
  }
  spec.options.push_back(std::string(mask_def->key) + "=" + mask_path + std::string(mask_suffix));
}

MediaResolver make_resolver(serve_detail::ServerCore& s, ScopedTempFiles& temps, bool force_local = false) {
  return {force_local ? SpecPolicy::local_fs : SpecPolicy::http_upload, s.work_dir, &temps, &s.seq,
          force_local || s.backend.allow_local_paths};
}

void check_serving_ready(const serve_detail::ServerCore& s) {
  if (s.draining.load(std::memory_order_acquire))
    throw BadRequest("server is shutting down", std::nullopt, 503, "service_unavailable");
  if (!s.ready.load(std::memory_order_acquire))
    throw BadRequest("server is still loading weights", std::nullopt, 503, "service_unavailable");
}

void handle_readyz(const serve_detail::ServerCore& s, httplib::Response& res) {
  const bool ok = s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire);
  if (!ok) res.set_header("Retry-After", "2");
  send_json(res, ok ? 200 : 503,
            {{"status", ok ? "ok" : (s.draining.load(std::memory_order_acquire) ? "draining" : "loading")}, {"ready", ok}});
}

void handle_health(serve_detail::ServerCore& s, httplib::Response& res) {
  const auto [free_mb, total_mb] = s.backend.vram_mb ? s.backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
  const auto [queued, running] = s.count_active_jobs();
  const bool is_r = s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire);
  const bool has_live = static_cast<bool>(s.backend.residency_status);
  const engine::ResidencyStatus rs = has_live ? s.backend.residency_status() : engine::ResidencyStatus{};
  const bool eff_preload = has_live ? (rs.has_aux_stages ? rs.aux_resident : false) : s.backend.preload_codecs;
  nlohmann::json perf_json = {
      {"strict_fastpath", s.backend.strict_fastpath || perf::strict_fastpath()},
      {"has_render", false},
  };
  if (const auto lp = perf::state().last_emitted()) {
    nlohmann::json fusions_json = nlohmann::json::object();
    for (const auto& [name, f] : lp->snapshot.fusions) {
      if (!f.seen) continue;
      fusions_json[name] = f.off.reason ? std::format("OFF({})", f.off.reason) : std::string("ON");
    }
    nlohmann::json notes_json = nlohmann::json::array();
    for (const auto& [tag, info] : lp->snapshot.notes) {
      notes_json.push_back({{"tag", tag}, {"count", info.first}, {"reason", info.second}});
    }
    perf_json["has_render"] = true;
    perf_json["cuda_graph"] = lp->cuda_graph;
    perf_json["pdl"] = lp->pdl;
    perf_json["fusions"] = std::move(fusions_json);
    perf_json["text_evictions"] = lp->snapshot.text_evictions;
    perf_json["heap_parks"] = lp->snapshot.heap_parks;
    perf_json["warnings"] = lp->warnings;
    perf_json["notes"] = std::move(notes_json);
  }
  send_json(res, 200,
            {{"status", is_r ? "ok" : (s.draining.load(std::memory_order_acquire) ? "draining" : "loading")},
             {"ok", true}, {"ready", is_r}, {"version", TELA_VERSION}, {"abi_version", tela_abi_version()},
             {"gpu", s.backend.gpu_name}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb},
             {"vram_loaded", s.is_vram_loaded()},
             {"idle_unload_seconds", s.backend.idle_unload_ms > 0 ? (s.backend.idle_unload_ms / 1000) : 0},
             {"preload_codecs", eff_preload}, {"renders", s.renders.load(std::memory_order_relaxed)},
             {"jobs_queued", queued}, {"jobs_in_progress", running},
             {"perf", std::move(perf_json)},
             {"residency",
              {{"has_aux_stages", rs.has_aux_stages},
               {"preload_requested", has_live ? rs.preload_requested : s.backend.preload_codecs},
               {"aux_resident", rs.aux_resident},
               {"aux_tier", os::tier_name(rs.aux_tier)},
               {"host_resident_bytes", rs.host_resident_bytes},
               {"spill_bytes", rs.spill_bytes},
               {"aux_evictions", rs.aux_evictions},
               {"heap_parks", rs.heap_parks},
               {"degraded_reason", rs.degraded_reason ? rs.degraded_reason : ""}}}});
}

void handle_metrics(serve_detail::ServerCore& s, httplib::Response& res) {
  const auto [free_mb, total_mb] = s.backend.vram_mb ? s.backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
  (void)total_mb;
  const auto [queued, active] = s.count_active_jobs();
  const int r = (s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire)) ? 1 : 0;
  res.status = 200;
  res.set_content(std::format(
                      "# TYPE tela_ready gauge\ntela_ready {}\n# TYPE tela_jobs_queued gauge\ntela_jobs_queued {}\n"
                      "# TYPE tela_jobs_active gauge\ntela_jobs_active {}\n# TYPE tela_requests_total counter\ntela_requests_total {}\n"
                      "# TYPE tela_renders_total counter\ntela_renders_total {}\n# TYPE tela_vram_free_bytes gauge\ntela_vram_free_bytes {}\n",
                      r, queued, active, s.requests_total.load(std::memory_order_relaxed),
                      s.renders.load(std::memory_order_relaxed), free_mb << 20),
                  "text/plain; version=0.0.4; charset=utf-8");
}

void handle_models(const serve_detail::ServerCore& s, httplib::Response& res, std::string_view id_suffix) {
  const nlohmann::json list = s.backend.list_models ? s.backend.list_models() : scan_diffusion_models(active_roots(s), s.current_default_model());
  if (id_suffix.empty()) { send_json(res, 200, list); return; }
  if (const auto hit = find_model_entry(list, id_suffix)) { send_json(res, 200, *hit); return; }
  send_json(res, 404, openai_error(404, "model not found: " + std::string(id_suffix), "model", "model_not_found"));
}

void handle_refmods(const serve_detail::ServerCore& s, httplib::Response& res) {
  struct RefmodEntry {
    std::string id;
    std::uint64_t bytes = 0;
  };
  std::vector<RefmodEntry> entries;
  std::set<std::string> seen;
  for (const parse::ModelRoot& root : active_roots(s)) {
    if (root.dir.empty()) continue;
    const fs::path dir = root.dir / "refmods";
    std::error_code dir_ec;
    if (!fs::is_directory(dir, dir_ec) || dir_ec) continue;
    for (const auto& entry : fs::directory_iterator(dir, dir_ec)) {
      if (dir_ec) break;
      std::error_code f_ec;
      if (entry.is_symlink(f_ec) || f_ec) continue;
      if (!entry.is_regular_file(f_ec) || f_ec) continue;
      if (ascii_lower(parse::utf8_from_path(entry.path().extension())) != ".safetensors") continue;
      const std::string id = parse::utf8_from_path(entry.path().stem());
      if (id.empty() || id.find_first_of("/\\:") != std::string::npos || id == "." || id == "..") continue;
      if (!seen.insert(id).second) continue;
      std::error_code sz_ec;
      const std::uint64_t bytes = entry.file_size(sz_ec);
      entries.push_back({id, sz_ec ? 0 : bytes});
    }
  }
  std::sort(entries.begin(), entries.end(), [](const RefmodEntry& a, const RefmodEntry& b) { return a.id < b.id; });
  nlohmann::json data = nlohmann::json::array();
  for (const RefmodEntry& e : entries) data.push_back({{"id", e.id}, {"object", "refmod"}, {"bytes", e.bytes}});
  send_json(res, 200, {{"object", "list"}, {"data", std::move(data)}});
}

bool has_forbidden_modifier_char(std::string_view text) noexcept {
  for (unsigned char ch : text)
    if (ch < 0x20 || ch == 0x7F || ch == ':' || ch == '/' || ch == '\\') return true;
  return false;
}

std::string resolve_ref_json_item(const nlohmann::json& item, const char* field, const MediaResolver& resolver,
                                  const char* default_ext) {
  if (item.is_string()) return resolver.resolve_media(field, item.get<std::string>(), default_ext);
  if (!item.is_object()) throw BadRequest("'" + std::string(field) + "' entries must be strings or objects", field);
  if (!item.contains("data") || !item["data"].is_string())
    throw BadRequest("'" + std::string(field) + "' object requires string 'data'", field);
  std::string out = resolver.resolve_media(field, item["data"].get<std::string>(), default_ext);
  if (item.contains("size") && !item["size"].is_null()) {
    if (!item["size"].is_string()) throw BadRequest("'size' in ref object must be a string", field);
    const std::string sz = std::string(parse::trim(item["size"].get<std::string>()));
    if (!sz.empty()) {
      if (has_forbidden_modifier_char(sz)) throw BadRequest("invalid 'size' modifier in ref object", field);
      const std::string low = ascii_lower(sz);
      if (low != "match" && low != "max" && !parse_size(sz))
        throw BadRequest("invalid 'size' modifier '" + sz + "' in ref object", field);
      out += ":" + sz;
    }
  }
  if (item.contains("window") && !item["window"].is_null()) {
    if (!item["window"].is_string()) throw BadRequest("'window' in ref object must be a string", field);
    std::string w = std::string(parse::trim(item["window"].get<std::string>()));
    if (!w.empty()) {
      if (has_forbidden_modifier_char(w)) throw BadRequest("invalid 'window' modifier in ref object", field);
      if (w.front() == 'w' || w.front() == 'W') w.erase(0, 1);
      for (std::size_t pos = 0; (pos = w.find("..", pos)) != std::string::npos;) w.replace(pos, 2, "-");
      if (w.empty() || w.find_first_not_of("0123456789,-") != std::string::npos)
        throw BadRequest("invalid 'window' modifier in ref object", field);
      out += ":w" + w;
    }
  }
  if (item.contains("prompt_only") && !item["prompt_only"].is_null()) {
    if (!item["prompt_only"].is_boolean()) throw BadRequest("'prompt_only' in ref object must be boolean", field);
    if (item["prompt_only"].get<bool>()) out += ":prompt";
  }
  return out;
}

void extract_typed_refs_and_inpaint_mask(nlohmann::json& j, RenderSpec& spec, const MediaResolver& resolver,
                                         std::string& mask_path_out, std::string& mask_suffix_out) {
  const std::pair<const char*, const char*> ref_fields[] = {
      {"refs", ".png"}, {"images", ".png"}, {"videos", ".mp4"}, {"audios", ".wav"}};
  for (const auto& [field, ext] : ref_fields) {
    if (!j.contains(field) || j[field].is_null()) continue;
    const auto& v = j[field];
    if (v.is_array()) {
      for (const auto& item : v) spec.refs.push_back(resolve_ref_json_item(item, field, resolver, ext));
    } else if (v.is_string() || v.is_object()) {
      spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ext));
    } else {
      throw BadRequest("'" + std::string(field) + "' must be a string, object, or array", field);
    }
    j.erase(field);
  }
  if (j.contains("mask") && !j["mask"].is_null()) {
    if (!j["mask"].is_string()) throw BadRequest("'mask' must be a string", "mask");
    mask_path_out = resolver.resolve_media("mask", j["mask"].get<std::string>(), ".png");
    j.erase("mask");
  }
  bool mask_invert = false;
  int mask_grow = 0, mask_feather = 0;
  constexpr int k_max_mask_px = 256;
  const auto parse_mask_px = [&](const char* key) -> int {
    if (!j.contains(key) || j[key].is_null()) return 0;
    const int px = read_json_int_in_range(j[key], key, 0, k_max_mask_px);
    j.erase(key);
    return px;
  };
  if (j.contains("mask_invert") && !j["mask_invert"].is_null()) {
    if (!j["mask_invert"].is_boolean()) throw BadRequest("'mask_invert' must be boolean", "mask_invert");
    mask_invert = j["mask_invert"].get<bool>();
    j.erase("mask_invert");
  }
  mask_grow = parse_mask_px("mask_grow");
  mask_feather = parse_mask_px("mask_feather");
  std::string mask_suffix;
  if (mask_invert) mask_suffix += ":invert";
  if (mask_grow > 0) mask_suffix += ":grow=" + std::to_string(mask_grow);
  if (mask_feather > 0) mask_suffix += ":feather=" + std::to_string(mask_feather);

  const bool has_inpaint_mask = j.contains("inpaint_mask") && !j["inpaint_mask"].is_null();
  const bool has_existing_mask = !mask_path_out.empty();
  if (has_inpaint_mask && has_existing_mask)
    throw BadRequest("cannot pass both 'mask' and 'inpaint_mask'", "inpaint_mask");
  if (!mask_suffix.empty() && !has_inpaint_mask && !has_existing_mask)
    throw BadRequest("mask_invert/mask_grow/mask_feather require 'mask' or 'inpaint_mask'", "inpaint_mask");

  if (has_inpaint_mask) {
    if (!j["inpaint_mask"].is_string()) throw BadRequest("'inpaint_mask' must be a string", "inpaint_mask");
    mask_path_out = resolver.resolve_media("inpaint_mask", j["inpaint_mask"].get<std::string>(), ".png");
    j.erase("inpaint_mask");
  }
  if (!mask_suffix.empty()) mask_suffix_out = std::move(mask_suffix);
}

struct ParsedImageRequest {
  RenderSpec spec;
  std::string response_format = "b64_json", output_format = "png", mask_path, mask_suffix;
  const engine::Family* family = nullptr;
  std::optional<engine::ModelSpec> mspec;
  int count = 1;
};

void assign_multipart_mask(std::string& dst, std::string value, std::string_view param) {
  if (!dst.empty()) throw BadRequest("cannot pass both 'mask' and 'inpaint_mask'", std::string(param));
  dst = std::move(value);
}

void resolve_model_or_default(const serve_detail::ServerCore& s, std::optional<std::string_view> requested,
                              std::string_view fallback_model, std::string& dst_model,
                              const engine::Family*& family, std::optional<engine::ModelSpec>& mspec) {
  if (requested && !requested->empty()) {
    dst_model = resolve_verified_model(s, *requested, &family, &mspec);
    return;
  }
  if (!fallback_model.empty()) {
    dst_model = resolve_verified_model(s, fallback_model, &family, &mspec);
    return;
  }
  family = resolve_family_for(s, s.current_default_model());
  if (s.backend.resolve_spec) mspec = s.backend.resolve_spec({});
}

void resolve_json_model(const serve_detail::ServerCore& s, nlohmann::json& j, std::string_view fallback_model,
                        std::string& dst_model, const engine::Family*& family,
                        std::optional<engine::ModelSpec>& mspec) {
  std::optional<std::string> req_model;
  if (j.contains("model") && !j["model"].is_null()) {
    if (!j["model"].is_string()) throw BadRequest("'model' must be a string", "model");
    req_model = j["model"].get<std::string>();
    j.erase("model");
  }
  resolve_model_or_default(s, req_model ? std::optional<std::string_view>(*req_model) : std::nullopt, fallback_model,
                           dst_model, family, mspec);
}

void preflight_validate_spec(const RenderSpec& spec, const engine::Family* family,
                             const std::optional<engine::ModelSpec>& mspec) {
  const engine::ModelSpec* sp = mspec ? &*mspec : nullptr;
  std::vector<std::string> check_opts = spec.options;
  if (spec.cfg > 0.0f) check_opts.push_back("cfg=" + std::format("{:g}", spec.cfg));
  if (!spec.prompt_neg.empty()) check_opts.push_back("prompt-neg=" + spec.prompt_neg);
  if (const RefBundle parsed_refs = parse_refs(spec.refs); parsed_refs.has_prompt_refs())
    check_opts.push_back("prompt-refs=" + prompt_refs_value(parsed_refs));
  preflight_validate_options(check_opts, family, sp);

  if (family && std::string_view(family->name) == "h3" && !(sp && sp->is_upscaler)) {
    std::vector<std::string_view> views(check_opts.begin(), check_opts.end());
    const engine::Options parsed = engine::parse(views);
    const float eff_cfg = spec.cfg > 0.0f ? spec.cfg : parsed.cfg_scale;
    const std::string_view eff_prompt_neg = !spec.prompt_neg.empty() ? std::string_view(spec.prompt_neg)
                                                                     : std::string_view(parsed.prompt_neg);
    if (eff_cfg > 1.0f && parse::trim(eff_prompt_neg).empty())
      throw BadRequest("cfg: --cfg > 1.0 requires a non-empty --prompt-neg (negative prompt)", "prompt_neg", 400,
                       "invalid_value");
  }
}

void parse_image_multipart(serve_detail::ServerCore& s, const httplib::Request& req, const MediaResolver& resolver,
                           ParsedImageRequest& out) {
  resolve_model_or_default(s, find_multipart_field_ci(req.form.fields, "model"), {}, out.spec.model, out.family, out.mspec);
  std::optional<std::string> size_val, width_val, height_val;
  bool has_prompt = false;
  for (const auto& [k, field] : req.form.fields) {
    const std::string norm = ascii_lower(k);
    if (norm == "model" || is_openai_ignored_image_key(norm)) continue;
    if (norm == "prompt") {
      apply_spec_field(out.spec, "prompt", field.content, SpecPolicy::http_upload, out.family, &resolver);
      has_prompt = true;
    } else if (norm == "size") size_val = field.content;
    else if (norm == "width") width_val = field.content;
    else if (norm == "height") height_val = field.content;
    else if (norm == "n") {
      if (!read_integer(field.content, out.count) || out.count < 1 || out.count > 10)
        throw BadRequest("'n' must be in 1..10", "n");
    } else if (norm == "response_format") out.response_format = ascii_lower(field.content);
    else if (norm == "output_format") out.output_format = ascii_lower(field.content);
    else if (norm == "output_compression") {
      int c = 0;
      if (!read_integer(field.content, c) || c < 0 || c > 100)
        throw BadRequest("'output_compression' must be in 0..100", "output_compression");
      out.spec.output_compression = c;
    } else if (norm == "stream") {
      if (parse::toggle("stream", ascii_lower(field.content))) throw BadRequest("stream=true is not supported", "stream");
    } else if (is_image_ref_field(norm)) {
      out.spec.refs.push_back(materialize_or_resolve_field(resolver, field, k, ".png"));
    } else if (norm == "mask" || norm == "inpaint_mask") {
      assign_multipart_mask(out.mask_path, materialize_or_resolve_field(resolver, field, k, ".png"), k);
    } else if (norm == "options" || norm == "options[]") {
      apply_multipart_options(out.spec, field.content, out.family, resolver);
    } else if (const engine::OptionDef* def = find_known_option(option_key(k), out.family);
               def && def->http == engine::HttpPolicy::upload_only && is_binary_field(field)) {
      apply_multipart_upload_option(out.spec, resolver, k, field.content, {}, field_content_type(field), out.family);
    } else {
      apply_spec_field(out.spec, k, field.content, SpecPolicy::http_upload, out.family, &resolver);
    }
  }
  (void)validate_http_upscaler_and_prompt(s, out.spec, out.mspec, out.family, has_prompt, false, false);
  apply_http_geometry(out.spec, size_val, width_val, height_val, out.family, resolver);
  for (const auto& [k, f] : req.form.files) {
    const std::string norm = ascii_lower(k);
    if (is_image_ref_field(norm)) {
      out.spec.refs.push_back(resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png"));
    } else if (norm == "mask" || norm == "inpaint_mask") {
      assign_multipart_mask(out.mask_path, resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png"), k);
    } else {
      apply_multipart_upload_option(out.spec, resolver, k, f.content, f.filename, f.content_type, out.family);
    }
  }
}

void parse_image_json(serve_detail::ServerCore& s, const httplib::Request& req, const MediaResolver& resolver,
                      bool is_edit, ParsedImageRequest& out) {
  nlohmann::json j = parse_json_object(req.body);
  resolve_json_model(s, j, {}, out.spec.model, out.family, out.mspec);
  auto take_str = [&](const char* k, std::string& dst) {
    if (!j.contains(k) || j[k].is_null()) return;
    if (!j[k].is_string()) throw BadRequest("'" + std::string(k) + "' must be a string", k);
    dst = ascii_lower(j[k].get<std::string>());
    j.erase(k);
  };
  if (j.contains("n") && !j["n"].is_null()) {
    out.count = read_json_int_in_range(j["n"], "n", 1, 10);
    j.erase("n");
  }
  if (j.contains("stream") && !j["stream"].is_null()) {
    if (!j["stream"].is_boolean() || j["stream"].get<bool>()) throw BadRequest("stream=true is not supported", "stream");
    j.erase("stream");
  }
  if (j.contains("output_compression") && !j["output_compression"].is_null()) {
    out.spec.output_compression = read_json_int_in_range(j["output_compression"], "output_compression", 0, 100);
    j.erase("output_compression");
  }
  take_str("response_format", out.response_format);
  take_str("output_format", out.output_format);
  for (const char* k : k_openai_ignored_image_keys) j.erase(k);
  if (is_edit) {
    for (const char* field : {"image", "images"}) {
      if (!j.contains(field) || j[field].is_null()) continue;
      const auto& v = j[field];
      if (v.is_string() || v.is_object()) out.spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ".png"));
      else if (v.is_array()) {
        for (const auto& item : v) out.spec.refs.push_back(resolve_ref_json_item(item, field, resolver, ".png"));
      } else throw BadRequest("'" + std::string(field) + "' must be a string, object, or array", field);
      j.erase(field);
    }
  }
  std::optional<std::string> size_val, width_val, height_val;
  extract_typed_refs_and_inpaint_mask(j, out.spec, resolver, out.mask_path, out.mask_suffix);
  extract_json_geometry(j, size_val, width_val, height_val);
  parse_spec_json(j, out.spec, SpecPolicy::http_upload, out.family, &resolver, false);
  (void)validate_http_upscaler_and_prompt(s, out.spec, out.mspec, out.family, !out.spec.prompt.empty(), false, true);
  apply_http_geometry(out.spec, size_val, width_val, height_val, out.family, resolver);
}

void handle_image(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, bool is_edit) {
  check_serving_ready(s);
  ScopedTempFiles temps;
  const MediaResolver resolver = make_resolver(s, temps);
  ParsedImageRequest parsed;
  if (req.is_multipart_form_data()) {
    if (!is_edit) throw BadRequest("multipart/form-data is only supported on /v1/images/edits");
    parse_image_multipart(s, req, resolver, parsed);
  } else {
    parse_image_json(s, req, resolver, is_edit, parsed);
  }

  const engine::OptionDef* edit_canvas_def = find_known_role(engine::OptionRole::edit_canvas, parsed.family);
  const bool has_edit_canvas = edit_canvas_def && has_option_key(parsed.spec.options, edit_canvas_def->key);
  if (is_edit && parsed.spec.refs.empty() && !has_edit_canvas)
    throw BadRequest(req.is_multipart_form_data() ? "missing required 'image' file upload" : "missing required 'image' input", "image");
  if (parsed.response_format != "b64_json" && parsed.response_format != "url")
    throw BadRequest("'response_format' must be b64_json or url", "response_format");
  if (parsed.output_format == "jpg") parsed.output_format = "jpeg";
  if (parsed.output_format != "png" && parsed.output_format != "jpeg" && parsed.output_format != "webp")
    throw BadRequest("'output_format' must be png, jpeg, or webp", "output_format");
  if (!dub_source_video(parsed.spec.options).empty())
    throw BadRequest("--dub requires a video endpoint", "dub");

  wire_mask(s, parsed.spec, parsed.mask_path, temps, parsed.family, parsed.mask_suffix, is_edit);
  parsed.spec.frames = 1;
  validate_spec_geometry(parsed.spec);
  preflight_validate_spec(parsed.spec, parsed.family, parsed.mspec);
  if (!s.backend.render) throw std::runtime_error("render backend not configured");

  const std::string ext = (parsed.output_format == "jpeg") ? ".jpg" : (parsed.output_format == "webp" ? ".webp" : ".png");
  const std::string ctype =
      (parsed.output_format == "jpeg") ? "image/jpeg" : (parsed.output_format == "webp" ? "image/webp" : "image/png");
  const std::string url_base = parsed.response_format == "url" ? safe_url_base(req) : std::string{};
  const std::uint64_t base_seed = parsed.spec.seed;

  std::vector<std::pair<std::string, std::shared_ptr<ArtifactFile>>> staged;
  staged.reserve(static_cast<std::size_t>(parsed.count));
  nlohmann::json data = nlohmann::json::array();
  int out_w = 0, out_h = 0;

  serve_detail::SyncRenderGuard image_render_guard(s);
  for (int i = 0; i < parsed.count; ++i) {
    if (s.draining.load(std::memory_order_acquire))
      throw BadRequest("server is shutting down", std::nullopt, 503, "service_unavailable");
    RenderSpec item_spec = parsed.spec;
    if (base_seed == 0) {
      item_spec.seed = random_seed();
    } else {
      std::uint64_t derived = base_seed + static_cast<std::uint64_t>(i);
      if (derived < base_seed) ++derived;
      item_spec.seed = derived;
    }
    const std::string img_id = next_id(s, "img");
    const fs::path out_path = s.work_dir / (img_id + ext);
    item_spec.out = out_path.string();
    auto out_art = std::make_shared<ArtifactFile>(out_path);
    const RenderResult rr = s.backend.render(item_spec, {});
    image_render_guard.mark_succeeded();
    s.renders.fetch_add(1, std::memory_order_relaxed);
    out_w = rr.width, out_h = rr.height;
    std::error_code sz_ec;
    out_art->bytes = fs::file_size(out_path, sz_ec);
    if (parsed.response_format == "url") {
      staged.emplace_back(img_id, std::move(out_art));
      data.push_back({{"url", url_base + "/v1/images/" + img_id + "/content"}});
    } else {
      data.push_back({{"b64_json", base64::encode(read_file_bytes(out_path))}});
    }
  }
  for (auto& [img_id, art] : staged) s.store_image_artifact(img_id, std::move(art), ctype);
  const std::string resolved_model = parsed.spec.model.empty() ? s.current_default_model() : parsed.spec.model;
  send_json(res, 200, {{"created", unix_now()}, {"model", resolved_model}, {"data", std::move(data)},
                       {"background", "opaque"}, {"output_format", parsed.output_format},
                       {"size", std::to_string(out_w) + "x" + std::to_string(out_h)}});
}

struct ParsedVideoRequest {
  const engine::Family* family = nullptr;
  std::optional<engine::ModelSpec> mspec;
  std::optional<std::string> size_val, width_val, height_val;
  std::string mask_path, mask_suffix;
  std::vector<ShotEntry> shots;
  bool has_preview = false;
  bool standalone_up = false;
};

void parse_video_multipart(serve_detail::ServerCore& s, const httplib::Request& req, const MediaResolver& resolver,
                           std::string_view fallback_model, RenderSpec& spec, ParsedVideoRequest& out) {
  resolve_model_or_default(s, find_multipart_field_ci(req.form.fields, "model"), fallback_model, spec.model, out.family,
                           out.mspec);
  bool has_prompt = false;
  for (const auto& [k, field] : req.form.fields) {
    const std::string norm = ascii_lower(k);
    if (norm == "model") continue;
    if (norm == "prompt") {
      apply_spec_field(spec, "prompt", field.content, SpecPolicy::http_upload, out.family, &resolver);
      has_prompt = true;
    } else if (norm == "shots") {
      out.shots = load_shots_json(field.content, SpecPolicy::http_upload, out.family, &resolver);
    } else if (norm == "preview") {
      spec.preview = validate_http_preview(field.content);
      out.has_preview = true;
    } else if (norm == "preview_frames") {
      if (!read_integer(field.content, spec.preview_frames) || spec.preview_frames < 1 ||
          spec.preview_frames > k_serve_preview_max_frames)
        throw BadRequest("'preview_frames' must be an integer in 1..8", "preview_frames");
    } else if (norm == "size") out.size_val = field.content;
    else if (norm == "width") out.width_val = field.content;
    else if (norm == "height") out.height_val = field.content;
    else if (norm == "input_reference[image_url]") {
      spec.refs.push_back(resolver.resolve_media("input_reference", field.content, ".png"));
    } else if (norm == "input_reference[file_id]") {
      throw BadRequest("Files API 'file_id' is not supported for 'input_reference'; pass a data URI or multipart upload",
                       "input_reference", 400, "invalid_value");
    } else if (const auto ext = video_ref_fallback_ext(norm)) {
      spec.refs.push_back(materialize_or_resolve_field(resolver, field, k, *ext));
    } else if (norm == "mask" || norm == "inpaint_mask") {
      if (norm == "mask" && field.content.size() <= 4 && !is_binary_field(field) &&
          (ascii_lower(field.content) == "off" || ascii_lower(field.content) == "none")) {
        apply_spec_field(spec, k, field.content, SpecPolicy::http_upload, out.family, &resolver);
      } else {
        assign_multipart_mask(out.mask_path, materialize_or_resolve_field(resolver, field, k, ".png"), k);
      }
    } else if (norm == "options" || norm == "options[]") {
      apply_multipart_options(spec, field.content, out.family, resolver);
    } else if (const engine::OptionDef* def = find_known_option(option_key(k), out.family);
               def && def->http == engine::HttpPolicy::upload_only && is_binary_field(field)) {
      apply_multipart_upload_option(spec, resolver, k, field.content, {}, field_content_type(field), out.family);
    } else {
      apply_spec_field(spec, k, field.content, SpecPolicy::http_upload, out.family, &resolver);
    }
  }
  out.standalone_up =
      validate_http_upscaler_and_prompt(s, spec, out.mspec, out.family, has_prompt || !out.shots.empty(), true, false);
  apply_http_geometry(spec, out.size_val, out.width_val, out.height_val, out.family, resolver);
  for (const auto& [k, f] : req.form.files) {
    const std::string norm = ascii_lower(k);
    if (const auto ext = video_ref_fallback_ext(norm)) {
      spec.refs.push_back(resolver.materialize_upload(k, f.content, f.filename, f.content_type, *ext));
    } else if (norm == "mask" || norm == "inpaint_mask") {
      assign_multipart_mask(out.mask_path, resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png"), k);
    } else {
      apply_multipart_upload_option(spec, resolver, k, f.content, f.filename, f.content_type, out.family);
    }
  }
}

void parse_video_json(serve_detail::ServerCore& s, const httplib::Request& req, const MediaResolver& resolver,
                      std::string_view fallback_model, RenderSpec& spec, ParsedVideoRequest& out) {
  nlohmann::json j = parse_json_object(req.body);
  resolve_json_model(s, j, fallback_model, spec.model, out.family, out.mspec);
  if (j.contains("input_reference") && !j["input_reference"].is_null()) {
    const auto& ir = j["input_reference"];
    if (ir.is_string()) {
      spec.refs.push_back(resolver.resolve_media("input_reference", ir.get<std::string>(), ".png"));
    } else if (ir.is_object()) {
      if (ir.contains("file_id") && !ir["file_id"].is_null())
        throw BadRequest("Files API 'file_id' is not supported for 'input_reference'; pass 'image_url' or multipart upload",
                         "input_reference", 400, "invalid_value");
      if (!ir.contains("image_url") || !ir["image_url"].is_string())
        throw BadRequest("'input_reference' object requires string 'image_url'", "input_reference", 400, "invalid_value");
      spec.refs.push_back(resolver.resolve_media("input_reference", ir["image_url"].get<std::string>(), ".png"));
    } else {
      throw BadRequest("'input_reference' must be a string or object", "input_reference");
    }
    j.erase("input_reference");
  }
  if (j.contains("shots") && !j["shots"].is_null()) {
    out.shots = parse_shots_array(j["shots"], SpecPolicy::http_upload, out.family, &resolver);
    j.erase("shots");
  }
  if (j.contains("preview") && !j["preview"].is_null()) {
    const auto& pv = j["preview"];
    if (pv.is_boolean()) {
      spec.preview = pv.get<bool>() ? "on" : "off";
    } else if (pv.is_string()) {
      spec.preview = validate_http_preview(pv.get<std::string>());
    } else {
      throw BadRequest("'preview' must be a boolean or string", "preview");
    }
    out.has_preview = true;
    j.erase("preview");
  }
  if (j.contains("preview_frames")) {
    spec.preview_frames = read_json_int_in_range(j["preview_frames"], "preview_frames", 1, k_serve_preview_max_frames);
    j.erase("preview_frames");
  }
  extract_typed_refs_and_inpaint_mask(j, spec, resolver, out.mask_path, out.mask_suffix);
  extract_json_geometry(j, out.size_val, out.width_val, out.height_val);
  parse_spec_json(j, spec, SpecPolicy::http_upload, out.family, &resolver, false);
  out.standalone_up =
      validate_http_upscaler_and_prompt(s, spec, out.mspec, out.family, !spec.prompt.empty() || !out.shots.empty(),
                                        true, true);
  apply_http_geometry(spec, out.size_val, out.width_val, out.height_val, out.family, resolver);
}

void handle_video_create(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res,
                         std::string_view remix_from = {}) {
  check_serving_ready(s);
  auto rec = std::make_shared<VideoRecord>();
  const MediaResolver resolver = make_resolver(s, rec->temp_inputs);

  serve_detail::RemixSource remix_src;
  if (!remix_from.empty()) {
    remix_src = s.get_video_remix_source(std::string(remix_from));
    if (remix_src.status == serve_detail::ArtifactLookup::Status::not_found)
      throw BadRequest("video job not found: " + std::string(remix_from), "video_id", 404, "not_found");
    if (remix_src.status != serve_detail::ArtifactLookup::Status::ok || !remix_src.file)
      throw BadRequest("video job must be completed before remixing", "video_id", 400, "invalid_value");
    rec->remixed_from_video_id = std::string(remix_from);
  }

  ParsedVideoRequest parsed;
  if (req.is_multipart_form_data())
    parse_video_multipart(s, req, resolver, remix_src.model, rec->spec, parsed);
  else
    parse_video_json(s, req, resolver, remix_src.model, rec->spec, parsed);

  if (!remix_from.empty()) {
    if (!parsed.size_val && !parsed.width_val && !parsed.height_val &&
        !has_option_key(rec->spec.options, "megapixels")) {
      if (!remix_src.size.empty())
        apply_spec_field(rec->spec, "size", remix_src.size, SpecPolicy::http_upload, parsed.family, &resolver);
      else
        rec->spec.width = remix_src.width, rec->spec.height = remix_src.height;
    }
    if (rec->spec.frames == 0 && !rec->spec.seconds) {
      rec->spec.frames = remix_src.frames;
      rec->spec.seconds = remix_src.seconds;
    }
    if (!parsed.has_preview && !remix_src.preview.empty()) rec->spec.preview = remix_src.preview;
  }
  wire_mask(s, rec->spec, parsed.mask_path, rec->temp_inputs, parsed.family, parsed.mask_suffix, false);

  const std::string def_model = s.current_default_model();
  if (!parsed.standalone_up && parsed.mspec && !parsed.mspec->supports_video)
    throw BadRequest("model '" + (rec->spec.model.empty() ? def_model : rec->spec.model) + "' does not support video", "model");
  const double fps =
      (parsed.mspec && parsed.mspec->default_fps > 0.f) ? double(parsed.mspec->default_fps) : double(k_default_video_fps);
  rec->fps = fps;
  if (rec->spec.frames == 0 && rec->spec.seconds)
    rec->spec.frames = std::max(1, int(std::nearbyint(*rec->spec.seconds * fps)));
  validate_spec_geometry(rec->spec);
  preflight_validate_spec(rec->spec, parsed.family, parsed.mspec);
  if (!parsed.shots.empty()) {
    if (!remix_from.empty()) throw BadRequest("shots cannot be combined with remix", "shots");
    if (!rec->spec.prompt.empty()) throw BadRequest("shots cannot be combined with prompt", "shots");
    engine::ModelSpec standalone_spec{};
    standalone_spec.is_upscaler = true;
    const engine::ModelSpec* eff_sp = parsed.mspec ? &*parsed.mspec : (parsed.standalone_up ? &standalone_spec : nullptr);
    validate_shots_upfront(rec->spec, parse_refs(rec->spec.refs), parsed.shots, SpecPolicy::http_upload, parsed.family,
                           eff_sp);
    rec->shots = std::move(parsed.shots);
    rec->family = parsed.family;
  }

  if (!remix_from.empty()) {
    const std::uint64_t n = s.seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const fs::path copied = s.work_dir / ("in_" + std::to_string(n) + "_" + std::to_string(random_seed()) + ".mp4");
    rec->temp_inputs.paths.push_back(copied);
    std::error_code cp_ec;
    fs::copy_file(remix_src.file->path, copied, fs::copy_options::overwrite_existing, cp_ec);
    if (cp_ec) throw std::runtime_error("cannot copy source video for remix: " + cp_ec.message());
    rec->spec.refs.insert(rec->spec.refs.begin(), copied.string());
  }

  rec->id = next_id(s, "vid");
  rec->model = rec->spec.model.empty() ? def_model : rec->spec.model;
  rec->size_label = !rec->spec.size.empty()
                        ? rec->spec.size
                        : (rec->spec.width > 0 ? std::to_string(rec->spec.width) + "x" + std::to_string(rec->spec.height)
                                               : std::string(k_default_video_size));
  rec->created_at = unix_now();
  rec->output_path = s.work_dir / (rec->id + ".mp4");
  rec->spec.out = rec->output_path.string();

  const auto reply = s.enqueue_video(rec);
  if (!reply) {
    res.set_header("Retry-After", "5");
    throw BadRequest("video job queue is full", std::nullopt, 503, "service_unavailable");
  }
  send_json(res, 202, *reply);
}

void handle_video_list(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  int limit = 20;
  if (req.has_param("limit") && (!read_integer(req.get_param_value("limit"), limit) || limit < 1 || limit > 100))
    throw BadRequest("'limit' must be an integer in 1..100", "limit");
  const std::string after = req.has_param("after") ? req.get_param_value("after") : std::string{};
  const std::string order = req.has_param("order") ? ascii_lower(req.get_param_value("order")) : std::string("desc");
  if (order != "asc" && order != "desc") throw BadRequest("'order' must be asc or desc", "order");

  std::vector<nlohmann::json> ordered = s.list_videos(order == "asc");
  std::size_t start = after.empty() ? 0 : ordered.size();
  for (std::size_t i = 0; !after.empty() && i < ordered.size(); ++i)
    if (ordered[i]["id"].get_ref<const std::string&>() == after) { start = i + 1; break; }
  nlohmann::json data = nlohmann::json::array();
  const std::size_t end = std::min<std::size_t>(ordered.size(), start + static_cast<std::size_t>(limit));
  for (std::size_t i = start; i < end; ++i) data.push_back(std::move(ordered[i]));
  send_json(res, 200, {{"object", "list"}, {"data", data},
                       {"first_id", data.empty() ? nlohmann::json(nullptr) : data.front()["id"]},
                       {"last_id", data.empty() ? nlohmann::json(nullptr) : data.back()["id"]},
                       {"has_more", end < ordered.size()}});
}

void handle_legacy_render(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  if (!s.backend.allow_legacy_render) {
    send_json(res, 404, openai_error(404, "legacy POST /render is disabled (pass --allow-legacy-render to enable)"));
    return;
  }
  check_serving_ready(s);
  warn("serve", "POST /render is deprecated; use /v1/videos or /v1/images/generations");
  res.set_header("Deprecation", "true");
  try {
    RenderSpec spec;
    ScopedTempFiles temps;
    const MediaResolver resolver = make_resolver(s, temps, true);
    parse_spec_json(parse_json_object(req.body), spec, SpecPolicy::local_fs, nullptr, &resolver, true);
    if (spec.out.empty()) throw BadRequest("missing required string field 'out'", "out");
    validate_spec_geometry(spec);
    if (!s.backend.render) throw std::runtime_error("render backend not configured");
    serve_detail::SyncRenderGuard legacy_guard(s);
    const RenderResult rr = s.backend.render(spec, {});
    legacy_guard.mark_succeeded();
    s.renders.fetch_add(1, std::memory_order_relaxed);
    send_json(res, 200, {{"ok", true}, {"out", rr.out}, {"frames", rr.frames}, {"width", rr.width}, {"height", rr.height},
                         {"wall_ms", rr.wall_ms}, {"dit_ms", rr.dit_ms}, {"encode_ms", rr.encode_ms},
                         {"decode_ms", rr.decode_ms}, {"io_ms", rr.io_ms}, {"cache_hit", rr.cache_hit}});
  } catch (const BadRequest& e) {
    send_json(res, e.status, {{"ok", false}, {"error", e.what()}});
  } catch (const std::exception& e) {
    send_json(res, 500, {{"ok", false}, {"error", e.what()}});
  }
}

std::optional<std::string> allowed_methods_for(const serve_detail::ServerCore& s, std::string_view p) {
  if (p == "/livez" || p == "/readyz" || p == "/health" || p == "/metrics" || p == "/v1/models" ||
      p == "/v1/refmods" || single_segment_suffix(p, "/v1/models/") ||
      single_segment_between(p, "/v1/images/", "/content") ||
      single_segment_between(p, "/v1/videos/", "/content") ||
      single_segment_between(p, "/v1/videos/", "/preview") ||
      single_segment_between(p, "/v1/videos/", "/events"))
    return "GET";
  if (p == "/free" || (p == "/render" && s.backend.allow_legacy_render) || p == "/v1/images/generations" ||
      p == "/v1/images/edits" || single_segment_between(p, "/v1/videos/", "/remix"))
    return "POST";
  if (p == "/v1/videos") return "GET, POST";
  if (single_segment_suffix(p, "/v1/videos/")) return "GET, DELETE";
  return std::nullopt;
}

template <class Fn>
void dispatch_guarded(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, Fn&& fn) {
  const fetch::ScopedOffline no_fetch;
  const auto t0 = Clock::now();
  s.requests_total.fetch_add(1, std::memory_order_relaxed);
  apply_cors(s, res);
  std::string req_id;
  if (attach_request_id(s, req, res, req_id) && authorize(s, req, res, req.path)) {
    try { fn(); }
    catch (const BadRequest& e) { send_json(res, e.status, openai_error(e.status, e.what(), e.param, e.code)); }
    catch (const engine::ValidationError& e) {
      send_json(res, 400, openai_error(400, e.what(), e.param.empty() ? std::nullopt : std::optional<std::string>(e.param)));
    } catch (const std::exception& e) { send_json(res, 500, openai_error(500, e.what())); }
  }
  if (s.backend.log_format == "json") {
    const std::string line = nlohmann::json{{"ts", unix_now()}, {"req_id", req_id}, {"method", req.method},
                                            {"path", req.path}, {"status", res.status},
                                            {"wall_ms", std::round(since_ms(t0) * 100.0) / 100.0}}
                                 .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                             "\n";
    write_stderr_locked(line);
  }
}

void send_not_found_or_405(const serve_detail::ServerCore& s, httplib::Response& res, std::string_view method, std::string_view p) {
  if (const auto allow = allowed_methods_for(s, p)) {
    res.set_header("Allow", *allow);
    send_json(res, 405, openai_error(405, "method " + std::string(method) + " not allowed for " + std::string(p)));
    return;
  }
  send_json(res, 404, openai_error(404, "no route for " + std::string(method) + " " + std::string(p)));
}

void handle_get_route(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  const std::string& p = req.path;
  if (p == "/livez") { send_json(res, 200, {{"status", "ok"}, {"alive", true}}); return; }
  if (p == "/readyz") { handle_readyz(s, res); return; }
  if (p == "/health") { handle_health(s, res); return; }
  if (p == "/metrics") { handle_metrics(s, res); return; }
  if (p == "/v1/models") { handle_models(s, res, {}); return; }
  if (const auto id = single_segment_suffix(p, "/v1/models/")) { handle_models(s, res, *id); return; }
  if (p == "/v1/refmods") { handle_refmods(s, res); return; }
  if (const auto id_sv = single_segment_between(p, "/v1/images/", "/content")) {
    const std::string id(*id_sv);
    const auto art = s.find_image_artifact(id);
    if (!art || !art->file) send_json(res, 404, openai_error(404, "image artifact not found: " + id, "id"));
    else stream_artifact(res, art->file, art->content_type, art->file->path.filename().string());
    return;
  }
  if (p == "/v1/videos") { handle_video_list(s, req, res); return; }
  if (const auto id_sv = single_segment_between(p, "/v1/videos/", "/content")) {
    if (req.has_param("variant")) {
      const std::string v = ascii_lower(req.get_param_value("variant"));
      if (!v.empty() && v != "video") throw BadRequest("unsupported variant '" + v + "'", "variant");
    }
    const std::string id(*id_sv);
    auto lookup = s.get_video_artifact(id);
    switch (lookup.status) {
      case serve_detail::ArtifactLookup::Status::ok:
        stream_artifact(res, std::move(lookup.file), "video/mp4", id + ".mp4");
        break;
      case serve_detail::ArtifactLookup::Status::not_found:
        send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
        break;
      case serve_detail::ArtifactLookup::Status::failed:
        send_json(res, 400, openai_error(400, "video job failed; no content available", "id", "video_failed"));
        break;
      case serve_detail::ArtifactLookup::Status::not_ready:
        res.set_header("x-should-retry", "false");
        send_json(res, 409, openai_error(409, "video job is not completed yet", "id"));
        break;
    }
    return;
  }
  if (const auto id_sv = single_segment_between(p, "/v1/videos/", "/preview")) {
    const std::string id(*id_sv);
    const auto lookup = s.get_video_preview(id);
    switch (lookup.status) {
      case serve_detail::PreviewLookup::Status::ok:
        res.status = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_header("X-Tela-Preview-Step", std::to_string(lookup.frame.step));
        res.set_header("X-Tela-Preview-Steps", std::to_string(lookup.frame.steps));
        res.set_header("X-Tela-Preview-Seq", std::to_string(lookup.frame.seq));
        res.set_content(*lookup.frame.png, "image/png");
        break;
      case serve_detail::PreviewLookup::Status::not_found:
        send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
        break;
      case serve_detail::PreviewLookup::Status::finished:
        send_json(res, 404, openai_error(404, "preview is only available while a video job is in_progress", "id",
                                         "preview_unavailable"));
        break;
      case serve_detail::PreviewLookup::Status::not_ready:
        send_json(res, 404, openai_error(404, "no preview frame available yet", "id", "preview_not_ready"));
        break;
    }
    return;
  }
  if (const auto id_sv = single_segment_between(p, "/v1/videos/", "/events")) {
    s.handle_video_events(res, *id_sv);
    return;
  }
  if (const auto id_sv = single_segment_suffix(p, "/v1/videos/")) {
    const std::string id(*id_sv);
    if (const auto body = s.get_video_json(id)) {
      const std::string st = body->value("status", "");
      if (st == "queued" || st == "in_progress") res.set_header("openai-poll-after-ms", "1000");
      send_json(res, 200, *body);
    } else {
      send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
    }
    return;
  }
  send_not_found_or_405(s, res, "GET", p);
}

void handle_post_route(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  const std::string& p = req.path;
  if (p == "/free") {
    if (!s.backend.free_vram) { send_json(res, 500, openai_error(500, "free_vram unavailable")); return; }
    const auto [free_mb, total_mb] = s.free_vram_now();
    send_json(res, 200, {{"ok", true}, {"status", "ok"}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}});
    return;
  }
  if (p == "/v1/images/generations") { handle_image(s, req, res, false); return; }
  if (p == "/v1/images/edits") { handle_image(s, req, res, true); return; }
  if (p == "/v1/videos") { handle_video_create(s, req, res); return; }
  if (const auto id_sv = single_segment_between(p, "/v1/videos/", "/remix")) {
    handle_video_create(s, req, res, *id_sv);
    return;
  }
  if (p == "/render") { handle_legacy_render(s, req, res); return; }
  send_not_found_or_405(s, res, "POST", p);
}

void handle_delete_route(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  const std::string& p = req.path;
  if (const auto id_sv = single_segment_suffix(p, "/v1/videos/")) {
    const std::string id(*id_sv);
    switch (s.delete_video(id)) {
      case serve_detail::DeleteResult::ok:
        send_json(res, 200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
        break;
      case serve_detail::DeleteResult::not_found:
        send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
        break;
      case serve_detail::DeleteResult::conflict:
        res.set_header("x-should-retry", "false");
        send_json(res, 409, openai_error(409, "cannot delete a video job while in_progress", "id"));
        break;
    }
    return;
  }
  send_not_found_or_405(s, res, "DELETE", p);
}

}

void serve_detail::ServerCore::register_routes() {
  http.set_error_handler([this](const httplib::Request&, httplib::Response& res) {
    apply_cors(*this, res);
    if (res.body.empty()) send_json(res, res.status, openai_error(res.status, res.status == 413 ? "request payload too large" : "http error"));
  });
  http.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    apply_cors(*this, res);
    std::string req_id;
    if (attach_request_id(*this, req, res, req_id)) res.status = 204;
  });
  http.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] { handle_get_route(*this, req, res); });
  });
  http.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] { handle_post_route(*this, req, res); });
  });
  http.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] { handle_delete_route(*this, req, res); });
  });
}

}
