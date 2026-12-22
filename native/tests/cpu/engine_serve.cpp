#include "check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/options.h"
#include "render_spec.h"
#include "serve.h"
#include "serve/preview.h"
#include "shots.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace tela;
namespace fs = std::filesystem;
using check::require;

namespace {
bool has_ffmpeg() {
  try {
    os::Process proc({"ffmpeg", "-version"}, false, true);
    (void)proc.read_all();
    return proc.finish() == 0;
  } catch (...) {
    return false;
  }
}
}

namespace {

struct TempDir {
  fs::path dir;
  explicit TempDir(const std::string& tag)
      : dir(fs::temp_directory_path() /
            (tag + "_" + std::to_string(os::process_id()) + "_" + std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_bytes(const fs::path& p, std::string_view data) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed for " + p.string());
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  const int rc = std::fclose(fp);
  require(ok && rc == 0, "fwrite/fclose failed for " + p.string());
}

void write_test_rgba_png(const std::uint8_t* rgba, int width, int height, const fs::path& path) {
  auto push_be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 24)), out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu)), out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  };
  auto crc32 = [](const std::uint8_t* p, std::size_t n) {
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
  };
  const std::size_t stride = std::size_t(width) * 4;
  std::vector<std::uint8_t> raw;
  for (int y = 0; y < height; ++y) {
    raw.push_back(0);
    raw.insert(raw.end(), rgba + std::size_t(y) * stride, rgba + std::size_t(y + 1) * stride);
  }
  std::uint32_t s1 = 1, s2 = 0;
  for (std::uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
  std::vector<std::uint8_t> idat{'I', 'D', 'A', 'T', 0x78, 0x01, 0x01};
  const std::uint16_t len = static_cast<std::uint16_t>(raw.size()), nlen = static_cast<std::uint16_t>(~len);
  idat.insert(idat.end(), {static_cast<std::uint8_t>(len & 0xFFu), static_cast<std::uint8_t>(len >> 8),
                           static_cast<std::uint8_t>(nlen & 0xFFu), static_cast<std::uint8_t>(nlen >> 8)});
  idat.insert(idat.end(), raw.begin(), raw.end());
  push_be32(idat, (s2 << 16) | s1);
  std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::uint8_t ihdr[17] = {'I', 'H', 'D', 'R', 0, 0, 0, static_cast<std::uint8_t>(width),
                           0, 0, 0, static_cast<std::uint8_t>(height), 8, 6, 0, 0, 0};
  push_be32(png, 13u); png.insert(png.end(), ihdr, ihdr + 17); push_be32(png, crc32(ihdr, 17));
  push_be32(png, static_cast<std::uint32_t>(idat.size() - 4)); png.insert(png.end(), idat.begin(), idat.end());
  push_be32(png, crc32(idat.data(), idat.size()));
  push_be32(png, 0u); png.insert(png.end(), {'I', 'E', 'N', 'D'}); push_be32(png, 0xAE426082u);
  write_bytes(path, std::string_view(reinterpret_cast<const char*>(png.data()), png.size()));
}

void write_stub_safetensors(const fs::path& path, std::initializer_list<std::string_view> keys, std::size_t elems = 4) {
  std::vector<std::uint16_t> w(elems, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, static_cast<std::int64_t>(elems)},
                      reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(keys.size());
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
}

void assert_openai_error_envelope(int status, const std::string& body, std::string_view expected_type = {},
                                  std::string_view label = "") {
  const nlohmann::json j = nlohmann::json::parse(body);
  require(j.is_object() && j.contains("error") && j["error"].is_object(),
          std::string(label) + " missing error object (status=" + std::to_string(status) + ")");
  const auto& e = j["error"];
  require(e.contains("message") && e["message"].is_string() && !e["message"].get<std::string>().empty(),
          std::string(label) + " missing non-empty error.message");
  require(e.contains("type") && e["type"].is_string(), std::string(label) + " missing string error.type");
  if (!expected_type.empty())
    require(e["type"].get<std::string>() == expected_type,
            std::string(label) + " error.type mismatch: got " + e["type"].get<std::string>());
  require(e.contains("param") && (e["param"].is_string() || e["param"].is_null()),
          std::string(label) + " error.param must be string or null");
  require(e.contains("code") && (e["code"].is_string() || e["code"].is_null()),
          std::string(label) + " error.code MUST be string or null, never int: " + e.dump());
}

std::string raw_tcp_exchange(int port, std::string_view payload) {
  httplib::Error conn_err = httplib::Error::Success;
  const auto fd = httplib::detail::create_client_socket(
      "127.0.0.1", "", port, AF_INET, false, false, nullptr, 5, 0, 5, 0, 5, 0, "", conn_err);
  require(fd != INVALID_SOCKET, "raw TCP connect failed");
  struct CloseGuard {
    socket_t s;
    ~CloseGuard() noexcept { httplib::detail::close_socket(s); }
  } guard{fd};

  std::size_t off = 0;
  while (off < payload.size()) {
    const int chunk = static_cast<int>(std::min<std::size_t>(payload.size() - off, 65536u));
    const auto n = ::send(fd, payload.data() + off, chunk, 0);
    require(n > 0, "raw TCP send failed");
    off += static_cast<std::size_t>(n);
  }
  std::string out;
  char buf[4096];
  for (;;) {
    const auto n = ::recv(fd, buf, static_cast<int>(sizeof(buf)), 0);
    if (n <= 0) break;
    out.append(buf, static_cast<std::size_t>(n));
  }
  return out;
}

std::size_t count_dir_files(const fs::path& dir) {
  std::error_code ec;
  std::size_t n = 0;
  if (!fs::is_directory(dir, ec)) return 0;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    (void)entry;
    ++n;
  }
  return n;
}

void test_option_schema_completeness() {
  std::set<std::string_view> seen;
  for (const engine::OptionDef& def : engine::option_defs()) {
    require(!def.key.empty(), "engine OptionDef key non-empty");
    require(seen.insert(def.key).second, "duplicate engine OptionDef key: " + std::string(def.key));
    if (def.kind == engine::OptionKind::host_path)
      require(def.http == engine::HttpPolicy::deny, "host_path must deny HTTP: " + std::string(def.key));
    if (def.kind == engine::OptionKind::media_input)
      require(def.http == engine::HttpPolicy::upload_only, "media_input must be upload_only: " + std::string(def.key));
  }

  for (const engine::Family& fam : engine::families()) {
    require(fam.options != nullptr, "family must register OptionDef table: " + std::string(fam.name));
    std::set<std::string_view> fam_seen = seen;
    for (const engine::OptionDef& def : fam.options()) {
      require(!def.key.empty(), "family OptionDef key non-empty");
      require(fam_seen.insert(def.key).second, "duplicate OptionDef key across engine/family: " + std::string(def.key));
      if (def.kind == engine::OptionKind::host_path)
        require(def.http == engine::HttpPolicy::deny, "family host_path must deny HTTP: " + std::string(def.key));
      if (def.kind == engine::OptionKind::media_input)
        require(def.http == engine::HttpPolicy::upload_only,
                "family media_input must be upload_only: " + std::string(def.key));
    }
    if (std::string_view(fam.name) == "h3") {
      require(engine::find_option_by_role(engine::OptionRole::first_frame, &fam) != nullptr, "first_frame role present");
      require(engine::find_option_by_role(engine::OptionRole::last_frame, &fam) != nullptr, "last_frame role present");
      require(engine::find_option_by_role(engine::OptionRole::edit_canvas, &fam) != nullptr, "edit_canvas role present");
      require(engine::find_option_by_role(engine::OptionRole::edit_mask, &fam) != nullptr, "edit_mask role present");
    } else if (std::string_view(fam.name) == "vidu_s3") {
      require(engine::find_option_by_role(engine::OptionRole::prompt_source, &fam) != nullptr,
              "vidu_s3 prompt_source role present");
    }
  }

  TempDir tmp("tela_schema_policy");
  const fs::path presets_dir = tmp.dir / "presets";
  fs::create_directories(presets_dir);
  write_bytes(presets_dir / "default.txt",
              "checkpoint=default_h3.safetensors\nlora=pika_default.safetensors:1\nspark=on\n");

  cli::ServeOptionPolicy p1;
  cli::partition_startup_options({}, p1, presets_dir / "default.txt");
  p1.startup_checkpoint = "/m/default_h3.safetensors";
  p1.startup_family = "h3";
  const auto eff1 = cli::build_effective_options(p1, p1.startup_checkpoint, "h3", {});
  const auto has = [](const std::vector<std::string>& v, std::string_view needle) {
    return std::find(v.begin(), v.end(), needle) != v.end();
  };
  require(has(eff1, "lora=pika_default.safetensors:1") && has(eff1, "spark=on"),
          "P0-1: partition_startup_options preserves default.txt lora and spark");

  cli::ServeOptionPolicy p2;
  const std::vector<std::string> lora_override = {
      "checkpoint=/m/a.safetensors",
      "lora=none",
      "lora=custom.safetensors:0.8",
  };
  cli::partition_startup_options(lora_override, p2);
  p2.startup_checkpoint = "/m/a.safetensors";
  p2.startup_family = "h3";
  const auto eff2 = cli::build_effective_options(p2, p2.startup_checkpoint, "h3", {});
  std::vector<std::string_view> eff2_views(eff2.begin(), eff2.end());
  const model::Options parsed_eff2 = model::parse(engine::parse(eff2_views));
  require(parsed_eff2.loras.size() == 1 && parsed_eff2.loras[0].path == "custom.safetensors" &&
              parsed_eff2.loras[0].strength == 0.8f,
          "P0-2: --lora none --lora X preserves X after build_effective_options");

  cli::ServeOptionPolicy p3;
  const std::vector<std::string> iso_opts = {
      "checkpoint=/models/a_h3.safetensors",
      "vram-budget=12gb",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=ref_opsd.safetensors:0.5:ref",
  };
  cli::partition_startup_options(iso_opts, p3);
  p3.startup_checkpoint = "/models/a_h3.safetensors";
  p3.startup_family = "h3";
  const auto eff_other = cli::build_effective_options(p3, "/models/b_mock.safetensors", "mock_image",
                                                      std::vector<std::string>{"checkpoint=b_mock.safetensors", "steps=20"});
  require(has(eff_other, "vram-budget=12gb") && has(eff_other, "steps=20") && !has(eff_other, "spark=on") &&
              !has(eff_other, "quant=vae-video-dec=int8"),
          "family isolation strips H3 startup options on different family");
}

void test_canvas_upload_suffix() {
  const TempDir tmp("tela_canvas_suffix");
  cli::ScopedTempFiles temps;
  const cli::MediaResolver resolver{cli::SpecPolicy::http_upload, tmp.dir, &temps};
  const std::string uri = "data:application/x-safetensors;base64,YQ==";
  for (const char* filename : {"clip.safetensors", "clip.SAFETENSORS"})
    require(fs::path(resolver.materialize_upload("canvas", "a", filename, "application/octet-stream")).extension() ==
                ".safetensors", "canvas filename selects safetensors");
  for (const std::string& typed : {uri, std::string("data:Application/Vnd.Safetensors;version=1;base64,YQ==")})
    require(fs::path(resolver.resolve_media("canvas", typed)).extension() == ".safetensors", "canvas MIME selects safetensors");
  require(fs::path(resolver.resolve_media("canvas", "data:application/octet-stream;base64,YQ==")).extension() == ".png",
          "untyped canvas retains image fallback");
  for (const char* param : {"image", "ref", "mask", "input_reference"}) {
    require(fs::path(resolver.materialize_upload(param, "a", "clip.safetensors", "application/x-safetensors")).extension() ==
                ".png", "latent filename is scoped to canvas");
    require(fs::path(resolver.resolve_media(param, uri)).extension() == ".png", "latent MIME is scoped to canvas");
  }
}

void test_canvas_upload_preflight() {
  const TempDir tmp("tela_canvas_preflight");
  const fs::path path = tmp.dir / "still.safetensors";
  const std::vector<float> values(model::latent_channels * 2 * 2, -0.25f);
  const auto bytes = std::as_bytes(std::span(values));
  const std::pair<std::string, TensorView> tensor{"video", {Dtype::f32, {model::latent_channels, 1, 2, 2},
                                                            bytes.data(), bytes.size()}};
  write_safetensors(path, std::span(&tensor, 1));
  std::ifstream file(path, std::ios::binary);
  const std::string payload((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  std::atomic<int> renders{0};
  cli::RenderBackend backend;
  backend.work_dir = tmp.dir / "work";
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    ++renders;
    const fs::path uploaded = cli::find_option_value(spec.options, "canvas");
    require(uploaded.extension() == ".safetensors" && read_as<float>(Safetensors(uploaded), "video") == values,
            "backend receives the uploaded latent canvas");
    write_bytes(spec.out, "image");
    return {.out = spec.out};
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
  server.start();
  httplib::Client client("127.0.0.1", server.port());
  const httplib::UploadFormDataItems parts{{"prompt", "edit", {}, {}}, {"image", "rgb", "ref.png", "image/png"},
                                            {"canvas", payload, "clip.SAFETENSORS", "application/octet-stream"}};
  const auto multipart = client.Post("/v1/images/edits", parts);
  require(multipart && multipart->status == 200, "multipart canvas reaches the backend");

  nlohmann::json options = {"canvas=data:application/x-safetensors;base64," + cli::base64::encode(payload)};
  const auto post_options = [&] {
    return client.Post("/v1/images/generations", nlohmann::json{{"prompt", "edit"}, {"options", options}}.dump(),
                       "application/json");
  };
  const auto json = post_options();
  require(json && json->status == 200, "options canvas reaches the backend");
  options.push_back("mask=data:image/png;base64,YQ==");
  const auto bad = post_options();
  require(bad && bad->status == 400 && renders.load() == 2, "masked latent fails before render");
  const auto error = nlohmann::json::parse(bad->body).at("error");
  require(error.at("param") == "mask" && error.at("code") == "invalid_value", "preflight identifies the mask");
  options = {"canvas=data:image/png,invalid"};
  const auto malformed = post_options();
  require(malformed && malformed->status == 400 && nlohmann::json::parse(malformed->body)["error"]["param"] == "options",
          "malformed nested canvas retains the options error parameter");
}

void test_openai_error_envelope_and_wire_http() {
  TempDir tmp("tela_wire_http");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-ref2va-int4.safetensors",
                         {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});
  write_stub_safetensors(diff_dir / "unrelated_flux.safetensors", {"flux_double_blocks.0.weight"});

  const std::string bad_cors_err = check::error_of([&] {
    cli::RenderBackend bad;
    bad.cors_origin = "https://ok.example\r\nX-Injected: 1";
    cli::HttpServer srv(std::move(bad), "127.0.0.1", 0);
  });
  require(!bad_cors_err.empty(), "CRLF in cors_origin rejected at construction");

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);
  cli::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.cors_origin = "https://app.example.com";
  backend.max_body_mb = 1;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    write_bytes(spec.out, fake_png);
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.1, 0.0, 0.2, 0.1, 0.0, false, 1, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const auto m1 = cli_http.Get("/v1/models");
  const auto m2 = cli_http.Get("/v1/models");
  require(m1 && m1->status == 200 && m2 && m2->status == 200, "GET /v1/models 200");
  const auto j1 = nlohmann::json::parse(m1->body);
  const auto j2 = nlohmann::json::parse(m2->body);
  require(j1["object"] == "list" && j1["data"].size() == 1, "models list filters recognized family");
  require(j1["data"][0]["created"].is_number_integer() && j1["data"][0]["created"] == j2["data"][0]["created"],
          "GET /v1/models created timestamp is deterministic and stable");

  const auto by_full = cli_http.Get("/v1/models/minimax-h3-ref2va-int4.safetensors");
  const auto by_stem = cli_http.Get("/v1/models/minimax-h3-ref2va-int4");
  const auto by_miss = cli_http.Get("/v1/models/does-not-exist");
  require(by_full && by_full->status == 200 && by_stem && by_stem->status == 200,
          "GET /v1/models/{full} and {bare_stem} both return 200");
  require(by_miss && by_miss->status == 404, "unknown model returns 404");
  assert_openai_error_envelope(404, by_miss->body, "invalid_request_error", "missing model");
  require(nlohmann::json::parse(by_miss->body)["error"]["code"] == "model_not_found", "404 model_not_found code");

  const auto m405 = cli_http.Get("/v1/images/generations");
  require(m405 && m405->status == 405 && m405->get_header_value("Allow") == "POST",
          "GET /v1/images/generations returns 405 Allow: POST");
  assert_openai_error_envelope(405, m405->body, "invalid_request_error", "405");

  const auto opt = cli_http.Options("/v1/images/generations", httplib::Headers{{"Origin", "https://app.example.com"}});
  require(opt && opt->status == 204 && opt->get_header_value("Access-Control-Allow-Origin") == "https://app.example.com",
          "OPTIONS returns 204 with CORS headers");

  const auto echoed = cli_http.Get("/health", httplib::Headers{{"X-Request-Id", "req_custom_42"}});
  require(echoed && echoed->status == 200 && echoed->get_header_value("X-Request-Id") == "req_custom_42",
          "X-Request-Id echoed");
  const auto auto_id = cli_http.Get("/health");
  require(auto_id && auto_id->status == 200 && !auto_id->get_header_value("X-Request-Id").empty(),
          "X-Request-Id generated when absent");

  const std::string crlf_res = raw_tcp_exchange(
      server.port(), "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Request-Id: ok\r\nInjected: 1\r\nConnection: close\r\n\r\n");
  require(crlf_res.find("X-Request-Id: ok\r\nInjected:") == std::string::npos, "no reflected CRLF header injection");

  const std::string chunk_json = R"({"prompt":"chunked test","size":"64x64"})";
  char hex_len[32];
  std::snprintf(hex_len, sizeof(hex_len), "%zx", chunk_json.size());
  const std::string chunked_req =
      "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json; charset=utf-8\r\n"
      "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n" +
      std::string(hex_len) + "\r\n" + chunk_json + "\r\n0\r\n\r\n";
  const std::string chunked_raw = raw_tcp_exchange(server.port(), chunked_req);
  require(chunked_raw.find("HTTP/1.1 200") == 0, "Transfer-Encoding: chunked accepted with 200");

  const std::string body_100 = R"({"prompt":"expect continue","size":"64x64"})";
  const std::string expect_req =
      "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
      "Expect: 100-continue\r\nContent-Length: " +
      std::to_string(body_100.size()) + "\r\nConnection: close\r\n\r\n" + body_100;
  const std::string expect_raw = raw_tcp_exchange(server.port(), expect_req);
  require(expect_raw.find("100 Continue") != std::string::npos && expect_raw.find("200 OK") != std::string::npos,
          "Expect: 100-continue emits 100 Continue then 200 OK");

  const std::string big_body = R"({"prompt":")" + std::string((1u << 20) + 4096, 'a') + R"("})";
  const auto r413 = cli_http.Post("/v1/images/generations", big_body, "application/json");
  require(r413 && r413->status == 413, "oversized body returns 413");
  assert_openai_error_envelope(413, r413->body, "invalid_request_error", "413");

  server.stop();
}

void test_openai_images_generations_and_edits() {
  TempDir tmp("tela_img_contract");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-img.safetensors", {"blocks.0.attn.qkv_proj.weight"});

  std::mutex cap_mu;
  cli::RenderSpec last_spec;
  std::vector<std::uint8_t> captured_mask_rgb;
  int captured_mask_w = 0, captured_mask_h = 0;
  std::atomic<int> render_calls{0};

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);
  cli::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.default_model = "minimax-h3-img.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.max_image_artifacts = 3;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    render_calls.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      last_spec = spec;
      captured_mask_rgb.clear();
      const std::string mask_val = cli::find_option_value(spec.options, "mask");
      if (!mask_val.empty() && fs::exists(mask_val)) {
        const engine::Picture pic = engine::read_picture(mask_val);
        captured_mask_rgb = pic.rgb;
        captured_mask_w = pic.width;
        captured_mask_h = pic.height;
      }
    }
    write_bytes(spec.out, fake_png);
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.1, 0.0, 0.2, 0.1, 0.0, false, 1,
                             spec.width > 0 ? spec.width : 128, spec.height > 0 ? spec.height : 128, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  for (const auto& [fmt, ctype, ext] : std::vector<std::tuple<std::string, std::string, std::string>>{
           {"png", "image/png", ".png"}, {"jpeg", "image/jpeg", ".jpg"}, {"webp", "image/webp", ".webp"}}) {
    const std::string body = nlohmann::json{{"prompt", "cat"},
                                            {"output_format", fmt},
                                            {"response_format", "url"},
                                            {"size", "auto"},
                                            {"quality", "high"},
                                            {"background", "opaque"},
                                            {"user", "u1"}}
                                 .dump();
    const auto r = cli_http.Post(
        "/v1/images/generations",
        httplib::Headers{{"X-Forwarded-Proto", "https"}, {"Host", "api.example.com"}},
        body, "application/json");
    require(r && r->status == 200, "images/generations 200 for " + fmt);
    const auto j = nlohmann::json::parse(r->body);
    const std::string url = j["data"][0]["url"].get<std::string>();
    require(url.starts_with("https://api.example.com/v1/images/"), "X-Forwarded-Proto respected: " + url);
    require(fs::path(last_spec.out).extension() == ext, "output extension matches output_format");
    const std::string path = url.substr(url.find("/v1/images/"));
    const std::string img_id = path.substr(11, path.size() - 19);
    const auto img = cli_http.Get(path);
    require(img && img->status == 200 && img->get_header_value("Content-Type") == ctype && img->body == fake_png,
            "image content returns exact Content-Type and bytes");
    require(img->get_header_value("Content-Disposition") == "inline; filename=\"" + img_id + ext + "\"",
            "image content sets CR/LF-safe Content-Disposition filename for " + fmt);
  }

  {
    const auto r_wh = cli_http.Post("/v1/images/generations",
                                    R"({"prompt":"cat","size":"1.5mp","width":640,"height":480})", "application/json");
    require(r_wh && r_wh->status == 200 && last_spec.width == 640 && last_spec.height == 480 &&
                !cli::has_option_key(last_spec.options, "megapixels"),
            "explicit width+height overrides size and clears megapixels on /v1/images/generations");

    const auto r_w_only = cli_http.Post("/v1/images/generations",
                                        R"({"prompt":"cat","size":"512x512","width":640})", "application/json");
    require(r_w_only && r_w_only->status == 400 && nlohmann::json::parse(r_w_only->body)["error"]["param"] == "width",
            "width without height fails fast with 400 param=width");

    const auto r_h_only = cli_http.Post("/v1/images/generations",
                                        R"({"prompt":"cat","height":480})", "application/json");
    require(r_h_only && r_h_only->status == 400 && nlohmann::json::parse(r_h_only->body)["error"]["param"] == "height",
            "height without width fails fast with 400 param=height");
  }

  const auto bad_fmt = cli_http.Post("/v1/images/generations", R"({"prompt":"x","output_format":"bmp"})", "application/json");
  require(bad_fmt && bad_fmt->status == 400 && nlohmann::json::parse(bad_fmt->body)["error"]["param"] == "output_format",
          "invalid output_format rejected with 400");

  const auto bad_stream = cli_http.Post("/v1/images/generations", R"({"prompt":"x","stream":true})", "application/json");
  require(bad_stream && bad_stream->status == 400 && nlohmann::json::parse(bad_stream->body)["error"]["param"] == "stream",
          "stream=true rejected with 400");

  const int before_unknown = render_calls.load();
  const auto unk_model = cli_http.Post("/v1/images/generations", R"({"prompt":"x","model":"no-such-ckpt"})", "application/json");
  require(unk_model && unk_model->status == 404 && render_calls.load() == before_unknown &&
              nlohmann::json::parse(unk_model->body)["error"]["code"] == "model_not_found",
          "unknown model returns 404 model_not_found without rendering");

  const std::string data_uri = "data:image/png;base64," + cli::base64::encode(fake_png);
  const auto json_multi = cli_http.Post(
      "/v1/images/edits",
      nlohmann::json{{"prompt", "combine"}, {"image", nlohmann::json::array({data_uri, data_uri})}}.dump(),
      "application/json");
  require(json_multi && json_multi->status == 200 && last_spec.refs.size() == 2,
          "JSON images/edits accepts image array of 2 data URIs");

  const std::string mp_boundary = "----TelaEditMulti";
  const std::string mp_multi_body =
      "--" + mp_boundary + "\r\nContent-Disposition: form-data; filename=\"a.png\"; name=\"image[]\"\r\nContent-Type: image/png\r\n\r\n" +
      fake_png + "\r\n--" + mp_boundary +
      "\r\nContent-Disposition: form-data; filename=\"b.png\"; name=\"image[]\"\r\nContent-Type: image/png\r\n\r\n" +
      fake_png + "\r\n--" + mp_boundary +
      "\r\nContent-Disposition: form-data; name=\"partial_images\"\r\n\r\n0\r\n--" + mp_boundary +
      "\r\nContent-Disposition: form-data; name=\"input_fidelity\"\r\n\r\nhigh\r\n--" + mp_boundary +
      "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nblend two\r\n--" +
      mp_boundary + "--\r\n";
  const auto r_mp_multi = cli_http.Post("/v1/images/edits", mp_multi_body, "multipart/form-data; boundary=" + mp_boundary);
  require(r_mp_multi && r_mp_multi->status == 200 && last_spec.refs.size() == 2,
          "multipart image[] + partial_images + input_fidelity must return 200: " +
              (r_mp_multi ? r_mp_multi->body : std::string("null")));
  for (const std::string& p : last_spec.refs) require(!fs::exists(p), "multipart temp cleaned up");

  require(has_ffmpeg(), "ffmpeg required on PATH for RGBA mask test");
  {
    const fs::path rgba_mask_path = tmp.dir / "rgba_mask.png";
    std::vector<std::uint8_t> rgba(4u * 4u * 4u, 0u);
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        const std::size_t idx = (std::size_t(y) * 4u + std::size_t(x)) * 4u;
        rgba[idx + 0] = 0;
        rgba[idx + 1] = 0;
        rgba[idx + 2] = 0;
        rgba[idx + 3] = (x < 2) ? 0u : 255u;
      }
    }
    write_test_rgba_png(rgba.data(), 4, 4, rgba_mask_path);
    std::ifstream mask_in(rgba_mask_path, std::ios::binary);
    const std::string mask_bytes((std::istreambuf_iterator<char>(mask_in)), std::istreambuf_iterator<char>());

    const std::string mask_b = "----TelaRgbaMask";
    const std::string mask_body =
        "--" + mask_b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nedit transparent half\r\n--" +
        mask_b + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"canvas.png\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" + mask_b +
        "\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"mask.png\"\r\nContent-Type: image/png\r\n\r\n" +
        mask_bytes + "\r\n--" + mask_b + "--\r\n";
    const auto r_mask = cli_http.Post("/v1/images/edits", mask_body, "multipart/form-data; boundary=" + mask_b);
    require(r_mask && r_mask->status == 200, "RGBA alpha mask edit returns 200");
    require(captured_mask_w == 4 && captured_mask_h == 4 && captured_mask_rgb.size() == 4u * 4u * 3u,
            "converted RGBA mask has expected dimensions");
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        const std::uint8_t px = captured_mask_rgb[(std::size_t(y) * 4u + std::size_t(x)) * 3u];
        if (x < 2) require(px == 255u, "transparent alpha==0 pixel converted to white edit (255)");
        else require(px == 0u, "opaque alpha==255 pixel converted to black keep (0)");
      }
    }
    require(!cli::find_option_value(last_spec.options, "canvas").empty() && last_spec.refs.empty(),
            "edit_canvas role bound primary image and removed it from refs");
  }

  server.stop();
}

void test_openai_videos_contract() {
  TempDir tmp("tela_vid_contract");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-ref2va-int4.safetensors",
                         {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool hold = false;
  bool entered = false;
  bool fail_next = false;
  std::vector<std::string> rendered_prompts;

  const std::string fake_mp4("\x00\x00\x00\x18" "ftypmp42\x00\x00\x00\x00mp42", 20);
  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);

  cli::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.job_ttl_s = 1800;
  backend.max_video_jobs = 8;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      rendered_prompts.push_back(spec.prompt);
      if (fail_next) {
        fail_next = false;
        throw std::runtime_error("simulated GPU failure");
      }
    }
    if (on_progress) on_progress(40);
    if (spec.prompt == "hold-job") {
      std::unique_lock<std::mutex> lk(gate_mu);
      entered = true;
      gate_cv.notify_all();
      gate_cv.wait(lk, [&] { return !hold; });
    }
    write_bytes(spec.out, fake_mp4);
    return cli::RenderResult{spec.out, 3.0, 2.0, 0.2, 0.1, 0.0, 1.5, 0.3, 0.1, false,
                             spec.frames > 0 ? spec.frames : 96, spec.width > 0 ? spec.width : 720,
                             spec.height > 0 ? spec.height : 1280, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const auto sync_400 = cli_http.Post("/v1/videos", R"({"prompt":"bad","denoise":0.5})", "application/json");
  require(sync_400 && sync_400->status == 400, "invalid inpaint options return synchronous 400 before queueing");
  assert_openai_error_envelope(400, sync_400->body, "invalid_request_error", "sync 400 video");

  const std::string b = "----TelaSoraVid";
  const std::string mp_vid =
      "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nsora ocean\r\n--" +
      b + "\r\nContent-Disposition: form-data; name=\"seconds\"\r\n\r\n4\r\n--" +
      b + "\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n720x1280\r\n--" +
      b + "\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"ref.png\"\r\nContent-Type: image/png\r\n\r\n" +
      fake_png + "\r\n--" + b + "--\r\n";
  const auto r1 = cli_http.Post("/v1/videos", mp_vid, "multipart/form-data; boundary=" + b);
  require(r1 && r1->status == 202, "multipart POST /v1/videos returns 202");
  const auto j1 = nlohmann::json::parse(r1->body);
  require(j1["seconds"].is_string() && j1["seconds"] == "4", "Video.seconds is string '4'");
  require(j1["remixed_from_video_id"].is_null(), "remixed_from_video_id present as null");
  const std::string id1 = j1["id"].get<std::string>();

  const auto wait_video_status = [](httplib::Client& client, const std::string& id, std::string_view want,
                                    const httplib::Headers& hdrs = {}) -> nlohmann::json {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    nlohmann::json last;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto g = hdrs.empty() ? client.Get("/v1/videos/" + id) : client.Get("/v1/videos/" + id, hdrs);
      require(g && g->status == 200, "GET /v1/videos/{id} 200");
      last = nlohmann::json::parse(g->body);
      if (last["status"].is_string() && last["status"].get<std::string>() == want) return last;
      std::this_thread::yield();
    }
    return last;
  };

  const nlohmann::json done1 = wait_video_status(cli_http, id1, "completed");
  require(done1["status"] == "completed" && done1["seconds"].is_string() &&
              done1["completed_at"].is_number_integer() && done1["expires_at"].is_number_integer() &&
              done1["expires_at"].get<std::int64_t>() > done1["completed_at"].get<std::int64_t>(),
          "completed Video has string seconds and expires_at > completed_at");

  const auto sse = cli_http.Get("/v1/videos/" + id1 + "/events");
  require(sse && sse->status == 200 && sse->body.find("event: completed") != std::string::npos,
          "GET /v1/videos/{id}/events emits SSE completed event");

  const auto content = cli_http.Get("/v1/videos/" + id1 + "/content");
  require(content && content->status == 200 && content->body == fake_mp4, "GET /content streams exact mp4 bytes");
  const auto bad_var = cli_http.Get("/v1/videos/" + id1 + "/content?variant=thumbnail");
  require(bad_var && bad_var->status == 400, "unsupported ?variant= returns 400");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    fail_next = true;
  }
  const auto r_fail = cli_http.Post("/v1/videos", R"({"prompt":"boom","seconds":"8"})", "application/json");
  require(r_fail && r_fail->status == 202, "failing job queued with string seconds");
  const std::string id_fail = nlohmann::json::parse(r_fail->body)["id"].get<std::string>();
  const nlohmann::json failed_j = wait_video_status(cli_http, id_fail, "failed");
  require(failed_j["status"] == "failed" && failed_j["error"]["code"].is_string() &&
              failed_j["seconds"].is_string(),
          "failed Video error.code and seconds are JSON strings");

  const auto r3 = cli_http.Post("/v1/videos", R"({"prompt":"third","seconds":4})", "application/json");
  require(r3 && r3->status == 202, "numeric seconds accepted");
  const std::string id3 = nlohmann::json::parse(r3->body)["id"].get<std::string>();

  const auto page1 = cli_http.Get("/v1/videos?limit=2&order=desc");
  require(page1 && page1->status == 200, "GET /v1/videos pagination page 1");
  const auto p1j = nlohmann::json::parse(page1->body);
  require(p1j["data"].size() == 2 && p1j["has_more"] == true && p1j["first_id"] == id3,
          "page 1 has 2 items, has_more=true, newest first");
  const std::string cursor = p1j["last_id"].get<std::string>();
  const auto page2 = cli_http.Get("/v1/videos?limit=2&order=desc&after=" + cursor);
  const auto p2j = nlohmann::json::parse(page2->body);
  require(p2j["data"].size() == 1 && p2j["has_more"] == false && p2j["first_id"] == id1,
          "page 2 after cursor returns remaining item");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    hold = true;
    entered = false;
  }
  const auto r_hold = cli_http.Post("/v1/videos", R"({"prompt":"hold-job","frames":4})", "application/json");
  require(r_hold && r_hold->status == 202, "hold job queued");
  const std::string id_hold = nlohmann::json::parse(r_hold->body)["id"].get<std::string>();
  {
    std::unique_lock<std::mutex> lk(gate_mu);
    gate_cv.wait(lk, [&] { return entered; });
  }
  const auto r_drop = cli_http.Post("/v1/videos", R"({"prompt":"never-run","frames":4})", "application/json");
  require(r_drop && r_drop->status == 202, "second queued job accepted");
  const std::string id_drop = nlohmann::json::parse(r_drop->body)["id"].get<std::string>();
  const auto del_q = cli_http.Delete("/v1/videos/" + id_drop);
  require(del_q && del_q->status == 200 && nlohmann::json::parse(del_q->body)["deleted"] == true &&
              nlohmann::json::parse(del_q->body)["object"] == "video.deleted",
          "DELETE queued video job succeeds");
  {
    std::lock_guard<std::mutex> lk(gate_mu);
    hold = false;
  }
  gate_cv.notify_all();
  const nlohmann::json hold_done = wait_video_status(cli_http, id_hold, "completed");
  require(hold_done["status"] == "completed", "hold-job completed after release");
  const auto r_fence = cli_http.Post("/v1/videos", R"({"prompt":"fence-job","frames":4})", "application/json");
  require(r_fence && r_fence->status == 202, "fence job queued");
  const std::string id_fence = nlohmann::json::parse(r_fence->body)["id"].get<std::string>();
  require(wait_video_status(cli_http, id_fence, "completed")["status"] == "completed", "fence job completed");
  {
    std::lock_guard<std::mutex> lk(gate_mu);
    require(std::find(rendered_prompts.begin(), rendered_prompts.end(), "never-run") == rendered_prompts.end(),
            "deleted queued video job never executed on backend");
  }

  const auto vid_w_only = cli_http.Post("/v1/videos", R"({"prompt":"bad","size":"720x1280","width":640})", "application/json");
  require(vid_w_only && vid_w_only->status == 400 && nlohmann::json::parse(vid_w_only->body)["error"]["param"] == "width",
          "/v1/videos width without height returns 400 param=width");
  const auto vid_wh = cli_http.Post("/v1/videos", R"({"prompt":"wh-win","size":"1.5mp","width":640,"height":480,"frames":4})",
                                    "application/json");
  require(vid_wh && vid_wh->status == 202 && nlohmann::json::parse(vid_wh->body)["size"] == "640x480",
          "/v1/videos explicit width+height beats size");

  server.stop();
}

void test_http_smuggling_fail_closed() {
  TempDir tmp("tela_smuggling");
  const fs::path work_dir = tmp.dir / "work";
  fs::create_directories(work_dir);

  std::atomic<int> backend_calls{0};
  cli::RenderBackend backend;
  backend.default_model = "minimax-h3.safetensors";
  backend.work_dir = work_dir;
  backend.render = [&](const cli::RenderSpec&, const cli::ProgressFn&) -> cli::RenderResult {
    backend_calls.fetch_add(1, std::memory_order_relaxed);
    return {};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const std::vector<std::string> payloads = {
      R"({"prompt":"x","preset":"/etc/passwd"})",
      R"({"prompt":"x","options":["preset=/etc/passwd"]})",
      R"({"prompt":"x","capture_hessians":"/tmp/pwn"})",
      R"({"prompt":"x","options":["capture_hessians=/tmp/pwn"]})",
      R"({"prompt":"x","dwd_adapter":"/etc/shadow"})",
      R"({"prompt":"x","options":["dwd_adapter=/etc/shadow"]})",
      R"({"prompt":"x","lora":"../../evil.safetensors"})",
      R"({"prompt":"x","options":["lora=../../evil.safetensors"]})",
      R"({"prompt":"x","canvas":"/etc/passwd"})",
      R"({"prompt":"x","options":["canvas=/etc/passwd"]})",
      R"({"prompt":"@/etc/passwd"})",
      R"({"prompt":"x","unknown_smuggle_key":"123"})",
      R"({"prompt":"x","options":["unknown_smuggle_key=123"]})",
      R"({"prompt":"x","options":["vram_budget=1gb"]})",
      R"({"prompt":"x","options":["gpu_limit=10"]})",
      R"({"prompt":"x","refs":["/etc/passwd"]})",
  };

  for (const char* endpoint : {"/v1/images/generations", "/v1/videos"}) {
    for (const std::string& body : payloads) {
      const auto r = cli_http.Post(endpoint, body, "application/json");
      require(r && r->status == 400, std::string(endpoint) + " must reject smuggling with 400: " + body);
      assert_openai_error_envelope(400, r->body, "invalid_request_error", body);
      const auto j = nlohmann::json::parse(r->body);
      require(j["error"]["param"].is_string() && !j["error"]["param"].get<std::string>().empty(),
              std::string(endpoint) + " must set error.param on smuggling rejection: " + body);
    }
  }

  const auto leg = cli_http.Post("/render", R"({"prompt":"x","out":"/tmp/pwn.png"})", "application/json");
  require(leg && leg->status == 404, "legacy POST /render is disabled by default");

  require(backend_calls.load() == 0, "zero backend calls on smuggling attempts");
  require(count_dir_files(work_dir) == 0, "zero leaked files in work_dir after smuggling attempts");

  server.stop();
}

void test_prod_lifecycle_and_tsan_concurrency() {
  TempDir tmp("tela_prod_tsan");
  const std::string payload_mp4(128u << 10, 'M');

  cli::RenderBackend backend;
  backend.default_model = "default_h3.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.api_key = "sk-tela-secret-key-123";
  backend.initially_ready = false;
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{8192, 24576}; };
  backend.free_vram = [] { return std::pair<std::uint64_t, std::uint64_t>{16384, 24576}; };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    write_bytes(spec.out, payload_mp4);
    return cli::RenderResult{spec.out, 2.0, 1.0, 0.2, 0.1, 0.0, 0.5, 0.2, 0.1, false, 24, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 16);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const auto livez = cli_http.Get("/livez");
  const auto readyz_0 = cli_http.Get("/readyz");
  const auto metrics = cli_http.Get("/metrics");
  require(livez && livez->status == 200, "/livez 200 without auth while loading");
  require(readyz_0 && readyz_0->status == 503, "/readyz 503 while loading");
  require(metrics && metrics->status == 200 && metrics->body.find("tela_jobs_queued") != std::string::npos &&
              metrics->body.find("tela_jobs_active") != std::string::npos &&
              metrics->body.find("tela_requests_total") != std::string::npos,
          "/metrics exposes Prometheus gauges and counters without auth");

  for (const char* path : {"/v1/models", "/v1/videos"}) {
    const auto r = cli_http.Get(path);
    require(r && r->status == 401, std::string("unauthenticated GET ") + path + " returns 401");
    assert_openai_error_envelope(401, r->body, "authentication_error", path);
  }
  const auto unauth_free = cli_http.Post("/free", "", "application/json");
  require(unauth_free && unauth_free->status == 401, "unauthenticated POST /free returns 401");

  server.set_ready(true);
  const auto readyz_1 = cli_http.Get("/readyz");
  require(readyz_1 && readyz_1->status == 200, "/readyz flips to 200 once ready");

  const httplib::Headers auth{{"Authorization", "Bearer sk-tela-secret-key-123"}};
  const auto created = cli_http.Post("/v1/videos", auth, R"({"prompt":"toctou","frames":24})", "application/json");
  require(created && created->status == 202, "authenticated POST /v1/videos returns 202");
  const std::string vid = nlohmann::json::parse(created->body)["id"].get<std::string>();

  {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    bool completed = false;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto g = cli_http.Get("/v1/videos/" + vid, auth);
      if (g && g->status == 200 && nlohmann::json::parse(g->body)["status"] == "completed") {
        completed = true;
        break;
      }
      std::this_thread::yield();
    }
    require(completed, "toctou video completed before stress");
  }

  constexpr int k_readers = 8;
  std::barrier gate(k_readers + 1);
  std::atomic<int> ok_200{0};
  std::atomic<bool> intact{true};
  std::vector<std::thread> threads;
  for (int i = 0; i < k_readers; ++i) {
    threads.emplace_back([&] {
      httplib::Client c("127.0.0.1", server.port());
      gate.arrive_and_wait();
      const auto r = c.Get("/v1/videos/" + vid + "/content", auth);
      if (r && r->status == 200) {
        if (r->body == payload_mp4) ok_200.fetch_add(1, std::memory_order_relaxed);
        else intact.store(false, std::memory_order_relaxed);
      } else if (!r || r->status != 404) {
        intact.store(false, std::memory_order_relaxed);
      }
    });
  }
  threads.emplace_back([&] {
    httplib::Client c("127.0.0.1", server.port());
    gate.arrive_and_wait();
    std::this_thread::yield();
    const auto del = c.Delete("/v1/videos/" + vid, auth);
    if (!del || del->status != 200) intact.store(false, std::memory_order_relaxed);
  });
  for (auto& th : threads) th.join();
  require(intact.load(), "8-thread GET /content vs DELETE TOCTOU: zero partial reads or errors");

  constexpr int k_val_threads = 16;
  std::barrier val_gate(k_val_threads);
  std::atomic<bool> val_ok{true};
  std::vector<std::thread> val_threads;
  const engine::Family* fam = engine::families().empty() ? nullptr : &engine::families()[0];
  for (int i = 0; i < k_val_threads; ++i) {
    val_threads.emplace_back([&, i] {
      val_gate.arrive_and_wait();
      for (int iter = 0; iter < 50; ++iter) {
        try {
          if (((i + iter) & 1) == 0) {
            const std::vector<std::string> good = {"steps=4", "cfg=1.0", "spark=on"};
            cli::preflight_validate_options(good, fam);
          } else {
            const std::vector<std::string> bad = {"denoise=0.5"};
            bool threw = false;
            try {
              cli::preflight_validate_options(bad, fam);
            } catch (const cli::BadRequest&) {
              threw = true;
            }
            if (!threw) val_ok.store(false, std::memory_order_relaxed);
          }
        } catch (...) {
          val_ok.store(false, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : val_threads) th.join();
  require(val_ok.load(), "16-thread concurrent preflight_validate_options pure CPU and race-free");

  server.set_draining(true);
  const auto readyz_2 = cli_http.Get("/readyz");
  require(readyz_2 && readyz_2->status == 503, "/readyz returns 503 once draining");

  server.stop();
  server.stop();
}

void test_video_job_failure_logging() {
  TempDir tmp("serve_video_err_log");
  auto run_mode = [&](std::string log_fmt) {
    return check::capture_stderr(tmp.dir / ("err_" + log_fmt + ".log"), [&] {
      cli::RenderBackend backend;
      backend.work_dir = tmp.dir / ("work_" + log_fmt);
      backend.log_format = log_fmt;
      backend.initially_ready = true;
      std::promise<void> render_invoked;
      auto render_future = render_invoked.get_future();
      backend.render = [&render_invoked](const cli::RenderSpec&, const cli::ProgressFn&) -> cli::RenderResult {
        render_invoked.set_value();
        throw std::runtime_error("boom_gpu_oom");
      };
      cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
      server.start();
      httplib::Client c("127.0.0.1", server.port());
      const auto post = c.Post("/v1/videos", R"({"prompt":"boom"})", "application/json");
      require(post && post->status == 202, "enqueue failing video job");
      const std::string vid = nlohmann::json::parse(post->body).at("id").get<std::string>();
      require(render_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
              "failing video job invoked render callback");
      const auto sse = c.Get("/v1/videos/" + vid + "/events");
      server.stop();
      require(sse && sse->status == 200 && sse->body.find("event: failed") != std::string::npos,
              "failing video job reached failed status");
    });
  };

  const std::string text_log = run_mode("text");
  require(text_log.find("tela serve: video job ") != std::string::npos &&
              text_log.find("boom_gpu_oom") != std::string::npos,
          "text log-format logs video job failure: " + text_log);

  const std::string json_log = run_mode("json");
  require(json_log.find("\"event\":\"video_job_failed\"") != std::string::npos &&
              json_log.find("boom_gpu_oom") != std::string::npos,
          "json log-format logs video_job_failed JSON: " + json_log);
}

void test_serve_json_log_sink_and_lifecycle() {
  TempDir tmp("serve_json_log_sink");

  {
    const auto cfg_json = cli::parse_serve_args({"--log-format", "JSON"});
    require(cfg_json.log_format == "json", "parse_serve_args normalizes --log-format JSON");
    const auto cfg_text = cli::parse_serve_args({"--log-format=text"});
    require(cfg_text.log_format == "text", "parse_serve_args accepts --log-format=text");
    require(!check::error_of([] { (void)cli::parse_serve_args({"--log-format", "yaml"}); }).empty(),
            "--log-format rejects invalid values");
    require(cli::install_serve_log_sink("text") == nullptr, "text log-format installs no sink");
  }

  auto split_lines = [](std::string_view text) {
    std::vector<std::string> lines;
    for (std::size_t pos = 0; pos < text.size();) {
      const std::size_t nl = text.find('\n', pos);
      std::string_view line = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      if (!line.empty()) lines.emplace_back(line);
      if (nl == std::string_view::npos) break;
      pos = nl + 1;
    }
    return lines;
  };

  {
    const std::string inj_msg = "bad\"quote\nline2\r\t\x01end";
    const auto lines = split_lines(check::capture_stderr(tmp.dir / "sink_json.log", [&] {
      {
        const auto sink = cli::install_serve_log_sink("json");
        require(sink != nullptr, "json log-format installs ScopedLogSink");
        log("serve", "started");
        notice("\x1b[38;2;244;239;231mclean_notice\x1b[0m");
        warn("h3", inj_msg);
      }
      log("serve", "after_sink_plain");
    }));
    require(lines.size() == 4, "expected 3 JSON lines + 1 plain line, got " + std::to_string(lines.size()));
    const auto j0 = nlohmann::json::parse(lines[0]);
    const auto j1 = nlohmann::json::parse(lines[1]);
    const auto j2 = nlohmann::json::parse(lines[2]);
    require(j0["level"] == "info" && j0["tag"] == "serve" && j0["msg"] == "started" && j0["ts"].is_number_integer(),
            "info JSON entry valid");
    require(j1["level"] == "notice" && j1["msg"] == "clean_notice", "notice JSON strips ANSI escapes");
    require(j2["level"] == "warn" && j2["tag"] == "h3" && j2["msg"] == inj_msg,
            "warn JSON safely escapes quotes and control characters");
    require(lines[3] == "serve after_sink_plain", "stderr reverts to plain log text after sink pops");
  }

  {
    const std::string raw = check::capture_stderr(tmp.dir / "legacy_render.log", [&] {
      const auto sink = cli::install_serve_log_sink("json");
      cli::RenderBackend backend;
      backend.work_dir = tmp.dir / "work_legacy";
      backend.allow_legacy_render = true;
      backend.log_format = "json";
      backend.initially_ready = true;
      backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
        write_bytes(spec.out, "PNG");
        return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.1, 0.0, 0.2, 0.1, 0.0, false, 1, 64, 64, 0, 0};
      };
      cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
      server.start();
      httplib::Client c("127.0.0.1", server.port());
      const fs::path legacy_out = tmp.dir / "legacy_out.png";
      const std::string body = nlohmann::json{{"prompt", "hi"}, {"out", legacy_out.string()}}.dump();
      const auto r = c.Post("/render", body, "application/json");
      server.stop();
      require(r && r->status == 200, "legacy POST /render returns 200 when enabled");
    });
    bool saw_dep = false;
    for (const std::string& ln : split_lines(raw)) {
      const auto j = nlohmann::json::parse(ln);
      if (j.value("level", "") == "warn" &&
          j.value("msg", "").find("/render is deprecated") != std::string::npos) {
        saw_dep = true;
      }
    }
    require(saw_dep, "POST /render emits deprecation warning in JSON serve logs");
  }

  {
    const std::string err_payload = "oom\"\n{\"injected\":true}\r\t\x01tail";
    const std::string raw = check::capture_stderr(tmp.dir / "video_inj.log", [&] {
      cli::RenderBackend backend;
      backend.work_dir = tmp.dir / "work_inj";
      backend.log_format = "json";
      backend.initially_ready = true;
      backend.render = [&err_payload](const cli::RenderSpec&, const cli::ProgressFn&) -> cli::RenderResult {
        throw std::runtime_error(err_payload);
      };
      cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
      server.start();
      httplib::Client c("127.0.0.1", server.port());
      const auto post = c.Post("/v1/videos", R"({"prompt":"boom"})", "application/json");
      require(post && post->status == 202, "enqueue injected failure video job");
      const std::string vid = nlohmann::json::parse(post->body).at("id").get<std::string>();
      const auto sse = c.Get("/v1/videos/" + vid + "/events");
      server.stop();
      require(sse && sse->status == 200 && sse->body.find("event: failed") != std::string::npos,
              "injected failure job finishes cleanly");
    });
    bool saw_vid_fail = false;
    for (const std::string& ln : split_lines(raw)) {
      const auto j = nlohmann::json::parse(ln);
      if (j.value("event", "") == "video_job_failed") {
        require(!j.contains("injected") && j["error"] == err_payload,
                "video_job_failed escapes control chars without JSON injection");
        saw_vid_fail = true;
      }
    }
    require(saw_vid_fail, "found escaped video_job_failed JSON event");
  }

  {
    const fs::path empty_models = tmp.dir / "empty_models";
    fs::create_directories(empty_models);
    std::string err_msg;
    const auto lines = split_lines(check::capture_stderr(tmp.dir / "cli_serve_lifecycle.log", [&] {
      cli::ServeConfig cfg;
      cfg.host = "127.0.0.1";
      cfg.port = 0;
      cfg.log_format = "json";
      cfg.api_key = "sk-test-json-serve";
      cfg.work_dir = tmp.dir / "serve_work";
      cfg.engine_options = {"models=" + empty_models.string(), "checkpoint=missing_serve_ckpt.safetensors"};
      err_msg = check::error_of([&] { (void)cli::serve(cfg); });
      log("serve", "post_unwind_plain");
    }));
    require(!err_msg.empty(), "cli::serve fails cleanly when startup checkpoint is missing");
    bool saw_listen = false, saw_api = false, saw_plain_unwind = false;
    for (const std::string& ln : lines) {
      if (ln == "serve post_unwind_plain") {
        saw_plain_unwind = true;
        continue;
      }
      const auto j = nlohmann::json::parse(ln);
      if (j["tag"] == "serve" && j["msg"].get<std::string>().find("listening on 127.0.0.1:") != std::string::npos) {
        saw_listen = true;
      }
      if (j["tag"] == "serve" && j["msg"] == "API key required on /v1/* routes") saw_api = true;
    }
    require(saw_listen && saw_api && saw_plain_unwind,
            "cli::serve emits JSON logs during startup/loader failure and unwinds ScopedLogSink cleanly");
  }
}

void test_controlnet_http_preflight() {
  const engine::Family* h3_fam = nullptr;
  for (const engine::Family& f : engine::families())
    if (std::string_view(f.name) == "h3") { h3_fam = &f; break; }
  require(h3_fam != nullptr, "h3 family registered");

  const engine::ModelSpec tela_video{.family = "h3", .supports_video = true, .supports_controlnet = true};
  const engine::ModelSpec h3_image{.family = "h3", .supports_video = false, .supports_controlnet = false};
  const auto expect_bad = [&](std::vector<std::string> opts, const engine::ModelSpec& spec, std::string_view needle,
                              const char* label) {
    bool threw = false;
    try {
      cli::preflight_validate_options(opts, h3_fam, &spec);
    } catch (const cli::BadRequest& e) {
      threw = true;
      require(e.status == 400 && std::string_view(e.what()).find(needle) != std::string_view::npos,
              std::string(label) + ": expected 400 containing '" + std::string(needle) + "', got: " + e.what());
    }
    require(threw, std::string(label) + ": must reject upfront with BadRequest(400)");
  };

  expect_bad({"controlnet=union.safetensors"}, tela_video, "--control", "controlnet without control on H3 video");
  expect_bad({"control=depth.mp4"}, tela_video, "--controlnet", "control without controlnet on H3 video");
  expect_bad({"controlnet=union.safetensors", "control=depth.mp4", "step-cache=tea"}, tela_video, "--step-cache",
             "controlnet + step-cache on H3 video");
  expect_bad({"controlnet=union.safetensors", "control=depth.mp4", "window-frames=49"}, tela_video, "--window-frames",
             "controlnet + window-frames on H3 video");
  expect_bad({"controlnet=union.safetensors", "control=depth.mp4"}, h3_image, "does not support",
             "controlnet on unsupported image-only H3");

  const std::vector<std::string> valid = {"controlnet=union.safetensors:1.0:0.0:1.0", "control=depth.mp4"};
  cli::preflight_validate_options(valid, h3_fam, &tela_video);

  const engine::Family* other_fam = nullptr;
  for (const engine::Family& f : engine::families())
    if (std::string_view(f.name) != "h3" && f.validate) { other_fam = &f; break; }
  require(other_fam != nullptr, "a non-h3 family is registered");
  const engine::ModelSpec no_spectral{.family = other_fam->name, .supports_spectral_trace = false};
  const std::vector<std::string> toggled = {"spectral=on", "spectral=off"};
  cli::preflight_validate_options(toggled, other_fam, &no_spectral);
  const std::vector<std::string> enabled = {"spectral=on:0.005"};
  bool threw = false;
  try {
    cli::preflight_validate_options(enabled, other_fam, &no_spectral);
  } catch (const cli::BadRequest& e) {
    threw = true;
    require(e.status == 400 && std::string_view(e.what()).find("does not support") != std::string_view::npos,
            std::string("expected 400 'does not support', got: ") + e.what());
  }
  require(threw, "spectral=on on a model without support is rejected upfront");
}

void test_spectral_http_policy() {
  const engine::Family* h3_fam = nullptr;
  for (const engine::Family& f : engine::families())
    if (std::string_view(f.name) == "h3") { h3_fam = &f; break; }
  require(h3_fam != nullptr, "h3 family registered");

  const auto in_family = [&](std::string_view key) {
    for (const engine::OptionDef& def : h3_fam->options())
      if (def.key == key) return true;
    return false;
  };
  const engine::OptionDef* def = engine::find_option("spectral", nullptr);
  require(def != nullptr && def->kind == engine::OptionKind::flag && def->http == engine::HttpPolicy::allow,
          "spectral is a flag option allowed over HTTP");
  require(!in_family("spectral"), "spectral lives in the engine table, not the h3 family table");
  for (const std::string_view key : {"spectral-trace", "spectral-delta", "spectral-min-scale", "spectral-schedule", "spectral-calib"})
    require(engine::find_option(key, nullptr) == nullptr, "the retired option is gone: " + std::string(key));

  const engine::ModelSpec tela_video{.family = "h3", .supports_video = true, .supports_controlnet = true,
                                      .supports_spectral_trace = true};
  for (const nlohmann::json& body : {nlohmann::json{{"prompt", "p"}, {"spectral", true}},
                                     nlohmann::json{{"prompt", "p"}, {"spectral", false}},
                                     nlohmann::json{{"prompt", "p"}, {"spectral", "on:0.65@0,1.0@2"}},
                                     nlohmann::json{{"prompt", "p"}, {"spectral", "speed"}},
                                     nlohmann::json{{"prompt", "p"}, {"spectral", "speed:0.65@0,1.0@2"}}}) {
    cli::RenderSpec sp;
    cli::parse_spec_json(body, sp, cli::SpecPolicy::http_upload, h3_fam);
    cli::preflight_validate_options(sp.options, h3_fam, &tela_video);
  }
  const std::vector<std::string> valid = {"spectral=on:30x54@0,38x68@1"};
  cli::preflight_validate_options(valid, h3_fam, &tela_video);
  for (const char* bad : {"spectral=fidelity", "spectral=fixed:0.65@0,1.0@2", "spectral=on:garbage",
                          "spectral=on:0.65@0,", "spectral=speed:garbage", "spectral=speed:0.65@0,"}) {
    bool threw = false;
    try {
      cli::preflight_validate_options(std::vector<std::string>{bad}, h3_fam, &tela_video);
    } catch (const cli::BadRequest& e) {
      threw = true;
      require(e.status == 400 && std::string_view(e.what()).find("spectral") != std::string_view::npos,
              std::string("expected 400 naming spectral for ") + bad + ", got: " + e.what());
    }
    require(threw, std::string(bad) + " is rejected upfront with HTTP 400");
  }
}

void test_extend_media_modifiers() {
  const TempDir tmp("tela_extend_modifiers");
  cli::ScopedTempFiles temps;
  const cli::MediaResolver resolver{cli::SpecPolicy::http_upload, tmp.dir, &temps};

  const std::string bare = "prev.mp4";
  auto [base, suffix] = cli::split_media_option_modifiers(bare, "extend");
  require(base == "prev.mp4" && suffix.empty(), "bare --extend path keeps zero modifiers");

  const std::string rel = "clip.mp4:39:at=0:audio";
  std::tie(base, suffix) = cli::split_media_option_modifiers(rel, "extend");
  require(base == "clip.mp4" && suffix == ":39:at=0:audio", "--extend modifiers split from media path");
  require(cli::extract_media_option_path(rel, "extend") == fs::path("clip.mp4"),
          "--extend media path extraction drops modifiers");

  const std::string win = "C:\\vid\\clip.mp4:22:at=-22:no-audio:soft";
  std::tie(base, suffix) = cli::split_media_option_modifiers(win, "extend");
  require(base == "C:\\vid\\clip.mp4" && suffix == ":22:at=-22:no-audio:soft",
          "Windows drive colon survives --extend modifier stripping");

  const std::string at_path = "/home/user@work/clip@v2.mp4:39:at=-39";
  std::tie(base, suffix) = cli::split_media_option_modifiers(at_path, "extend");
  require(base == "/home/user@work/clip@v2.mp4" && suffix == ":39:at=-39",
          "at-sign in directory and file names survives --extend modifier splitting");

  for (const char* drive_only : {"C:39", "C:soft", "C:no-audio", "C:audio", "C:at=0"}) {
    std::tie(base, suffix) = cli::split_media_option_modifiers(drive_only, "extend");
    require(base == drive_only && suffix.empty(),
            std::string("drive-relative '") + drive_only + "' keeps its single drive colon intact");
  }
  std::tie(base, suffix) = cli::split_media_option_modifiers("C:clip.mp4:39:at=0:no-audio", "extend");
  require(base == "C:clip.mp4" && suffix == ":39:at=0:no-audio",
          "drive-relative --extend path strips only trailing modifiers");

  bool local_rejected = false;
  try {
    cli::RenderSpec local_spec;
    cli::apply_spec_field(local_spec, "extend", "/etc/passwd:39:at=0:soft", cli::SpecPolicy::http_upload, nullptr,
                          &resolver);
  } catch (const cli::BadRequest& e) {
    local_rejected = std::string_view(e.what()).find("not allowed over HTTP") != std::string_view::npos;
  }
  require(local_rejected, "HTTP upload_only rejects local --extend paths even with trailing modifiers");

  const std::string uri = "data:video/mp4;base64," + cli::base64::encode("fake-mp4") + ":39:at=-39:no-audio:soft";
  std::tie(base, suffix) = cli::split_media_option_modifiers(uri, "extend");
  require(base == "data:video/mp4;base64," + cli::base64::encode("fake-mp4") &&
              suffix == ":39:at=-39:no-audio:soft",
          "data URI base64 payload is kept intact when --extend modifiers are stripped");

  cli::RenderSpec spec;
  cli::apply_spec_field(spec, "extend", uri, cli::SpecPolicy::http_upload, nullptr, &resolver);
  require(spec.options.size() == 1 && spec.options[0].starts_with("extend="),
          "HTTP --extend upload keeps one option");
  const std::string value = spec.options[0].substr(std::string("extend=").size());
  const std::size_t cut = value.find(":39:at=-39:no-audio:soft");
  require(cut != std::string::npos && fs::path(value.substr(0, cut)).extension() == ".mp4",
          "HTTP resolve_media materializes the video upload and reattaches --extend modifiers");
}

void test_lora_http_option_policy() {
  const engine::OptionDef* def = engine::find_option("lora", nullptr);
  require(def != nullptr && def->http == engine::HttpPolicy::bare_model_id && def->repeatable,
          "lora is registered over HTTP as a repeatable bare model id, matching serve.md");

  const TempDir tmp("tela_lora_http");
  cli::ScopedTempFiles temps;
  const cli::MediaResolver resolver{cli::SpecPolicy::http_upload, tmp.dir, &temps};

  for (const char* cleared : {"none", "off"}) {
    cli::RenderSpec spec;
    cli::apply_spec_field(spec, "lora", cleared, cli::SpecPolicy::http_upload, nullptr, &resolver);
    require(spec.options.size() == 1 && spec.options[0] == std::string("lora=") + cleared,
            std::string("HTTP lora=") + cleared + " clears the startup LoRA stack");
  }

  cli::RenderSpec spec;
  cli::apply_spec_field(spec, "lora", "style_boost.safetensors:0.8:branch", cli::SpecPolicy::http_upload, nullptr,
                        &resolver);
  require(spec.options.size() == 1 && spec.options[0] == "lora=style_boost.safetensors:0.8:branch",
          "HTTP lora keeps a bare file name plus strength/branch suffixes");
  cli::apply_spec_field(spec, "lora", "detail_pass.safetensors:0.5:fold", cli::SpecPolicy::http_upload, nullptr,
                        &resolver);
  require(spec.options.size() == 2, "HTTP lora is repeatable, so a second entry appends instead of replacing");

  for (const char* bad : {"../evil.safetensors", "/etc/evil.safetensors", "C:\\evil.safetensors",
                          "sub/dir/lora.safetensors"}) {
    bool threw = false;
    try {
      cli::RenderSpec bad_spec;
      cli::apply_spec_field(bad_spec, "lora", bad, cli::SpecPolicy::http_upload, nullptr, &resolver);
    } catch (const cli::BadRequest& e) {
      threw = e.status == 400 &&
              std::string_view(e.what()).find("bare model identifier") != std::string_view::npos;
    }
    require(threw, std::string("HTTP lora=") + bad + " is rejected as a non-bare model id");
  }
}

void test_structured_refs_inpaint_and_refmods() {
  const check::ScratchDir td("serve_parity_137");
  const fs::path rm_dir = td.dir / "refmods";
  fs::create_directories(rm_dir);
  write_bytes(rm_dir / "hero.safetensors", "stub-refmod-bytes");
  write_bytes(rm_dir / "alpha.safetensors", "stub-refmod-alpha");
  const fs::path outside_refmod = td.dir / "outside.safetensors";
  write_bytes(outside_refmod, "outside-file-must-not-leak");
  std::error_code symlink_ec;
  fs::create_symlink(outside_refmod, rm_dir / "leak.safetensors", symlink_ec);
  const bool symlink_created = !symlink_ec;

  cli::RenderSpec captured{};
  cli::RenderBackend backend;
  backend.models_dir = td.dir;
  backend.default_model = "h3-test";
  backend.api_key = "secret-key-137";
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{20000, 24000}; };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    captured = spec;
    write_bytes(spec.out, "stub-png-bytes");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 1, 16, 16, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 16);
  server.start();
  server.set_ready(true);
  httplib::Client cli_http("127.0.0.1", server.port());
  const httplib::Headers auth = {{"Authorization", "Bearer secret-key-137"}};

  const auto rm_unauth = cli_http.Get("/v1/refmods");
  require(rm_unauth && rm_unauth->status == 401, "GET /v1/refmods returns 401 without Bearer token");

  const auto rm_res = cli_http.Get("/v1/refmods", auth);
  require(rm_res && rm_res->status == 200, "GET /v1/refmods returns 200");
  const auto rm_json = nlohmann::json::parse(rm_res->body);
  require(rm_json["object"] == "list" && rm_json["data"].size() == 2 &&
              rm_json["data"][0]["id"] == "alpha" && rm_json["data"][1]["id"] == "hero",
          "GET /v1/refmods lists refmods/*.safetensors sorted deterministically and ignores symlinks");
  if (symlink_created) {
    bool leaked = false;
    for (const auto& item : rm_json["data"])
      if (item["id"] == "leak") leaked = true;
    require(!leaked, "GET /v1/refmods must not follow a symlink out of refmods/");
  }

  const auto rm_post = cli_http.Post("/v1/refmods", auth, "{}", "application/json");
  require(rm_post && rm_post->status == 405 && rm_post->get_header_value("Allow") == "GET",
          "POST /v1/refmods returns 405 with Allow: GET");

  const std::string rgba_png_b64 =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
  const std::string png_b64 = "data:image/png;base64," + cli::base64::encode("stub-png-bytes");
  const nlohmann::json body = {
      {"prompt", "edit test"},
      {"size", "512x512"},
      {"canvas", png_b64},
      {"refs", nlohmann::json::array({{{"data", png_b64}, {"size", "1mp"}, {"prompt_only", true}, {"window", "0..1"}}})},
      {"inpaint_mask", rgba_png_b64},
      {"mask_invert", true},
      {"mask_grow", 6},
      {"mask_feather", 4},
  };
  const auto edit_res = cli_http.Post("/v1/images/edits", auth, body.dump(), "application/json");
  require(edit_res && edit_res->status == 200,
          "POST /v1/images/edits with structured refs & inpaint_mask succeeds: " + (edit_res ? edit_res->body : "null"));
  require(!captured.refs.empty() && captured.refs[0].find(":1mp:w0-1:prompt") != std::string::npos,
          "structured ref object attaches :size:w<range>:prompt suffixes");
  const auto mask_it = std::find_if(captured.options.begin(), captured.options.end(), [](const std::string& o) {
    return o.starts_with("mask=") && o.find("mask_alpha_") != std::string::npos &&
           o.find(":invert:grow=6:feather=4") != std::string::npos;
  });
  require(mask_it != captured.options.end(),
          "RGBA alpha inpaint_mask runs convert_openai_rgba_mask before appending modifiers");

  const nlohmann::json canvas_only = {
      {"prompt", "canvas only edit"},
      {"size", "512x512"},
      {"canvas", png_b64},
      {"inpaint_mask", png_b64},
  };
  const auto canvas_res = cli_http.Post("/v1/images/edits", auth, canvas_only.dump(), "application/json");
  require(canvas_res && canvas_res->status == 200, "POST /v1/images/edits accepts canvas + inpaint_mask without refs");

  const nlohmann::json structured_images = {
      {"prompt", "structured images"},
      {"size", "512x512"},
      {"images", nlohmann::json::array({{{"data", png_b64}, {"size", "max"}}})},
  };
  const auto simg_res = cli_http.Post("/v1/images/edits", auth, structured_images.dump(), "application/json");
  require(simg_res && simg_res->status == 200, "POST /v1/images/edits accepts structured objects in images[]");

  const nlohmann::json vid_body = {
      {"prompt", "video mask test"},
      {"size", "512x512"},
      {"frames", 5},
      {"canvas", png_b64},
      {"refs", nlohmann::json::array({{{"data", png_b64}, {"size", "1mp"}, {"window", "0..1"}}})},
      {"inpaint_mask", rgba_png_b64},
      {"mask_invert", true},
      {"mask_grow", 4},
      {"mask_feather", 2},
  };
  const auto vid_res = cli_http.Post("/v1/videos", auth, vid_body.dump(), "application/json");
  require(vid_res && (vid_res->status == 200 || vid_res->status == 202),
          "POST /v1/videos accepts structured refs + inpaint_mask + modifiers: " + (vid_res ? vid_res->body : "null"));

  const nlohmann::json vid_conflict = {
      {"prompt", "video mask conflict"},
      {"frames", 5},
      {"mask", png_b64},
      {"inpaint_mask", png_b64},
  };
  const auto vid_bad = cli_http.Post("/v1/videos", auth, vid_conflict.dump(), "application/json");
  require(vid_bad && vid_bad->status == 400, "POST /v1/videos rejects both mask and inpaint_mask");

  for (const nlohmann::json& bad : std::vector<nlohmann::json>{
           {{"prompt", "bad size"}, {"refs", nlohmann::json::array({{{"data", png_b64}, {"size", "1mp:prompt"}}})}},
           {{"prompt", "bad win"}, {"refs", nlohmann::json::array({{{"data", png_b64}, {"window", "0:prompt"}}})}},
           {{"prompt", "neg grow"}, {"canvas", png_b64}, {"inpaint_mask", png_b64}, {"mask_grow", -1}},
           {{"prompt", "huge feather"}, {"canvas", png_b64}, {"inpaint_mask", png_b64}, {"mask_feather", 9999}},
           {{"prompt", "both masks"}, {"canvas", png_b64}, {"mask", png_b64}, {"inpaint_mask", png_b64}},
           {{"prompt", "orphan mod"}, {"canvas", png_b64}, {"mask_invert", true}},
       }) {
    const auto bad_res = cli_http.Post("/v1/images/edits", auth, bad.dump(), "application/json");
    require(bad_res && bad_res->status == 400, "invalid edit payload must return 400: " + bad.dump());
  }
  server.stop();
}

socket_t open_sse_and_read_header(int port, const std::string& path) {
  httplib::Error conn_err = httplib::Error::Success;
  const auto fd = httplib::detail::create_client_socket(
      "127.0.0.1", "", port, AF_INET, false, false, nullptr, 5, 0, 5, 0, 5, 0, "", conn_err);
  require(fd != INVALID_SOCKET, "raw SSE TCP connect failed");
  const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  std::size_t off = 0;
  while (off < req.size()) {
    const auto n = ::send(fd, req.data() + off, static_cast<int>(req.size() - off), 0);
    require(n > 0, "raw SSE TCP send failed");
    off += static_cast<std::size_t>(n);
  }
  std::string buf;
  char tmp[1024];
  while (buf.find("event:") == std::string::npos) {
    const auto n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
    require(n > 0, "raw SSE closed before initial event arrived: " + buf);
    buf.append(tmp, static_cast<std::size_t>(n));
  }
  return fd;
}

void test_torture_abrupt_sse_disconnects() {
  TempDir tmp("serve_torture_sse_40");
  std::mutex mu;
  std::condition_variable cv;
  bool entered = false;
  bool release = false;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    if (on_progress) on_progress(25);
    {
      std::unique_lock<std::mutex> lk(mu);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [&] { return release; });
    }
    write_bytes(spec.out, "MP4");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 4, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 32);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  const auto post = c.Post("/v1/videos", R"({"prompt":"hold-for-sse","frames":4})", "application/json");
  require(post && post->status == 202, "enqueue video for 40 SSE disconnects");
  const std::string vid = nlohmann::json::parse(post->body).at("id").get<std::string>();
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return entered; });
  }

  // 40 abrupt raw-socket SSE disconnects in 2 waves of 20 against a 32-thread pool (zero sleep).
  for (int wave = 0; wave < 2; ++wave) {
    constexpr int k_wave = 20;
    std::barrier wave_gate(k_wave);
    std::vector<std::thread> clients;
    std::atomic<bool> wave_ok{true};
    clients.reserve(k_wave);
    for (int i = 0; i < k_wave; ++i) {
      clients.emplace_back([&] {
        try {
          const socket_t fd = open_sse_and_read_header(server.port(), "/v1/videos/" + vid + "/events");
          wave_gate.arrive_and_wait();
          httplib::detail::close_socket(fd);
        } catch (...) {
          wave_ok.store(false, std::memory_order_relaxed);
          wave_gate.arrive_and_wait();
        }
      });
    }
    for (auto& th : clients) th.join();
    require(wave_ok.load(), "SSE disconnect wave failed");
  }

  // While the video job is STILL blocked, /health must respond promptly (pool not starved!).
  httplib::Client probe("127.0.0.1", server.port());
  probe.set_read_timeout(5, 0);
  const auto health = probe.Get("/health");
  require(health && health->status == 200, "/health hung after 40 abrupt SSE disconnects (thread pool starved)");

  {
    std::lock_guard<std::mutex> lk(mu);
    release = true;
  }
  cv.notify_all();
  server.stop();
}

void test_torture_stop_with_active_sse_and_queued_jobs() {
  TempDir tmp("serve_torture_stop");
  std::mutex mu;
  std::condition_variable cv;
  bool entered = false;
  bool cancelled = false;
  std::vector<std::string> started_prompts;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.cancel = [&] {
    std::lock_guard<std::mutex> lk(mu);
    cancelled = true;
    cv.notify_all();
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(mu);
      started_prompts.push_back(spec.prompt);
    }
    if (on_progress) on_progress(10);
    {
      std::unique_lock<std::mutex> lk(mu);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [&] { return cancelled; });
    }
    throw std::runtime_error("cancelled");
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  const auto r0 = c.Post("/v1/videos", R"({"prompt":"active-job","frames":4})", "application/json");
  require(r0 && r0->status == 202, "enqueue active job");
  const std::string active_id = nlohmann::json::parse(r0->body).at("id").get<std::string>();
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return entered; });
  }
  for (const char* p : {"queued-1", "queued-2", "queued-3"}) {
    const auto rq = c.Post("/v1/videos", nlohmann::json{{"prompt", p}, {"frames", 4}}.dump(), "application/json");
    require(rq && rq->status == 202, "enqueue queued job");
  }

  // Keep an active SSE connection open while calling server.stop().
  const socket_t sse_fd = open_sse_and_read_header(server.port(), "/v1/videos/" + active_id + "/events");
  std::promise<bool> sse_eof;
  auto sse_fut = sse_eof.get_future();
  std::thread sse_reader([&] {
    char buf[512];
    for (;;) {
      const auto n = ::recv(sse_fd, buf, static_cast<int>(sizeof(buf)), 0);
      if (n <= 0) break;
    }
    httplib::detail::close_socket(sse_fd);
    sse_eof.set_value(true);
  });

  const auto t0 = std::chrono::steady_clock::now();
  server.stop();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  require(stop_ms < 5000, "server.stop() took too long with active SSE: " + std::to_string(stop_ms) + "ms");
  require(sse_fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "active SSE did not close on stop()");
  sse_reader.join();
  {
    std::lock_guard<std::mutex> lk(mu);
    require(cancelled, "server.stop() must invoke backend.cancel()");
    require(started_prompts.size() == 1 && started_prompts[0] == "active-job",
            "queued jobs must never start after server.stop()");
  }
}

void test_torture_concurrent_images_and_delete_videos() {
  TempDir tmp("serve_torture_img_del");
  std::mutex mu;
  std::condition_variable cv;
  bool vid_entered = false;
  bool vid_release = false;
  bool img_entered = false;
  bool img_release = false;
  std::atomic<int> cancel_calls{0};
  fs::path cancelled_vid_path;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.cancel = [&] { cancel_calls.fetch_add(1, std::memory_order_acq_rel); };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    if (spec.frames == 1) {
      {
        std::unique_lock<std::mutex> lk(mu);
        img_entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return img_release; });
      }
      write_bytes(spec.out, "PNG");
      return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 1, 64, 64, 0, 0};
    }
    {
      std::unique_lock<std::mutex> lk(mu);
      cancelled_vid_path = spec.out;
      vid_entered = true;
      cv.notify_all();
      cv.wait(lk, [&] { return vid_release; });
    }
    // Even if backend finishes writing output after DELETE cancelled it, ServerCore must remove the leaked artifact!
    write_bytes(spec.out, "MP4_LEAK_GUARD");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 4, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 16);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  const auto rv = c.Post("/v1/videos", R"({"prompt":"vid-to-delete","frames":4})", "application/json");
  require(rv && rv->status == 202, "enqueue video for concurrent image + delete");
  const std::string vid = nlohmann::json::parse(rv->body).at("id").get<std::string>();
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return vid_entered; });
  }

  std::promise<int> img_status;
  auto img_fut = img_status.get_future();
  std::thread img_thr([&] {
    httplib::Client ci("127.0.0.1", server.port());
    const auto ri = ci.Post("/v1/images/generations", R"({"prompt":"concurrent-img","size":"64x64"})", "application/json");
    img_status.set_value(ri ? ri->status : 0);
  });
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return img_entered; });
  }

  // DELETE /v1/videos/{id} while /v1/images is actively rendering must NOT trigger spurious backend.cancel().
  const auto del = c.Delete("/v1/videos/" + vid);
  require(del && del->status == 200, "DELETE /v1/videos/{id} returns 200");
  require(cancel_calls.load(std::memory_order_acquire) == 0,
          "DELETE /v1/videos/{id} must not cancel an in-flight /v1/images render");

  {
    std::lock_guard<std::mutex> lk(mu);
    img_release = true;
    vid_release = true;
  }
  cv.notify_all();
  require(img_fut.get() == 200, "concurrent /v1/images/generations must succeed with 200");
  img_thr.join();

  // Wait for worker to finish the cancelled job by submitting a fence video job and stopping cleanly.
  server.stop();
  require(!cancelled_vid_path.empty() && !fs::exists(cancelled_vid_path),
          "cancelled video job must delete its output file even if render returned normally");
}

void test_torture_cancel_during_set_and_needs_reconfigure() {
  TempDir tmp("serve_torture_reconfig_cancel");
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<bool> cancel_flag{false};
  bool in_set = false;
  std::vector<std::string> last_opts;
  int completed = 0;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.cancel = [&] {
    std::lock_guard<std::mutex> lk(mu);
    cancel_flag.store(true, std::memory_order_release);
    cv.notify_all();
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    // Mirrors execute_render + CancelScope: reset stale cancel flag at start, run set/reconfigure, fail cleanly if cancelled.
    struct Guard {
      std::atomic<bool>& flag;
      ~Guard() noexcept { flag.store(false, std::memory_order_release); }
    } g{cancel_flag};
    cancel_flag.store(false, std::memory_order_release);
    if (spec.prompt == "cancel-in-set") {
      std::unique_lock<std::mutex> lk(mu);
      in_set = true;
      cv.notify_all();
      cv.wait(lk, [&] { return cancel_flag.load(std::memory_order_acquire); });
      last_opts.clear();
      throw std::runtime_error("tela_set cancelled");
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      require(!cancel_flag.load(std::memory_order_acquire), "stale cancel flag leaked into next reconfigure/render");
      last_opts = spec.options;
      ++completed;
    }
    write_bytes(spec.out, "MP4_OK");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 4, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  const auto r1 = c.Post("/v1/videos", R"({"prompt":"cancel-in-set","frames":4})", "application/json");
  require(r1 && r1->status == 202, "enqueue job that will cancel during set");
  const std::string id1 = nlohmann::json::parse(r1->body).at("id").get<std::string>();
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return in_set; });
  }
  const auto del = c.Delete("/v1/videos/" + id1);
  require(del && del->status == 200, "DELETE cancels job during set/reconfigure");

  const auto r2 = c.Post("/v1/videos", R"({"prompt":"after-cancel","frames":4,"steps":4})", "application/json");
  require(r2 && r2->status == 202, "enqueue recovery job after cancel");
  const std::string id2 = nlohmann::json::parse(r2->body).at("id").get<std::string>();
  const auto sse2 = c.Get("/v1/videos/" + id2 + "/events");
  require(sse2 && sse2->status == 200 && sse2->body.find("event: completed") != std::string::npos,
          "recovery job after cancel-in-set must complete cleanly");
  {
    std::lock_guard<std::mutex> lk(mu);
    require(completed == 1, "expected exactly 1 completed recovery render");
  }
  server.stop();
}

void test_torture_unlocked_mp4_mux_barrier() {
  TempDir tmp("serve_torture_mux_barrier");

  // 1. Verify cli::copy_output creates an independent OwnedOutput snapshot safe after source mutation.
  std::vector<std::uint8_t> src_rgb(4u * 4u * 3u * 2u, 0xABu);
  std::vector<float> src_pcm(64u * 2u, 0.25f);
  tela_outputs raw{};
  raw.frames = src_rgb.data();
  raw.frame_count = 2;
  raw.width = 4;
  raw.height = 4;
  raw.audio = src_pcm.data();
  raw.audio_samples = 64;
  raw.audio_rate = 32000;
  const cli::OwnedOutput owned = cli::copy_output(raw);
  std::fill(src_rgb.begin(), src_rgb.end(), 0u);
  std::fill(src_pcm.begin(), src_pcm.end(), -1.0f);
  const tela_outputs view = owned.view();
  require(view.frames != nullptr && view.frames[0] == 0xABu && view.frames[src_rgb.size() - 1] == 0xABu,
          "OwnedOutput frames must survive source mutation");
  require(view.audio != nullptr && view.audio_samples == 64 && view.audio[0] == 0.25f,
          "OwnedOutput audio must survive source mutation");

  // 2. Deterministic std::barrier(2) proving POST /free acquires render_mu while MP4 mux is unlocked in progress.
  std::mutex render_mu;
  std::mutex mux_mu;
  std::condition_variable mux_cv;
  bool in_mux = false;
  std::barrier mux_gate(2);
  std::atomic<bool> free_ran_during_mux{false};

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.free_vram = [&]() -> std::pair<std::uint64_t, std::uint64_t> {
    std::lock_guard<std::mutex> lk(render_mu);
    free_ran_during_mux.store(true, std::memory_order_release);
    mux_gate.arrive_and_wait();
    return {20000, 24000};
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(render_mu);
      // Engine GPU render + copy_output completes here; render_mu is released before mux!
    }
    {
      std::lock_guard<std::mutex> lk(mux_mu);
      in_mux = true;
    }
    mux_cv.notify_all();
    mux_gate.arrive_and_wait();
    write_bytes(spec.out, "MP4_UNLOCKED");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, false, 2, 4, 4, 64, 32000};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  const auto rv = c.Post("/v1/videos", R"({"prompt":"unlocked-mux","frames":2})", "application/json");
  require(rv && rv->status == 202, "enqueue unlocked-mux video");
  const std::string vid = nlohmann::json::parse(rv->body).at("id").get<std::string>();
  {
    // Wait until the video worker has entered the unlocked mux phase before POST /free sets unload_in_progress.
    std::unique_lock<std::mutex> lk(mux_mu);
    require(mux_cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_mux; }),
            "unlocked-mux video entered mux phase");
  }

  const auto rf = c.Post("/free", "", "application/json");
  require(rf && rf->status == 200 && free_ran_during_mux.load(std::memory_order_acquire),
          "POST /free must acquire render_mu concurrently with unlocked MP4 mux");
  const auto sse = c.Get("/v1/videos/" + vid + "/events");
  require(sse && sse->status == 200 && sse->body.find("event: completed") != std::string::npos,
          "unlocked-mux video completes after barrier");
  server.stop();
}

void test_openai_100_parity_images_and_cors() {
  TempDir tmp("tela_openai_img_parity");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-img.safetensors", {"blocks.0.attn.qkv_proj.weight"});

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);
  std::mutex cap_mu;
  std::vector<cli::RenderSpec> seen_specs;
  int fail_on_call = 0;
  int call_idx = 0;

  std::vector<std::uint8_t> noisy_rgb(64u * 64u * 3u);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) {
      const std::size_t idx = (std::size_t(y) * 64u + std::size_t(x)) * 3u;
      const std::uint32_t h = static_cast<std::uint32_t>(x * 2654435761u ^ y * 2246822519u);
      noisy_rgb[idx + 0] = static_cast<std::uint8_t>((h >> 16) & 0xFFu);
      noisy_rgb[idx + 1] = static_cast<std::uint8_t>((h >> 8) & 0xFFu);
      noisy_rgb[idx + 2] = static_cast<std::uint8_t>(h & 0xFFu);
    }
  }
  tela_outputs noisy_out{};
  noisy_out.frames = noisy_rgb.data();
  noisy_out.frame_count = 1;
  noisy_out.width = 64;
  noisy_out.height = 64;

  require(has_ffmpeg(), "ffmpeg required on PATH for output_compression test");
  {
    const fs::path jpg_lo = tmp.dir / "q10.jpg";
    const fs::path jpg_hi = tmp.dir / "q95.jpg";
    const fs::path webp_lo = tmp.dir / "q10.webp";
    const fs::path webp_hi = tmp.dir / "q95.webp";
    engine::write_image(noisy_out, jpg_lo, {}, 10);
    engine::write_image(noisy_out, jpg_hi, {}, 95);
    engine::write_image(noisy_out, webp_lo, {}, 10);
    engine::write_image(noisy_out, webp_hi, {}, 95);
    require(fs::file_size(jpg_lo) < fs::file_size(jpg_hi),
            "write_image JPEG compression=10 must be strictly smaller than compression=95");
    require(fs::file_size(webp_lo) < fs::file_size(webp_hi),
            "write_image WebP compression=10 must be strictly smaller than compression=95");
    const engine::Picture back_j = engine::read_picture(jpg_lo);
    const engine::Picture back_w = engine::read_picture(webp_lo);
    require(back_j.width == 64 && back_j.height == 64 && back_w.width == 64 && back_w.height == 64,
            "compressed JPEG/WebP images decode cleanly");
  }

  cli::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.default_model = "minimax-h3-img.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.cors_origin = "https://sdk.example.com";
  backend.max_image_artifacts = 8;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    int my_call = 0;
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      my_call = ++call_idx;
      seen_specs.push_back(spec);
      if (fail_on_call > 0 && my_call == fail_on_call) throw std::runtime_error("injected n-render failure");
    }
    if (spec.output_compression >= 0) {
      cli::write_output_media(noisy_out, spec.out, {}, 24.0, {}, {}, spec.output_compression);
    } else {
      write_bytes(spec.out, "IMG_" + std::to_string(spec.seed));
    }
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 1, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  const auto opt = c.Options("/v1/images/generations", httplib::Headers{{"Origin", "https://sdk.example.com"}});
  require(opt && opt->status == 204, "OPTIONS preflight returns 204");
  const std::string allow_hdrs = opt->get_header_value("Access-Control-Allow-Headers");
  for (const char* hdr : {"OpenAI-Organization", "OpenAI-Project", "x-stainless-arch", "x-stainless-lang",
                          "x-stainless-os", "x-stainless-package-version", "x-stainless-retry-count",
                          "x-stainless-runtime", "x-stainless-runtime-version", "x-stainless-timeout"}) {
    require(allow_hdrs.find(hdr) != std::string::npos,
            std::string("CORS Access-Control-Allow-Headers missing ") + hdr + " (got: " + allow_hdrs + ")");
  }

  const auto r_b1 = c.Post("/v1/images/generations",
                           R"({"prompt":"portrait","safety_identifier":"u_hash_1","complexity":"high"})",
                           "application/json");
  require(r_b1 && r_b1->status == 200, "safety_identifier and complexity accepted on JSON generations");
  const auto j_b1 = nlohmann::json::parse(r_b1->body);
  require(j_b1["model"] == "minimax-h3-img.safetensors" && j_b1["background"] == "opaque",
          "ImagesResponse emits resolved model and background=opaque");

  const int calls_before_bad = call_idx;
  for (const char* bad_n : {R"({"prompt":"x","n":4294967297})", R"({"prompt":"x","n":0})",
                            R"({"prompt":"x","n":11})", R"({"prompt":"x","n":true})",
                            R"({"prompt":"x","n":1.5})"}) {
    const auto r = c.Post("/v1/images/generations", bad_n, "application/json");
    require(r && r->status == 400 && nlohmann::json::parse(r->body)["error"]["param"] == "n",
            std::string("invalid n must fail with 400 param=n: ") + bad_n);
  }
  for (const char* bad_c : {R"({"prompt":"x","output_compression":4294967297})",
                            R"({"prompt":"x","output_compression":-1})",
                            R"({"prompt":"x","output_compression":101})",
                            R"({"prompt":"x","output_compression":true})",
                            R"({"prompt":"x","output_compression":50.5})"}) {
    const auto r = c.Post("/v1/images/generations", bad_c, "application/json");
    require(r && r->status == 400 && nlohmann::json::parse(r->body)["error"]["param"] == "output_compression",
            std::string("invalid output_compression must fail with 400 param=output_compression: ") + bad_c);
  }
  require(call_idx == calls_before_bad, "invalid n/output_compression must never invoke backend");

  {
    seen_specs.clear();
    const auto r_n3 = c.Post("/v1/images/generations",
                             R"({"prompt":"batch","n":3,"seed":100,"response_format":"b64_json"})",
                             "application/json");
    require(r_n3 && r_n3->status == 200, "n=3 b64_json returns 200");
    const auto j_n3 = nlohmann::json::parse(r_n3->body);
    require(j_n3["data"].size() == 3 && seen_specs.size() == 3, "n=3 renders 3 images");
    require(seen_specs[0].seed == 100 && seen_specs[1].seed == 101 && seen_specs[2].seed == 102,
            "n=3 derives deterministic incremented seeds 100, 101, 102");
    require(cli::base64::decode(j_n3["data"][0]["b64_json"].get<std::string>()) == "IMG_100" &&
                cli::base64::decode(j_n3["data"][2]["b64_json"].get<std::string>()) == "IMG_102",
            "n=3 returns distinct per-image b64_json payloads");

    seen_specs.clear();
    const auto r_s64_1 = c.Post("/v1/images/generations",
                                R"({"prompt":"seed64-1","n":1,"seed":5000000000})", "application/json");
    require(r_s64_1 && r_s64_1->status == 200 && seen_specs.size() == 1 && seen_specs[0].seed == 5000000000ULL,
            "64-bit seed 5000000000 preserved intact on n=1");
    seen_specs.clear();
    const auto r_s64_2 = c.Post("/v1/images/generations",
                                R"({"prompt":"seed64-2","n":2,"seed":5000000000})", "application/json");
    require(r_s64_2 && r_s64_2->status == 200 && seen_specs.size() == 2 &&
                seen_specs[0].seed == 5000000000ULL && seen_specs[1].seed == 5000000001ULL,
            "64-bit seed 5000000000 increments to 5000000001 on n=2 without 32-bit truncation");

    const auto r_url = c.Post("/v1/images/generations",
                              R"({"prompt":"batch-url","n":2,"seed":50,"response_format":"url"})",
                              "application/json");
    require(r_url && r_url->status == 200, "n=2 url returns 200");
    const auto j_url = nlohmann::json::parse(r_url->body);
    require(j_url["data"].size() == 2, "n=2 url returns 2 URL entries");
    for (const auto& item : j_url["data"]) {
      const std::string u = item["url"].get<std::string>();
      const auto g = c.Get(u.substr(u.find("/v1/images/")));
      require(g && g->status == 200, "each n=2 URL artifact streams 200");
    }

    const std::size_t files_before_unwind = count_dir_files(tmp.dir / "work");
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      fail_on_call = call_idx + 2;
    }
    const auto r_fail = c.Post("/v1/images/generations",
                               R"({"prompt":"unwind","n":3,"response_format":"url"})",
                               "application/json");
    {
      std::lock_guard<std::mutex> lk(cap_mu);
      fail_on_call = 0;
    }
    require(r_fail && r_fail->status == 500, "mid-batch failure returns 500");
    require(count_dir_files(tmp.dir / "work") == files_before_unwind,
            "failed n=3 batch must unwind cleanly with zero leaked temp/staged artifacts");
  }

  {
    const auto r_lo = c.Post("/v1/images/generations",
                             R"({"prompt":"comp","output_format":"jpeg","output_compression":10})",
                             "application/json");
    const auto r_hi = c.Post("/v1/images/generations",
                             R"({"prompt":"comp","output_format":"jpeg","output_compression":95})",
                             "application/json");
    require(r_lo && r_lo->status == 200 && r_hi && r_hi->status == 200, "HTTP output_compression JPEG 200");
    const std::string bytes_lo = cli::base64::decode(nlohmann::json::parse(r_lo->body)["data"][0]["b64_json"].get<std::string>());
    const std::string bytes_hi = cli::base64::decode(nlohmann::json::parse(r_hi->body)["data"][0]["b64_json"].get<std::string>());
    require(bytes_lo.size() < bytes_hi.size(), "HTTP output_compression=10 produces smaller JPEG than 95");
  }

  {
    seen_specs.clear();
    const std::string b = "----TelaNoFilenameEdit";
    const std::string body =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"Model\"\r\n\r\nminimax-h3-img\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nrelight\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"n\"\r\n\r\n2\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"safety_identifier\"\r\n\r\nsid_9\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"complexity\"\r\n\r\nmedium\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"image\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" + b + "--\r\n";
    const auto r_nf = c.Post("/v1/images/edits", body, "multipart/form-data; boundary=" + b);
    require(r_nf && r_nf->status == 200, "filename-less multipart image tuple returns 200: " + (r_nf ? r_nf->body : "null"));
    const auto j_nf = nlohmann::json::parse(r_nf->body);
    require(j_nf["data"].size() == 2 && j_nf["model"] == "minimax-h3-img.safetensors",
            "multipart n=2 + case-insensitive Model returns 2 items and resolved model");
    require(!seen_specs.empty() && seen_specs[0].refs.size() == 1 && fs::path(seen_specs[0].refs[0]).extension() == ".png",
            "filename-less multipart image materialized as .png");

    const std::string evil_body =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nevil\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\n/etc/passwd\r\n--" + b + "--\r\n";
    const auto r_evil = c.Post("/v1/images/edits", evil_body, "multipart/form-data; boundary=" + b);
    require(r_evil && r_evil->status == 400, "filename-less local path in image field must still return 400");
  }

  server.stop();
}

void test_openai_100_parity_videos_and_remix() {
  TempDir tmp("tela_openai_vid_parity");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-ref2va-int4.safetensors",
                         {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16);
  const std::string fake_mp4("\x00\x00\x00\x18" "ftypmp42\x00\x00\x00\x00mp42", 20);
  const std::string rgba_png = cli::base64::decode(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");

  std::mutex mu;
  std::condition_variable cv;
  bool hold = false;
  bool entered = false;
  bool fail_next = false;
  std::vector<cli::RenderSpec> captured_specs;
  std::string captured_remix_ref_bytes;
  float custom_fps = 16.f;

  cli::RenderBackend backend;
  backend.models_dir = tmp.dir / "models";
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.work_dir = tmp.dir / "work";
  backend.job_ttl_s = 1800;
  backend.resolve_spec = [&](std::string_view) -> std::optional<engine::ModelSpec> {
    return engine::ModelSpec{.family = "h3", .default_fps = custom_fps, .supports_video = true, .supports_image = true};
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(mu);
      captured_specs.push_back(spec);
      if (spec.prompt == "remix-after-parent-delete" && !spec.refs.empty()) {
        std::ifstream in(spec.refs[0], std::ios::binary);
        captured_remix_ref_bytes.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      }
      if (fail_next) {
        fail_next = false;
        throw std::runtime_error("simulated video failure");
      }
    }
    if (spec.prompt == "hold-video") {
      std::unique_lock<std::mutex> lk(mu);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [&] { return !hold; });
    }
    write_bytes(spec.out, fake_mp4);
    return cli::RenderResult{spec.out, 2.0, 1.0, 0.1, 0.0, 0.0, 0.5, 0.2, 0.1, false,
                             spec.frames > 0 ? spec.frames : 64, spec.width > 0 ? spec.width : 720,
                             spec.height > 0 ? spec.height : 1280, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  auto wait_status = [&](const std::string& id, std::string_view want) -> nlohmann::json {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    nlohmann::json last;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto g = c.Get("/v1/videos/" + id);
      require(g && g->status == 200, "GET /v1/videos/{id} 200");
      last = nlohmann::json::parse(g->body);
      if (last["status"].get<std::string>() == want) return last;
      std::this_thread::yield();
    }
    return last;
  };

  require(c.Get("/v1/models/a/b")->status == 404, "GET /v1/models/a/b returns 404");
  require(c.Get("/v1/videos/vid_1/unknown")->status == 404, "GET /v1/videos/{id}/unknown returns 404");
  require(c.Post("/v1/videos/vid_1/unknown", "{}", "application/json")->status == 404,
          "POST /v1/videos/{id}/unknown returns 404 (not 405)");
  require(c.Delete("/v1/videos/vid_1/unknown")->status == 404, "DELETE /v1/videos/{id}/unknown returns 404");
  require(c.Get("/v1/videos/vid_1/a/content")->status == 404, "GET /v1/videos/a/b/content returns 404");
  const auto r_remix_get = c.Get("/v1/videos/vid_1/remix");
  require(r_remix_get && r_remix_get->status == 405 && r_remix_get->get_header_value("Allow") == "POST",
          "GET /v1/videos/{id}/remix returns 405 Allow: POST");
  const auto r_vid_post = c.Post("/v1/videos/vid_1", "{}", "application/json");
  require(r_vid_post && r_vid_post->status == 405 && r_vid_post->get_header_value("Allow") == "GET, DELETE",
          "POST /v1/videos/{id} returns 405 Allow: GET, DELETE");

  {
    const auto r_def = c.Post("/v1/videos", R"({"prompt":"default-fields"})", "application/json");
    require(r_def && r_def->status == 202, "omitted size/seconds returns 202");
    const auto j_def = nlohmann::json::parse(r_def->body);
    require(j_def["prompt"] == "default-fields" && !j_def["size"].get<std::string>().empty() &&
                j_def["seconds"].get<std::string>() != "0",
            "Video object emits prompt, non-empty size, and non-zero seconds while queued");
    require(wait_status(j_def["id"].get<std::string>(), "completed")["status"] == "completed", "default-fields completed");

    const auto r_fps = c.Post("/v1/videos", R"({"prompt":"fps16","frames":48})", "application/json");
    require(r_fps && r_fps->status == 202, "48 frames at 16fps returns 202");
    const auto j_fps = nlohmann::json::parse(r_fps->body);
    require(j_fps["seconds"] == "3", "rec.fps from mspec->default_fps (16fps) yields 48/16 = '3' seconds");
    require(wait_status(j_fps["id"].get<std::string>(), "completed")["status"] == "completed", "fps16 completed");
  }

  {
    const std::string b = "----TelaVidMulti";
    const std::string data_uri = "data:image/png;base64," + cli::base64::encode(fake_png);

    const std::string mp_body =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"Model\"\r\n\r\nminimax-h3-ref2va-int4\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nfull-multipart-vid\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"frames\"\r\n\r\n16\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"input_reference\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"input_reference[image_url]\"\r\n\r\n" + data_uri + "\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"video\"; filename=\"guide.mp4\"\r\nContent-Type: video/mp4\r\n\r\n" +
        fake_mp4 + "\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"canvas\"; filename=\"cv.png\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"m.png\"\r\nContent-Type: image/png\r\n\r\n" +
        rgba_png + "\r\n--" + b + "--\r\n";
    const auto r_mp = c.Post("/v1/videos", mp_body, "multipart/form-data; boundary=" + b);
    require(r_mp && r_mp->status == 202, "multipart videos returns 202: " + (r_mp ? r_mp->body : "null"));
    const std::string mp_id = nlohmann::json::parse(r_mp->body)["id"].get<std::string>();
    require(wait_status(mp_id, "completed")["status"] == "completed", "multipart video completed");
    {
      std::lock_guard<std::mutex> lk(mu);
      const cli::RenderSpec& sp = captured_specs.back();
      require(sp.model == "minimax-h3-ref2va-int4.safetensors", "case-insensitive multipart Model resolved");
      require(sp.refs.size() == 3 && fs::path(sp.refs[0]).extension() == ".png" &&
                  fs::path(sp.refs[1]).extension() == ".png" && fs::path(sp.refs[2]).extension() == ".mp4",
              "multipart video captured filename-less input_reference, input_reference[image_url], and -F video=@");
      require(!cli::find_option_value(sp.options, "canvas").empty(), "upload_only OptionDef canvas materialized via multipart");
      const std::string mv = cli::find_option_value(sp.options, "mask");
      require(mv.find("mask_alpha_") != std::string::npos, "multipart video mask wired through wire_mask RGBA conversion");
    }

    const std::string mp_fid =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"input_reference[file_id]\"\r\n\r\nfile-abc\r\n--" + b + "--\r\n";
    const auto r_fid = c.Post("/v1/videos", mp_fid, "multipart/form-data; boundary=" + b);
    require(r_fid && r_fid->status == 400 && nlohmann::json::parse(r_fid->body)["error"]["code"] == "invalid_value",
            "multipart input_reference[file_id] rejected with 400 invalid_value");

    const std::string mp_bad_file =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--" +
        b + "\r\nContent-Disposition: form-data; name=\"steps\"; filename=\"s.txt\"\r\nContent-Type: text/plain\r\n\r\n4\r\n--" +
        b + "--\r\n";
    const auto r_bf = c.Post("/v1/videos", mp_bad_file, "multipart/form-data; boundary=" + b);
    require(r_bf && r_bf->status == 400, "file upload on non-upload_only option rejected with 400");

    const auto r_jobj = c.Post(
        "/v1/videos",
        nlohmann::json{{"prompt", "json-ref-obj"}, {"frames", 16}, {"input_reference", {{"image_url", data_uri}}}}.dump(),
        "application/json");
    require(r_jobj && r_jobj->status == 202, "JSON input_reference object {image_url} returns 202");
    require(wait_status(nlohmann::json::parse(r_jobj->body)["id"].get<std::string>(), "completed")["status"] == "completed",
            "json-ref-obj completed");
    const auto r_jfid = c.Post(
        "/v1/videos",
        nlohmann::json{{"prompt", "json-ref-fid"}, {"input_reference", {{"file_id", "file-123"}}}}.dump(),
        "application/json");
    require(r_jfid && r_jfid->status == 400 && nlohmann::json::parse(r_jfid->body)["error"]["code"] == "invalid_value",
            "JSON input_reference {file_id} returns 400 invalid_value");
  }

  {
    {
      std::lock_guard<std::mutex> lk(mu);
      fail_next = true;
    }
    const auto r_fail = c.Post("/v1/videos", R"({"prompt":"will-fail","frames":16})", "application/json");
    require(r_fail && r_fail->status == 202, "enqueue failing job");
    const std::string id_fail = nlohmann::json::parse(r_fail->body)["id"].get<std::string>();
    const auto j_fail = wait_status(id_fail, "failed");
    require(j_fail["completed_at"].is_null() && j_fail["expires_at"].is_number_integer(),
            "failed Video keeps completed_at=null and still populates expires_at");
    const auto g_fail_hdr = c.Get("/v1/videos/" + id_fail);
    require(g_fail_hdr && g_fail_hdr->get_header_value("openai-poll-after-ms").empty(),
            "terminal failed Video omits openai-poll-after-ms");
    const auto fail_content = c.Get("/v1/videos/" + id_fail + "/content");
    require(fail_content && fail_content->status == 400 &&
                nlohmann::json::parse(fail_content->body)["error"]["code"] == "video_failed",
            "GET /content on failed job returns 400 code=video_failed");
    const auto fail_remix = c.Post("/v1/videos/" + id_fail + "/remix", R"({"prompt":"remix-fail"})", "application/json");
    require(fail_remix && fail_remix->status == 400, "POST /remix on failed job returns 400");
  }

  {
    {
      std::lock_guard<std::mutex> lk(mu);
      hold = true;
      entered = false;
    }
    const auto r_hold = c.Post("/v1/videos", R"({"prompt":"hold-video","size":"640x480","frames":32})", "application/json");
    require(r_hold && r_hold->status == 202, "enqueue held video");
    const std::string id_hold = nlohmann::json::parse(r_hold->body)["id"].get<std::string>();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return entered; });
    }
    const auto g_poll = c.Get("/v1/videos/" + id_hold);
    require(g_poll && g_poll->status == 200 && g_poll->get_header_value("openai-poll-after-ms") == "1000",
            "GET /v1/videos/{id} emits openai-poll-after-ms: 1000 while in_progress");
    const auto c_409 = c.Get("/v1/videos/" + id_hold + "/content");
    require(c_409 && c_409->status == 409 && c_409->get_header_value("x-should-retry") == "false",
            "GET /content while in_progress returns 409 with x-should-retry: false");
    const auto d_409 = c.Delete("/v1/videos/" + id_hold);
    require(d_409 && d_409->status == 409 && d_409->get_header_value("x-should-retry") == "false",
            "DELETE while in_progress without cancel hook returns 409 with x-should-retry: false");
    const auto r_inprog_remix = c.Post("/v1/videos/" + id_hold + "/remix", R"({"prompt":"too-early"})", "application/json");
    require(r_inprog_remix && r_inprog_remix->status == 400, "POST /remix while in_progress returns 400");

    {
      std::lock_guard<std::mutex> lk(mu);
      hold = false;
    }
    cv.notify_all();
    const auto done_parent = wait_status(id_hold, "completed");
    require(done_parent["status"] == "completed", "held parent video completed");
    const auto g_done = c.Get("/v1/videos/" + id_hold);
    require(g_done && g_done->get_header_value("openai-poll-after-ms").empty(),
            "completed Video omits openai-poll-after-ms");

    require(c.Post("/v1/videos/vid_missing/remix", R"({"prompt":"x"})", "application/json")->status == 404,
            "POST /remix on missing video returns 404");

    {
      std::lock_guard<std::mutex> lk(mu);
      hold = true;
      entered = false;
    }
    const auto r_blk = c.Post("/v1/videos", R"({"prompt":"hold-video","frames":16})", "application/json");
    require(r_blk && r_blk->status == 202, "enqueue blocker video");
    const std::string id_blk = nlohmann::json::parse(r_blk->body)["id"].get<std::string>();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return entered; });
    }
    const auto r_rmx = c.Post("/v1/videos/" + id_hold + "/remix",
                              R"({"prompt":"remix-after-parent-delete"})", "application/json");
    require(r_rmx && r_rmx->status == 202, "POST /v1/videos/{id}/remix returns 202: " + (r_rmx ? r_rmx->body : "null"));
    const auto j_rmx = nlohmann::json::parse(r_rmx->body);
    require(j_rmx["remixed_from_video_id"] == id_hold && j_rmx["size"] == "640x480" &&
                j_rmx["prompt"] == "remix-after-parent-delete",
            "remix Video records remixed_from_video_id, prompt, and inherits parent size");
    const std::string id_rmx = j_rmx["id"].get<std::string>();

    const auto del_parent = c.Delete("/v1/videos/" + id_hold);
    require(del_parent && del_parent->status == 200, "DELETE parent video while remix is queued succeeds");
    {
      std::lock_guard<std::mutex> lk(mu);
      hold = false;
    }
    cv.notify_all();
    require(wait_status(id_blk, "completed")["status"] == "completed", "blocker video completed");
    require(wait_status(id_rmx, "completed")["status"] == "completed", "remix video completed after parent deletion");
    {
      std::lock_guard<std::mutex> lk(mu);
      require(captured_remix_ref_bytes == fake_mp4,
              "remix backend received intact copied parent MP4 bytes even after parent DELETE");
    }

    const auto r_mp_parent = c.Post("/v1/videos", R"({"prompt":"mp-parent","size":"1.0mp","frames":16})", "application/json");
    require(r_mp_parent && r_mp_parent->status == 202, "enqueue 1.0mp parent video");
    const std::string id_mp_parent = nlohmann::json::parse(r_mp_parent->body)["id"].get<std::string>();
    require(wait_status(id_mp_parent, "completed")["status"] == "completed", "1.0mp parent completed");

    const std::size_t files_before_bad_rmx = count_dir_files(tmp.dir / "work");
    const auto r_bad_rmx = c.Post("/v1/videos/" + id_mp_parent + "/remix", R"({"prompt":"x","unknown_key":1})",
                                  "application/json");
    require(r_bad_rmx && r_bad_rmx->status == 400, "invalid remix request fails with 400");
    require(count_dir_files(tmp.dir / "work") == files_before_bad_rmx,
            "invalid remix request must not copy parent video or leak temp files");

    const auto r_mp_rmx = c.Post("/v1/videos/" + id_mp_parent + "/remix", R"({"prompt":"mp-remix"})", "application/json");
    require(r_mp_rmx && r_mp_rmx->status == 202, "remix of 1.0mp parent returns 202");
    const std::string id_mp_rmx = nlohmann::json::parse(r_mp_rmx->body)["id"].get<std::string>();
    require(wait_status(id_mp_rmx, "completed")["status"] == "completed", "1.0mp remix completed");
    {
      std::lock_guard<std::mutex> lk(mu);
      const cli::RenderSpec& sp = captured_specs.back();
      require(sp.size == "1.0mp" && cli::find_option_value(sp.options, "megapixels") == "1.0",
              "remix inherits 1.0mp size with megapixels=1.0 option intact");
    }
  }

  server.stop();

  {
    cli::RenderBackend ttl_backend;
    ttl_backend.default_model = "h3-test";
    ttl_backend.work_dir = tmp.dir / "work_ttl";
    ttl_backend.job_ttl_s = 2;
    ttl_backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
      write_bytes(spec.out, fake_mp4);
      return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 16, 64, 64, 0, 0};
    };
    cli::HttpServer ttl_server(std::move(ttl_backend), "127.0.0.1", 0, 4);
    ttl_server.start();
    httplib::Client tc("127.0.0.1", ttl_server.port());
    const auto r_exp = tc.Post("/v1/videos", R"({"prompt":"expire-me","frames":16})", "application/json");
    require(r_exp && r_exp->status == 202, "enqueue expiring job");
    const std::string exp_id = nlohmann::json::parse(r_exp->body)["id"].get<std::string>();
    std::int64_t exp_ts = 0;
    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < wait_end) {
      const auto g = tc.Get("/v1/videos/" + exp_id);
      const auto j = nlohmann::json::parse(g->body);
      if (j["status"] == "completed") {
        exp_ts = j["expires_at"].get<std::int64_t>();
        break;
      }
      std::this_thread::yield();
    }
    require(exp_ts > 0, "expiring job completed with expires_at");
    while (cli::unix_now() < exp_ts) std::this_thread::yield();
    const auto ev_exp = tc.Get("/v1/videos/" + exp_id + "/events");
    require(ev_exp && ev_exp->status == 404, "GET /events on expired video job reaps and returns 404");
    const auto del_exp = tc.Delete("/v1/videos/" + exp_id);
    require(del_exp && del_exp->status == 404, "DELETE on expired video job reaps and returns 404");
    ttl_server.stop();
  }
}

void test_weighted_multistage_sse_progress() {
  const TempDir tmp("tela_multistage_sse");
  const auto bands = engine::compute_progress_bands(std::array<double, 2>{17.0, 8.0});
  require(bands.size() == 2, "two bands for 17+8");

  {
    std::vector<int> direct;
    const cli::ProgressFn on_pct = [&](int p) { direct.push_back(p); };
    tela_engine stub{};
    cli::ProgressRelay relay{&on_pct, &stub, 0};

    auto emit = [&](tela_stage st, int step = 0, int steps = 0, int block = 0, int blocks = 0) {
      tela_progress_event ev{};
      ev.stage = st, ev.step = step, ev.steps = steps, ev.block = block, ev.blocks = blocks;
      cli::ProgressRelay::callback(&relay, &ev);
    };
    emit(TELA_STAGE_ENCODE_START);
    emit(TELA_STAGE_ENCODE_DONE);
    {
      engine::ScopedProgressBand p0(&stub.progress_bands, bands[0]);
      emit(TELA_STAGE_SAMPLE_START);
      for (int s = 0; s < 17; ++s) emit(TELA_STAGE_STEP_X0, s, 17);
    }
    const int after_pass0 = relay.last_pct;
    require(after_pass0 >= 62 && after_pass0 <= 65,
            "pass 0 of 17+8 ends near 64% (not 85%), got " + std::to_string(after_pass0));
    {
      engine::ScopedProgressBand p1(&stub.progress_bands, bands[1]);
      emit(TELA_STAGE_SAMPLE_START);
      for (int s = 0; s < 8; ++s) emit(TELA_STAGE_STEP_X0, s, 8);
    }
    require(relay.last_pct == 85, "pass 1 of 17+8 reaches 85%, got " + std::to_string(relay.last_pct));
    emit(TELA_STAGE_DECODE_START);
    emit(TELA_STAGE_DECODE_DONE);
    emit(TELA_STAGE_DONE);
    require(relay.last_pct == 99, "final stage reaches 99%");
    for (std::size_t i = 1; i < direct.size(); ++i)
      require(direct[i] > direct[i - 1], "ProgressRelay emits strictly monotonic percentages");
  }

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool allow_pass0 = false;
  bool allow_pass1 = false;
  bool allow_done = false;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    auto wait_flag = [&](bool& flag) {
      std::unique_lock<std::mutex> lk(gate_mu);
      gate_cv.wait(lk, [&] { return flag; });
    };
    wait_flag(allow_pass0);
    tela_engine stub{};
    cli::ProgressRelay relay{&on_progress, &stub, 0};
    auto emit = [&](tela_stage st, int step = 0, int steps = 0) {
      tela_progress_event ev{};
      ev.stage = st, ev.step = step, ev.steps = steps;
      cli::ProgressRelay::callback(&relay, &ev);
    };
    emit(TELA_STAGE_ENCODE_START);
    emit(TELA_STAGE_ENCODE_DONE);
    {
      engine::ScopedProgressBand p0(&stub.progress_bands, bands[0]);
      emit(TELA_STAGE_SAMPLE_START);
      for (int s = 0; s < 17; ++s) emit(TELA_STAGE_STEP_X0, s, 17);
    }
    wait_flag(allow_pass1);
    {
      engine::ScopedProgressBand p1(&stub.progress_bands, bands[1]);
      emit(TELA_STAGE_SAMPLE_START);
      for (int s = 0; s < 8; ++s) emit(TELA_STAGE_STEP_X0, s, 8);
    }
    wait_flag(allow_done);
    emit(TELA_STAGE_DECODE_START);
    emit(TELA_STAGE_DECODE_DONE);
    emit(TELA_STAGE_DONE);
    write_bytes(spec.out, "MP4");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 16, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  const auto created = c.Post("/v1/videos", R"({"prompt":"two-stage","frames":16})", "application/json");
  require(created && created->status == 202, "enqueue two-stage video job");
  const std::string id = nlohmann::json::parse(created->body)["id"].get<std::string>();

  std::vector<int> sse_progress;
  std::string sse_buf;
  bool saw_pass0 = false;
  bool saw_pass1 = false;
  const auto ev_res = c.Get("/v1/videos/" + id + "/events", [&](const char* data, std::size_t len) {
    sse_buf.append(data, len);
    for (std::size_t pos = sse_buf.find("\n\n"); pos != std::string::npos; pos = sse_buf.find("\n\n")) {
      const std::string block = sse_buf.substr(0, pos);
      sse_buf.erase(0, pos + 2);
      const std::size_t dpos = block.find("data: ");
      if (dpos != std::string::npos) {
        const auto j = nlohmann::json::parse(block.substr(dpos + 6));
        if (j.contains("progress")) {
          const int pct = j["progress"].get<int>();
          sse_progress.push_back(pct);
          bool notify = false;
          {
            std::lock_guard<std::mutex> lk(gate_mu);
            if (!allow_pass0) {
              allow_pass0 = true;
              notify = true;
            }
            if (pct >= 62 && pct <= 65 && !allow_pass1) {
              saw_pass0 = true;
              allow_pass1 = true;
              notify = true;
            }
            if (pct == 85 && !allow_done) {
              saw_pass1 = true;
              allow_done = true;
              notify = true;
            }
          }
          if (notify) gate_cv.notify_all();
        }
      }
    }
    return true;
  });
  {
    std::lock_guard<std::mutex> lk(gate_mu);
    allow_pass0 = allow_pass1 = allow_done = true;
  }
  gate_cv.notify_all();
  server.stop();

  require(ev_res && ev_res->status == 200, "SSE stream completed cleanly");
  require(saw_pass0 && saw_pass1 && !sse_progress.empty() && sse_progress.back() == 100,
          "SSE observed pass-0 (~64%), pass-1 (85%), and 100% completion");
  for (std::size_t i = 1; i < sse_progress.size(); ++i)
    require(sse_progress[i] >= sse_progress[i - 1], "SSE progress must be monotonic across both passes");
}

void test_start_free_and_idle_unload() {
  {
    const cli::ServeConfig def = cli::parse_serve_args({});
    require(!def.start_free && def.idle_unload_seconds == 0, "defaults: start_free=false, idle_unload_seconds=0");
    const cli::ServeConfig on = cli::parse_serve_args({"--start-free", "--idle-unload-seconds", "45"});
    require(on.start_free && on.idle_unload_seconds == 45, "parse --start-free and --idle-unload-seconds");
    const cli::ServeConfig eq = cli::parse_serve_args({"--start-free=on", "--idle-unload-seconds=0"});
    require(eq.start_free && eq.idle_unload_seconds == 0, "parse = form with 0");
    for (const char* bad : {"-1", "-60", "nan", "NaN", "1.5", "abc", ""}) {
      const std::string err = check::error_of([&] {
        (void)cli::parse_serve_args({"--idle-unload-seconds", bad});
      });
      require(!err.empty(), std::string("reject invalid --idle-unload-seconds=") + bad);
    }
  }

  const TempDir tmp("tela_start_free_idle");
  std::mutex st_mu;
  std::condition_variable st_cv;
  bool hold_render = false;
  bool in_render = false;
  int free_count = 0;
  int render_count = 0;
  bool overlapped_free = false;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.start_free = true;
  backend.idle_unload_ms = 60;
  backend.vram_mb = [&] {
    std::lock_guard<std::mutex> lk(st_mu);
    return std::pair<std::uint64_t, std::uint64_t>{render_count > free_count ? 4096 : 16384, 16384};
  };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> lk(st_mu);
    if (in_render) overlapped_free = true;
    ++free_count;
    st_cv.notify_all();
    return std::pair<std::uint64_t, std::uint64_t>{16384, 16384};
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    {
      std::unique_lock<std::mutex> lk(st_mu);
      in_render = true;
      ++render_count;
      st_cv.notify_all();
      st_cv.wait(lk, [&] { return !hold_render; });
      in_render = false;
    }
    write_bytes(spec.out, "PNG_OR_MP4");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false,
                             spec.frames > 0 ? spec.frames : 1, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  const auto h0 = c.Get("/health");
  require(h0 && h0->status == 200, "GET /health 200 on --start-free");
  const auto hj0 = nlohmann::json::parse(h0->body);
  require(!hj0["vram_loaded"].get<bool>(), "--start-free begins with vram_loaded=false");
  {
    std::unique_lock<std::mutex> lk(st_mu);
    const bool spurious = st_cv.wait_for(lk, std::chrono::milliseconds(140), [&] { return free_count > 0; });
    require(!spurious && free_count == 0, "--start-free must not spuriously call free_vram before first render");
  }

  const auto img1 = c.Post("/v1/images/generations", R"({"prompt":"first","width":64,"height":64})", "application/json");
  require(img1 && img1->status == 200, "first request loads on demand");
  {
    std::unique_lock<std::mutex> lk(st_mu);
    const bool unloaded = st_cv.wait_for(lk, std::chrono::seconds(3), [&] { return free_count >= 1; });
    require(unloaded && free_count == 1, "idle timer triggers automatic unload after idle window");
  }
  {
    // Wait for ServerCore::run_video_worker's ScopeGuard to clear vram_loaded after free_vram() returns.
    bool cleared = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto h1 = c.Get("/health");
      if (h1 && h1->status == 200 && !nlohmann::json::parse(h1->body)["vram_loaded"].get<bool>()) {
        cleared = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(cleared, "vram_loaded becomes false after idle unload");
  }

  {
    std::lock_guard<std::mutex> lk(st_mu);
    hold_render = true;
  }
  const auto vid_res = c.Post("/v1/videos", R"({"prompt":"hold-active","frames":8,"width":64,"height":64})", "application/json");
  require(vid_res && vid_res->status == 202, "enqueue gated video reloads transparently");
  const std::string vid_id = nlohmann::json::parse(vid_res->body)["id"].get<std::string>();
  {
    std::unique_lock<std::mutex> lk(st_mu);
    require(st_cv.wait_for(lk, std::chrono::seconds(3), [&] { return in_render; }), "video render started");
    const bool fired_while_active = st_cv.wait_for(lk, std::chrono::milliseconds(160), [&] { return free_count > 1; });
    require(!fired_while_active && free_count == 1, "active video render suppresses idle unload");
    hold_render = false;
  }
  st_cv.notify_all();

  {
    std::unique_lock<std::mutex> lk(st_mu);
    const bool unloaded2 = st_cv.wait_for(lk, std::chrono::seconds(3), [&] { return free_count >= 2; });
    require(unloaded2 && free_count == 2 && !overlapped_free,
            "idle unload fires cleanly after active video completes with zero overlap");
  }

  const auto vid_done = c.Get("/v1/videos/" + vid_id);
  require(vid_done && vid_done->status == 200 && nlohmann::json::parse(vid_done->body)["status"] == "completed",
          "video job completed cleanly");
  server.stop();

  require(!check::error_of([] { (void)cli::parse_serve_args({"--idle-unload-seconds", "31536001"}); }).empty(),
          "parse_serve_args rejects --idle-unload-seconds > 365 days");

  {
    const TempDir fail_tmp("tela_start_free_fail");
    std::atomic<int> fail_free_calls{0};
    std::atomic<bool> should_fail{true};
    cli::RenderBackend fb;
    fb.default_model = "h3-test";
    fb.work_dir = fail_tmp.dir / "work";
    fb.start_free = true;
    fb.idle_unload_ms = 30;
    fb.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{16384, 16384}; };
    fb.free_vram = [&] {
      fail_free_calls.fetch_add(1, std::memory_order_acq_rel);
      return std::pair<std::uint64_t, std::uint64_t>{16384, 16384};
    };
    fb.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
      if (should_fail.load(std::memory_order_acquire)) throw std::runtime_error("failed before tela_open");
      write_bytes(spec.out, "OK_PNG");
      return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 1, 64, 64, 0, 0};
    };
    cli::HttpServer srv(std::move(fb), "127.0.0.1", 0, 4);
    srv.start();
    httplib::Client fc("127.0.0.1", srv.port());

    const auto bad = fc.Post("/v1/images/generations", R"({"prompt":"boom","width":64,"height":64})", "application/json");
    require(bad && bad->status == 500, "pre-open render failure returns 500");
    const auto h_after_fail = fc.Get("/health");
    require(h_after_fail && h_after_fail->status == 200 &&
                !nlohmann::json::parse(h_after_fail->body)["vram_loaded"].get<bool>(),
            "failed --start-free render before load does NOT leave vram_loaded=true");
    require(fail_free_calls.load(std::memory_order_acquire) == 0,
            "failed --start-free render before load does not trigger spurious free_vram");

    should_fail.store(false, std::memory_order_release);
    const auto ok = fc.Post("/v1/images/generations", R"({"prompt":"ok","width":64,"height":64})", "application/json");
    require(ok && ok->status == 200, "subsequent render succeeds");
    const auto fr = fc.Post("/free", "", "application/json");
    require(fr && fr->status == 200, "POST /free returns 200");
    const auto h_after_free = fc.Get("/health");
    require(h_after_free && h_after_free->status == 200 &&
                !nlohmann::json::parse(h_after_free->body)["vram_loaded"].get<bool>(),
            "POST /free clears vram_loaded=false");
    srv.stop();
  }
}

void test_serve_multishot_and_cli_parity() {
  const TempDir tmp("tela_serve_shots");
  const fs::path work_dir = tmp.dir / "work";

  auto count_shot_temp_dirs = [&] {
    std::size_t n = 0;
    std::error_code ec;
    if (!fs::is_directory(work_dir, ec)) return n;
    for (const auto& entry : fs::directory_iterator(work_dir, ec)) {
      if (entry.is_directory(ec) && entry.path().filename().string().starts_with("tela-shots-")) ++n;
    }
    return n;
  };

  struct RecordedShot {
    std::string prompt;
    int frames = 0;
    std::uint64_t seed = 0;
    std::string first_frame;
    bool had_last_frame_out = false;
  };

  std::mutex rec_mu;
  std::vector<RecordedShot> recorded;
  std::vector<int> progress_seen;
  std::atomic<bool> fail_second{false};
  int concat_count = 0;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = work_dir;
  const engine::Family* h3_fam = nullptr;
  for (const engine::Family& f : engine::families())
    if (std::string_view(f.name) == "h3") h3_fam = &f;
  backend.resolve_family = [h3_fam](std::string_view) -> const engine::Family* { return h3_fam; };
  backend.concat_clips = [&](std::span<const fs::path> clips, const fs::path& dst,
                             const engine::VideoEncodeOptions&, std::string_view) {
    std::string merged;
    for (const fs::path& p : clips) {
      std::ifstream in(p, std::ios::binary);
      merged.append((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      merged += "|";
    }
    write_bytes(dst, merged);
    ++concat_count;
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    const std::string ff = cli::find_option_value(spec.options, "first-frame");
    std::size_t idx = 0;
    {
      std::lock_guard<std::mutex> lk(rec_mu);
      idx = recorded.size();
      recorded.push_back({spec.prompt, spec.frames, spec.seed, ff, !spec.last_frame_out.empty()});
    }
    if (fail_second.load(std::memory_order_acquire) && idx == 1)
      throw std::runtime_error("injected shot 2 failure");
    if (on_progress) {
      on_progress(15);
      on_progress(50);
      on_progress(95);
    }
    write_bytes(spec.out, "SHOT:" + spec.prompt);
    if (!spec.last_frame_out.empty()) {
      const std::uint8_t px[4] = {255, 0, 0, 255};
      write_test_rgba_png(px, 1, 1, spec.last_frame_out);
    }
    return cli::RenderResult{spec.out, 2.0, 1.0, 0.2, 0.0, 0.0, 0.5, 0.2, 0.1, false,
                             spec.frames > 0 ? spec.frames : 16, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  for (const char* bad_body : {
           R"({"shots":[]})",
           R"({"shots":"not-an-array"})",
           R"({"shots":[{}]})",
           R"({"shots":[{"prompt":"ok","frames":8,"seconds":2}]})",
           R"({"prompt":"conflict","shots":[{"prompt":"a"}]})",
           R"({"shots":[{"prompt":"a","decode":"off"}]})",
           R"({"shots":[{"prompt":"a","chain":"yes"}]})",
           R"({"options":["save-request=req.safetensors"],"shots":[{"prompt":"a"}]})",
           R"({"shots":[{"prompt":"a","options":["save-request=req.safetensors"]}]})",
           R"({"shots":[{"prompt":"a","cfg":3.5}]})",
           R"({"cfg":2.5,"shots":[{"prompt":"a"}]})",
           R"({"shots":[{"prompt":"a","cfg":2.5,"prompt_neg":"   "}]})",
       }) {
    const auto r = c.Post("/v1/videos", bad_body, "application/json");
    require(r && r->status == 400, std::string("invalid shots rejected with 400: ") + bad_body);
    assert_openai_error_envelope(r->status, r->body, "invalid_request_error", "invalid shots");
  }

  {
    nlohmann::json too_many = nlohmann::json::array();
    for (std::size_t i = 0; i <= cli::k_max_shots; ++i) too_many.push_back({{"prompt", "shot"}});
    const auto r_max = c.Post("/v1/videos", nlohmann::json{{"shots", too_many}}.dump(), "application/json");
    require(r_max && r_max->status == 400, "shots exceeding k_max_shots rejected with 400");
  }

  const std::string valid_body = R"({
    "seed": 100,
    "width": 64,
    "height": 64,
    "shots": [
      {"prompt": "shot one", "frames": 12, "chain": true},
      {"prompt": "shot two", "frames": 24, "first_frame": "prev"},
      {"prompt": "shot three", "frames": 12, "chain": false, "seed": 777}
    ]
  })";
  const auto created = c.Post("/v1/videos", valid_body, "application/json");
  require(created && created->status == 202, "valid multi-shot POST /v1/videos returns 202");
  const auto cj = nlohmann::json::parse(created->body);
  require(cj["shots_count"].get<int>() == 3 && cj["prompt"] == "shot one" && cj["frames"].get<int>() == 48,
          "job metadata reports shots_count, lead prompt, and summed shot frames");
  const std::string vid_id = cj["id"].get<std::string>();

  std::string sse_buf;
  const auto ev_res = c.Get("/v1/videos/" + vid_id + "/events", [&](const char* data, std::size_t len) {
    sse_buf.append(data, len);
    for (std::size_t pos = sse_buf.find("\n\n"); pos != std::string::npos; pos = sse_buf.find("\n\n")) {
      const std::string block = sse_buf.substr(0, pos);
      sse_buf.erase(0, pos + 2);
      const std::size_t dpos = block.find("data: ");
      if (dpos != std::string::npos) {
        const auto j = nlohmann::json::parse(block.substr(dpos + 6));
        if (j.contains("progress")) progress_seen.push_back(j["progress"].get<int>());
      }
    }
    return true;
  });
  require(ev_res && ev_res->status == 200, "multi-shot SSE completed");
  require(!progress_seen.empty() && progress_seen.back() == 100, "multi-shot SSE reached 100%");
  for (std::size_t i = 1; i < progress_seen.size(); ++i)
    require(progress_seen[i] >= progress_seen[i - 1], "multi-shot progress strictly monotonic");

  {
    std::lock_guard<std::mutex> lk(rec_mu);
    require(recorded.size() == 3, "all 3 shots executed");
    require(recorded[0].prompt == "shot one" && recorded[0].frames == 12 && recorded[0].seed == 100 &&
                recorded[0].had_last_frame_out,
            "shot 1 captured last frame for chaining");
    require(recorded[1].prompt == "shot two" && recorded[1].frames == 24 && recorded[1].seed == 101 &&
                !recorded[1].first_frame.empty() && recorded[1].first_frame != "off" && !recorded[1].had_last_frame_out,
            "shot 2 chained from shot 1 last frame and skipped last_frame_out since shot 3 unchained");
    require(recorded[2].prompt == "shot three" && recorded[2].frames == 12 && recorded[2].seed == 777 &&
                (recorded[2].first_frame.empty() || recorded[2].first_frame == "off"),
            "shot 3 respected chain=false and explicit seed override");
  }
  require(concat_count == 1, "concat_clips invoked once for multi-shot job");
  require(count_shot_temp_dirs() == 0, "multi-shot RAII temp dir cleaned up after success");

  const auto content = c.Get("/v1/videos/" + vid_id + "/content");
  require(content && content->status == 200 &&
              content->body == "SHOT:shot one|SHOT:shot two|SHOT:shot three|",
          "multi-shot /content serves concatenated output");

  const auto remix_shots =
      c.Post("/v1/videos/" + vid_id + "/remix", R"({"shots":[{"prompt":"nope"}]})", "application/json");
  require(remix_shots && remix_shots->status == 400, "shots rejected on /remix with 400");

  {
    std::lock_guard<std::mutex> lk(rec_mu);
    recorded.clear();
  }
  fail_second.store(true, std::memory_order_release);
  const auto fail_res = c.Post("/v1/videos", valid_body, "application/json");
  require(fail_res && fail_res->status == 202, "enqueue failing multi-shot job");
  const std::string fail_id = nlohmann::json::parse(fail_res->body)["id"].get<std::string>();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::string final_status;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto g = c.Get("/v1/videos/" + fail_id);
    const auto gj = nlohmann::json::parse(g->body);
    final_status = gj["status"].get<std::string>();
    if (final_status == "failed" || final_status == "completed") break;
    std::this_thread::yield();
  }
  require(final_status == "failed", "failing multi-shot transitions to failed");
  {
    std::lock_guard<std::mutex> lk(rec_mu);
    require(recorded.size() == 2, "shot 3 not executed after shot 2 failure");
  }
  require(count_shot_temp_dirs() == 0, "multi-shot RAII temp dir cleaned up on error/cancel");

  const std::vector<cli::ShotEntry> cli_shots = cli::load_shots_json(valid_body, cli::SpecPolicy::local_fs);
  require(cli_shots.size() == 3 && cli_shots[0].spec.prompt == "shot one" && cli_shots[2].spec.seed == 777,
          "CLI load_shots_json parity with HTTP shots parser");
  const cli::ShotFrames sf1 = cli::resolve_shot_frames(cli_shots[1], "", "", "first-frame", "last-frame", 1, 3);
  const cli::ShotFrames sf2 = cli::resolve_shot_frames(cli_shots[2], "", "", "first-frame", "last-frame", 2, 3);
  require(sf1.chains_prev && !sf2.chains_prev, "CLI resolve_shot_frames chaining parity");

  {
    cli::RenderSpec base_sr;
    base_sr.options.push_back("save-request=req.safetensors");
    require(!check::error_of([&] {
               cli::validate_shots_upfront(base_sr, {}, cli_shots, cli::SpecPolicy::local_fs);
             }).empty(),
            "CLI validate_shots_upfront rejects top-level --save-request with --shots");

    const std::vector<cli::ShotEntry> cfg_bad =
        cli::load_shots_json(R"([{"prompt":"a","cfg":3.0}])", cli::SpecPolicy::local_fs);
    bool caught_cfg = false;
    try {
      cli::validate_shots_upfront({}, {}, cfg_bad, cli::SpecPolicy::local_fs);
    } catch (const engine::ValidationError& e) {
      caught_cfg = (e.param == "prompt-neg");
    }
    require(caught_cfg, "CLI validate_shots_upfront throws ValidationError(prompt-neg) for H3 cfg>1 without prompt_neg");

    cli::RenderSpec base_pneg;
    base_pneg.prompt_neg = "blurry";
    cli::validate_shots_upfront(base_pneg, {}, cfg_bad, cli::SpecPolicy::local_fs);
  }

  server.stop();
}

// Exercise the real C preview getter without a model or a CUDA render.
struct PreviewPipeline final : engine::Pipeline {
  engine::PreviewFramesView view;
  engine::PreviewFramesView preview_frames() const noexcept override { return view; }
  engine::ModelSpec spec() const override { return {}; }
  engine::RenderMeta meta() const override { return {}; }
  void configure(const engine::Options&, const gpu::Profile&, cudaStream_t, tela_progress_fn, void*) override {}
  engine::RenderResult render(const tela_inputs&, cudaStream_t, tela_progress_fn, void*) override { return {}; }
  void free_vram(cudaStream_t) override {}
  void release_vram(cudaStream_t) noexcept override {}
};

void test_preview_sampling() {
  tela_engine stub{};
  auto pipeline = std::make_unique<PreviewPipeline>();
  auto& view = pipeline->view;
  stub.pipeline = std::move(pipeline);
  const auto capture = [&](const tela_progress_event& ev, int count) {
    cli::PreviewFrame frame;
    cli::ServePreviewCapture cap([&](cli::PreviewFrame f) { frame = std::move(f); }, 512, &stub, count);
    cap.on_event(ev);
    cap.finish();
    return frame;
  };
  // One distinct RGB pixel per temporal position. Match the PNG bytes against an
  // explicit sample list, checking both horizontal order and actual strip width.
  constexpr int T = 6;
  std::uint8_t rgb[T * 3]{};
  float z[cli::k_latent_rgb_channels * T]{};
  for (int t = 0; t < T; ++t) {
    float pixel[cli::k_latent_rgb_channels]{};
    pixel[2] = z[2 * T + t] = 0.25f * float(t);
    cli::project_latent_rgb(pixel, 1, 1, rgb + t * 3);
  }
  tela_progress_event ev{};
  ev.stage = TELA_STAGE_STEP_X0;
  ev.step = 1, ev.steps = 4;
  ev.video_t = T, ev.video_h = 1, ev.video_w = 1;
  ev.width = 1, ev.height = 1;
  ev.latent_channels = cli::k_latent_rgb_channels;
  ev.denoised = z;
  for (bool neural : {false, true}) {
    if (neural) {
      view = {rgb, T, 1, 1, 6.f};
      ev.decoded_w = 1, ev.decoded_h = 1;
      ev.decoded_rgb = rgb + 3 * (T / 2);
    }
    const auto check = [&](int count, std::initializer_list<int> indices) {
      const auto frame = capture(ev, count);
      require(frame.png && frame.frame_count == int(indices.size()) && frame.neural == neural &&
                  frame.width == 1 && frame.height == 1 && frame.step == ev.step && frame.steps == ev.steps,
              "published frame count, source, size and step match capture");
      std::vector<std::uint8_t> expected;
      for (const int t : indices) expected.insert(expected.end(), rgb + 3 * t, rgb + 3 * (t + 1));
      const auto png = engine::encode_png(expected.data(), frame.frame_count, 1);
      require(*frame.png == std::string(png.begin(), png.end()), "PNG contains the requested temporal samples");
    };
    check(1, {3});
    check(3, {0, 2, 5});
    check(8, {0, 1, 2, 3, 4, 5});
  }

  std::vector<std::uint8_t> wide(8 * 512 * 3);
  view = {wide.data(), 8, 512, 1, 6.f};
  ev.decoded_w = 512;
  ev.decoded_rgb = wide.data() + 4 * 512 * 3;
  const auto single = capture(ev, 1);
  const auto strip = capture(ev, 8);
  require(single.png && single.width == 512 && single.frame_count == 1, "single keeps upstream dimensions");
  require(strip.png && strip.frame_count == 8 && strip.width == 320 && strip.fps == 6.f,
          "full strip respects per-frame edge and reports actual fps");

  // Exercise sizing only. No borrowed image, latent pointer or allocation is needed.
  for (bool neural : {false, true}) {
    const int bytes = neural ? 3 : cli::k_latent_rgb_channels * int(sizeof(float));
    const int pixels = (64 << 20) / bytes;
    const auto count = [&](int requested, int available, int w, int h = 1) {
      if (neural) return cli::serve_detail::rgb_count(requested, available, w, h);
      tela_progress_event shape{};
      shape.latent_channels = cli::k_latent_rgb_channels;
      shape.video_t = available;
      shape.video_w = w;
      shape.video_h = h;
      return cli::serve_detail::latent_count(shape, requested);
    };
    require(count(1, 1, pixels + 1) == 1 && count(1, 6, pixels + 1) == 1,
            "single preview accepts a source larger than the strip budget");
    for (int requested = 2; requested <= 8; ++requested) {
      require(count(requested, 1, pixels) == 1 && count(requested, 1, pixels + 1) == 0,
              "strip budget applies even with one available frame");
      require(count(requested, 8, pixels / 2) == 2 && count(requested, 8, pixels / 2 + 1) == 0 &&
                  count(requested, 8, pixels + 1) == 0,
              "strip reduces to endpoints or skips when both cannot fit");
    }
    constexpr int large = std::numeric_limits<int>::max();
    require(count(1, 1, 0) == 0 && count(1, 0, 1) == 0 && count(1, 8, large, large) == 0,
            "single preview still rejects invalid dimensions and overflowing source sizes");
  }
}

void test_serve_live_preview_lifecycle_and_backpressure() {
  test_preview_sampling();
  {
    std::mutex cons_mu;
    std::condition_variable cons_cv;
    bool hold_consumer = true;
    bool consumer_entered = false;
    std::vector<cli::PreviewFrame> received;

    cli::ServePreviewCapture cap(
        [&](cli::PreviewFrame f) {
          {
            std::unique_lock<std::mutex> lk(cons_mu);
            received.push_back(f);
            if (!consumer_entered) {
              consumer_entered = true;
              cons_cv.notify_all();
              cons_cv.wait(lk, [&] { return !hold_consumer; });
            }
          }
        },
        128, nullptr, 3);

    constexpr int H = 4, W = 6, T = 3;
    std::vector<float> z_valid(std::size_t(cli::k_latent_rgb_channels) * T * H * W, 0.1f);
    std::vector<float> z_other(std::size_t(16) * T * H * W, 0.2f);
    std::vector<std::uint8_t> rgb(std::size_t(64) * 48 * 3, 180);

    tela_progress_event start_ev{};
    start_ev.stage = TELA_STAGE_SAMPLE_START;
    start_ev.video_t = T, start_ev.video_h = H, start_ev.video_w = W;
    start_ev.width = 96, start_ev.height = 64;
    start_ev.latent_channels = cli::k_latent_rgb_channels;
    cap.on_event(start_ev);

    tela_progress_event bad_ch = start_ev;
    bad_ch.stage = TELA_STAGE_STEP_X0;
    bad_ch.step = 0, bad_ch.steps = 64;
    bad_ch.denoised = z_other.data();
    bad_ch.latent_channels = 16;
    cap.on_event(bad_ch);

    tela_progress_event first_ev = start_ev;
    first_ev.stage = TELA_STAGE_STEP_X0;
    first_ev.step = 0, first_ev.steps = 64;
    first_ev.denoised = z_valid.data();
    cap.on_event(first_ev);

    {
      std::unique_lock<std::mutex> lk(cons_mu);
      require(cons_cv.wait_for(lk, std::chrono::seconds(3), [&] { return consumer_entered; }),
              "preview worker picked up first frame");
    }

    auto producer = std::async(std::launch::async, [&] {
      for (int step = 1; step < 64; ++step) {
        tela_progress_event ev = start_ev;
        ev.stage = TELA_STAGE_STEP_X0;
        ev.step = step, ev.steps = 64;
        if ((step & 1) == 0) {
          ev.decoded_rgb = rgb.data();
          ev.decoded_w = 64, ev.decoded_h = 48;
        } else {
          ev.denoised = z_valid.data();
        }
        cap.on_event(ev);
      }
    });
    const bool returned = producer.wait_for(std::chrono::seconds(3)) == std::future_status::ready;
    {
      std::lock_guard<std::mutex> lk(cons_mu);
      hold_consumer = false;
    }
    cons_cv.notify_all();
    producer.get();
    cap.finish();
    require(returned && cap.dropped_count() > 0, "producer returned before worker release and dropped stale updates");
    require(received.size() == 2 && received.front().step == 0 && received.back().frame_count == 3,
            "blocked strip worker publishes only the first and latest updates");
    for (const cli::PreviewFrame& f : received) {
      require(f.png && f.png->size() > 8 && f.png->starts_with("\x89PNG\r\n\x1A\n"), "published valid PNG bytes");
      require(f.width > 0 && f.height > 0 && f.width <= 128 && f.height <= 128, "preview dimensions bounded");
    }
    require(received.back().step == 63, "latest-wins delivered final step 63");
  }

  const TempDir tmp("tela_serve_preview_http");
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool allow_publish = false;
  bool allow_finish = false;
  bool in_render = false;
  bool published_done = false;
  std::weak_ptr<const std::string> weak_png;
  std::vector<std::string> seen_previews;
  std::vector<int> seen_counts;

  cli::RenderBackend backend;
  backend.default_model = "h3-test";
  backend.work_dir = tmp.dir / "work";
  backend.cancel = [] {};
  backend.render_with_preview = [&](const cli::RenderSpec& spec, const cli::ProgressFn& on_progress,
                                    const cli::PreviewFn& on_preview) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      seen_previews.push_back(spec.preview);
      seen_counts.push_back(spec.preview_frames);
      in_render = true;
    }
    gate_cv.notify_all();

    if (spec.prompt.starts_with("gated-preview")) {
      {
        std::unique_lock<std::mutex> lk(gate_mu);
        if (!gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return allow_publish; }))
          throw std::runtime_error("test preview publication gate timed out");
      }
      if (on_progress) on_progress(40);
      std::vector<float> z(cli::k_latent_rgb_channels * 3 * 16 * 16);
      cli::ServePreviewCapture cap(
          [&](cli::PreviewFrame frame) {
            weak_png = frame.png;
            if (on_preview) on_preview(std::move(frame));
          },
          512, nullptr, spec.preview_frames);
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_STEP_X0;
      ev.step = 2, ev.steps = 6;
      ev.video_t = 3, ev.video_w = 16, ev.video_h = 16;
      ev.latent_channels = cli::k_latent_rgb_channels;
      ev.denoised = z.data();
      cap.on_event(ev);
      cap.finish();
      {
        std::unique_lock<std::mutex> lk(gate_mu);
        published_done = true;
        gate_cv.notify_all();
        if (!gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return allow_finish; }))
          throw std::runtime_error("test preview completion gate timed out");
      }
      if (spec.prompt == "gated-preview-fail") throw std::runtime_error("simulated preview job failure");
    }
    write_bytes(spec.out, "FAKE_MP4");
    return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 16, 64, 64, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  for (const char* bad_prev : {
           R"({"prompt":"p","preview":"/etc/passwd"})",
           R"({"prompt":"p","preview":"https://example.com/tae.safetensors"})",
           R"({"prompt":"p","preview":"tae.safetensors"})",
           R"({"prompt":"p","preview":"bogus"})",
           R"({"prompt":"p","preview":123})",
       }) {
    const auto r = c.Post("/v1/videos", bad_prev, "application/json");
    require(r && r->status == 400, std::string("bad preview rejected with 400: ") + bad_prev);
  }

  require(c.Get("/v1/videos/vid_missing/preview")->status == 404, "missing job /preview returns 404");
  const auto bad_method = c.Post("/v1/videos/vid_missing/preview", "", "application/json");
  require(bad_method && bad_method->status == 405 && bad_method->get_header_value("Allow") == "GET",
          "POST /preview returns 405 Allow: GET");

  for (const char* value : {"0", "-1", "9", "4294967297", "1.0", "2.5", R"("3")", "true", "null", "[]", "{}"}) {
    const auto body = std::string(R"({"prompt":"p","preview":"off","preview_frames":)") + value + "}";
    const auto bad = c.Post("/v1/videos", body, "application/json");
    require(bad && bad->status == 400 && nlohmann::json::parse(bad->body)["error"]["param"] == "preview_frames",
            "invalid preview_frames rejected even with preview off: " + body);
    assert_openai_error_envelope(400, bad->body);
  }
  for (const char* value : {"0", "9", "3.5", "3frames"}) {
    const httplib::UploadFormDataItems fields{{"prompt", "p", {}, {}}, {"preview_frames", value, {}, {}}};
    const auto bad = c.Post("/v1/videos", fields);
    require(bad && bad->status == 400 && nlohmann::json::parse(bad->body)["error"]["param"] == "preview_frames",
            "invalid multipart preview_frames rejected");
  }


  const auto r_create = c.Post("/v1/videos", R"({"prompt":"gated-preview","frames":16,"preview":"linear"})",
                               "application/json");
  require(r_create && r_create->status == 202, "POST /v1/videos with preview=linear returns 202");
  const std::string vid_id = nlohmann::json::parse(r_create->body)["id"].get<std::string>();

  {
    std::unique_lock<std::mutex> lk(gate_mu);
    require(gate_cv.wait_for(lk, std::chrono::seconds(3), [&] { return in_render; }), "render started");
  }
  const auto p_before = c.Get("/v1/videos/" + vid_id + "/preview");
  require(p_before && p_before->status == 404, "GET /preview before first frame returns 404");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    allow_publish = true;
  }
  gate_cv.notify_all();
  {
    std::unique_lock<std::mutex> lk(gate_mu);
    require(gate_cv.wait_for(lk, std::chrono::seconds(3), [&] { return published_done; }), "preview frame published");
  }

  const auto st_live = c.Get("/v1/videos/" + vid_id);
  require(st_live && st_live->status == 200 && nlohmann::json::parse(st_live->body)["preview_available"].get<bool>(),
          "GET /v1/videos/:id reports preview_available=true");

  require(!nlohmann::json::parse(st_live->body).contains("preview"), "omitted preview_frames preserves single-PNG metadata");
  const auto p_live = c.Get("/v1/videos/" + vid_id + "/preview");
  require(p_live && p_live->status == 200, "GET /preview while in_progress returns 200");
  require(p_live->get_header_value("Content-Type") == "image/png" &&
              p_live->get_header_value("Cache-Control") == "no-store" &&
              p_live->get_header_value("X-Tela-Preview-Step") == "2" &&
              p_live->get_header_value("X-Tela-Preview-Steps") == "6",
          "GET /preview headers and PNG content-type exact");
  require(p_live->body.starts_with("\x89PNG\r\n\x1A\n"), "GET /preview returns valid PNG body");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    allow_finish = true;
  }
  gate_cv.notify_all();

  const auto wait_completed = [&](const std::string& id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto g = c.Get("/v1/videos/" + id);
      const auto gj = nlohmann::json::parse(g->body);
      if (gj["status"] == "completed") return gj;
      std::this_thread::yield();
    }
    throw std::runtime_error("timeout waiting for completed: " + id);
  };
  const auto done_j = wait_completed(vid_id);
  require(!done_j["preview_available"].get<bool>(), "completed job clears preview_available");
  require(weak_png.expired(), "preview PNG bytes released immediately on job completion (0 pinned RAM)");
  const auto p_after = c.Get("/v1/videos/" + vid_id + "/preview");
  require(p_after && p_after->status == 404, "GET /preview after completion returns 404");

  const auto r_rmx_inh = c.Post("/v1/videos/" + vid_id + "/remix", R"({"prompt":"remix-inherit"})", "application/json");
  require(r_rmx_inh && r_rmx_inh->status == 202, "remix inheriting preview accepted");
  (void)wait_completed(nlohmann::json::parse(r_rmx_inh->body)["id"].get<std::string>());

  const auto r_rmx_off =
      c.Post("/v1/videos/" + vid_id + "/remix", R"({"prompt":"remix-off","preview":"off"})", "application/json");
  require(r_rmx_off && r_rmx_off->status == 202, "remix overriding preview=off accepted");
  (void)wait_completed(nlohmann::json::parse(r_rmx_off->body)["id"].get<std::string>());

  const auto r_rmx_vae =
      c.Post("/v1/videos/" + vid_id + "/remix", R"({"prompt":"remix-vae","preview":"vae"})", "application/json");
  require(r_rmx_vae && r_rmx_vae->status == 202, "remix overriding preview=vae accepted");
  (void)wait_completed(nlohmann::json::parse(r_rmx_vae->body)["id"].get<std::string>());

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    require(seen_previews.size() == 4 && seen_previews[0] == "linear" && seen_previews[1] == "linear" &&
                seen_previews[2] == "off" && seen_previews[3] == "vae",
            "remix inherits preview when omitted and overrides cleanly when set");
  }
  const httplib::UploadFormDataItems fields{{"prompt", "p", {}, {}}, {"preview", "linear", {}, {}},
                                            {"preview_frames", "8", {}, {}}};
  const auto multi = c.Post("/v1/videos", fields);
  require(multi && multi->status == 202, "multipart preview_frames=8 accepted");
  (void)wait_completed(nlohmann::json::parse(multi->body)["id"].get<std::string>());
  const auto single = c.Post("/v1/videos", R"({"prompt":"p","preview":true,"preview_frames":1})", "application/json");
  require(single && single->status == 202, "JSON preview_frames=1 accepted");
  (void)wait_completed(nlohmann::json::parse(single->body)["id"].get<std::string>());
  {
    std::lock_guard<std::mutex> lk(gate_mu);
    require(seen_counts.size() == 6 && seen_counts[1] == 1 && seen_counts[4] == 8 && seen_counts[5] == 1,
            "remix defaults to one frame and explicit counts reach their own jobs");
  }

  for (const std::string mode : {"single", "fail", "cancel"}) {
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      published_done = allow_finish = false;
    }
    const nlohmann::json request{{"prompt", "gated-preview-" + mode}, {"frames", 16}, {"preview", "linear"},
                                 {"preview_frames", mode == "single" ? 1 : 8}};
    const auto start = c.Post("/v1/videos", request.dump(), "application/json");
    require(start && start->status == 202, "preview job accepted");
    const std::string path = "/v1/videos/" + nlohmann::json::parse(start->body).at("id").get<std::string>();
    {
      std::unique_lock<std::mutex> lk(gate_mu);
      require(gate_cv.wait_for(lk, std::chrono::seconds(3), [&] { return published_done; }), "publish gate");
    }
    const auto status = c.Get(path);
    const auto image = c.Get(path + "/preview");
    require(status && image && image->status == 200, "live preview retrieved");
    const auto job = nlohmann::json::parse(status->body);
    require(job.at("preview_seq") == 1 && image->get_header_value("X-Tela-Preview-Seq") == "1" &&
                image->get_header_value("X-Tela-Preview-Step") == "2", "per-job preview sequence and step");
    if (mode == "single") {
      require(!job.contains("preview") && image->body == p_live->body, "explicit one matches default PNG");
    } else {
      const auto& preview = job.at("preview");
      require(preview.at("revision") == job.at("preview_seq") && preview.at("available") == true &&
                  preview.at("step") == 3 && preview.at("steps") == 6 && preview.at("frame_count") == 3 &&
                  preview.at("frame_width") == 16 && preview.at("frame_height") == 16 &&
                  preview.at("source") == "linear" && preview.at("fps") == 0,
              "short strip metadata matches actual frames and revision");
    }
    if (mode == "cancel") {
      const auto removed = c.Delete(path);
      require(removed && removed->status == 200 && weak_png.expired(), "delete releases live strip");
    }
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      allow_finish = true;
    }
    gate_cv.notify_all();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (mode != "cancel") {
      const auto poll = c.Get(path);
      require(poll && poll->status == 200, "terminal job poll");
      const auto final_job = nlohmann::json::parse(poll->body);
      if (final_job.at("status") == (mode == "fail" ? "failed" : "completed")) {
        require(!final_job.contains("preview") && !final_job.contains("preview_seq") &&
                    final_job.at("preview_available") == false, "terminal preview metadata cleared");
        break;
      }
      require(std::chrono::steady_clock::now() < deadline, "terminal preview job timeout");
      std::this_thread::yield();
    }
    const auto stale = c.Get(path + "/preview");
    require(stale && stale->status == 404 && weak_png.expired(), "terminal job retains no PNG");
  }
  server.stop();
}

void test_serve_audit_regressions() {
  {
    std::mutex cons_mu;
    std::condition_variable cons_cv;
    bool hold_stage1 = true;
    bool stage1_entered = false;
    std::vector<cli::PreviewFrame> frames;

    cli::ServePreviewCapture cap(
        [&](cli::PreviewFrame f) {
          std::unique_lock<std::mutex> lk(cons_mu);
          frames.push_back(f);
          if (!stage1_entered) {
            stage1_entered = true;
            cons_cv.notify_all();
            cons_cv.wait(lk, [&] { return !hold_stage1; });
          }
        },
        256, nullptr, 8);

    std::vector<float> z1(std::size_t(cli::k_latent_rgb_channels) * 2 * 4 * 6, 0.1f);
    std::vector<float> z2(std::size_t(cli::k_latent_rgb_channels) * 2 * 8 * 12, 0.3f);

    tela_progress_event s1{};
    s1.stage = TELA_STAGE_SAMPLE_START;
    s1.video_t = 2, s1.video_h = 4, s1.video_w = 6, s1.width = 96, s1.height = 64;
    s1.latent_channels = cli::k_latent_rgb_channels;
    cap.on_event(s1);

    tela_progress_event e1 = s1;
    e1.stage = TELA_STAGE_STEP_X0, e1.step = 0, e1.steps = 4, e1.denoised = z1.data();
    cap.on_event(e1);
    {
      std::unique_lock<std::mutex> lk(cons_mu);
      require(cons_cv.wait_for(lk, std::chrono::seconds(3), [&] { return stage1_entered; }),
              "stage 1 frame reached consumer");
    }

    const auto t0 = std::chrono::steady_clock::now();
    tela_progress_event s2{};
    s2.stage = TELA_STAGE_SAMPLE_START;
    s2.video_t = 2, s2.video_h = 8, s2.video_w = 12, s2.width = 192, s2.height = 128;
    s2.latent_channels = cli::k_latent_rgb_channels;
    cap.on_event(s2);

    tela_progress_event e2 = s2;
    e2.stage = TELA_STAGE_STEP_X0, e2.step = 3, e2.steps = 4, e2.denoised = z2.data();
    cap.on_event(e2);
    const double resize_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    require(resize_ms < 250.0,
            "multi-pass SAMPLE_START resize never waits on blocked consumer (ms=" + std::to_string(resize_ms) + ")");

    {
      std::lock_guard<std::mutex> lk(cons_mu);
      hold_stage1 = false;
    }
    cons_cv.notify_all();
    cap.finish();

    require(frames.size() == 2, "both stage 1 and resized stage 2 frames published");
    for (const auto& frame : frames) {
      require(frame.frame_count == 2 && !frame.neural && frame.fps == 0, "linear preview includes both endpoints");
      require(frame.png && frame.png->size() >= 24, "PNG includes IHDR dimensions");
      const auto* ihdr = reinterpret_cast<const unsigned char*>(frame.png->data()) + 16;
      require(ihdr[0] == 0 && ihdr[1] == 0 && 256 * ihdr[2] + ihdr[3] == 2 * frame.width &&
                  ihdr[4] == 0 && ihdr[5] == 0 && 256 * ihdr[6] + ihdr[7] == frame.height,
              "linear PNG is a two-frame horizontal strip");
    }
    require(frames[0].width == 96 && frames[0].height == 64 && frames[1].width == 192 && frames[1].height == 128,
            "stage 2 frame rendered at enlarged target resolution");
  }

  {
    std::vector<int> pcts;
    cli::ServePreviewCapture throwing_cap([](cli::PreviewFrame) { throw std::runtime_error("preview sink boom"); });
    const cli::ProgressFn prog = [&](int p) { pcts.push_back(p); };
    cli::ProgressRelay relay{&prog, nullptr, 0, &throwing_cap};
    std::vector<std::uint8_t> rgb(16 * 16 * 3, 90);
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_STEP_X0, ev.step = 1, ev.steps = 2;
    ev.decoded_rgb = rgb.data(), ev.decoded_w = 16, ev.decoded_h = 16;
    relay.on_event(&ev);
    throwing_cap.finish();
    require(pcts.size() == 1 && pcts[0] > 0, "preview exception never aborts ProgressRelay progress delivery");
  }

  {
    const TempDir tmp("tela_multishot_preview_seq");
    std::mutex mu;
    std::condition_variable cv;
    int shot_ready = 0;
    int allow_shot_finish = 0;

    cli::RenderBackend backend;
    backend.default_model = "h3-test";
    backend.work_dir = tmp.dir / "work";
    backend.concat_clips = [](std::span<const fs::path>, const fs::path& dst, const engine::VideoEncodeOptions&,
                              std::string_view) { write_bytes(dst, "CONCAT_MP4"); };
    backend.render_with_preview = [&](const cli::RenderSpec& spec, const cli::ProgressFn&,
                                      const cli::PreviewFn& on_preview) -> cli::RenderResult {
      const int idx = (spec.prompt == "s1") ? 1 : 2;
      std::mutex pmu;
      std::condition_variable pcv;
      bool published = false;
      cli::ServePreviewCapture cap([&](cli::PreviewFrame frame) {
        if (on_preview) on_preview(std::move(frame));
        {
          std::lock_guard<std::mutex> lk(pmu);
          published = true;
        }
        pcv.notify_all();
      });
      std::vector<std::uint8_t> rgb(16 * 16 * 3, static_cast<std::uint8_t>(idx * 60));
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_STEP_X0, ev.step = 0, ev.steps = 2;
      ev.decoded_rgb = rgb.data(), ev.decoded_w = 16, ev.decoded_h = 16;
      cap.on_event(ev);
      {
        std::unique_lock<std::mutex> lk(pmu);
        pcv.wait_for(lk, std::chrono::seconds(3), [&] { return published; });
      }
      cap.finish();
      {
        std::unique_lock<std::mutex> lk(mu);
        shot_ready = idx;
        cv.notify_all();
        cv.wait(lk, [&] { return allow_shot_finish >= idx; });
      }
      write_bytes(spec.out, "SHOT");
      return cli::RenderResult{spec.out, 1.0, 0.5, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, false, 8, 64, 64, 0, 0};
    };

    cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
    server.start();
    httplib::Client c("127.0.0.1", server.port());

    const auto r = c.Post("/v1/videos",
                          R"({"preview":"linear","shots":[{"prompt":"s1","frames":8},{"prompt":"s2","frames":8}]})",
                          "application/json");
    require(r && r->status == 202, "multi-shot preview job accepted");
    const std::string vid_id = nlohmann::json::parse(r->body)["id"].get<std::string>();

    {
      std::unique_lock<std::mutex> lk(mu);
      require(cv.wait_for(lk, std::chrono::seconds(3), [&] { return shot_ready >= 1; }), "shot 1 preview ready");
    }
    const auto p1 = c.Get("/v1/videos/" + vid_id + "/preview");
    require(p1 && p1->status == 200, "shot 1 preview 200");
    const std::uint64_t seq1 = std::stoull(p1->get_header_value("X-Tela-Preview-Seq"));
    {
      std::lock_guard<std::mutex> lk(mu);
      allow_shot_finish = 1;
    }
    cv.notify_all();

    {
      std::unique_lock<std::mutex> lk(mu);
      require(cv.wait_for(lk, std::chrono::seconds(3), [&] { return shot_ready >= 2; }), "shot 2 preview ready");
    }
    const auto p2 = c.Get("/v1/videos/" + vid_id + "/preview");
    require(p2 && p2->status == 200, "shot 2 preview 200");
    const std::uint64_t seq2 = std::stoull(p2->get_header_value("X-Tela-Preview-Seq"));
    require(seq1 == 1 && seq2 > seq1, "multi-shot preview_seq is strictly monotonic across shots (" +
                                          std::to_string(seq1) + " -> " + std::to_string(seq2) + ")");

    {
      std::lock_guard<std::mutex> lk(mu);
      allow_shot_finish = 2;
    }
    cv.notify_all();
    server.stop();
  }
}

}

int main() {
  return check::run("engine_serve", [] {
    test_canvas_upload_suffix();
    test_extend_media_modifiers();
    test_lora_http_option_policy();
    test_canvas_upload_preflight();
    test_option_schema_completeness();
    test_openai_error_envelope_and_wire_http();
    test_openai_images_generations_and_edits();
    test_openai_videos_contract();
    test_http_smuggling_fail_closed();
    test_prod_lifecycle_and_tsan_concurrency();
    test_video_job_failure_logging();
    test_serve_json_log_sink_and_lifecycle();
    test_controlnet_http_preflight();
    test_structured_refs_inpaint_and_refmods();
    test_torture_abrupt_sse_disconnects();
    test_torture_stop_with_active_sse_and_queued_jobs();
    test_torture_concurrent_images_and_delete_videos();
    test_torture_cancel_during_set_and_needs_reconfigure();
    test_torture_unlocked_mp4_mux_barrier();
    test_openai_100_parity_images_and_cors();
    test_openai_100_parity_videos_and_remix();
    test_spectral_http_policy();
    test_weighted_multistage_sse_progress();
    test_start_free_and_idle_unload();
    test_serve_multishot_and_cli_parity();
    test_serve_live_preview_lifecycle_and_backpressure();
    test_serve_audit_regressions();
  });
}
