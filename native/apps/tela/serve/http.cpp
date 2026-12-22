#include "serve/internal.h"

#include "core/check.h"
#include "core/fetch.h"
#include "core/os.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "serve/auth.h"
#include "serve/preview.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <format>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace tela::cli {

bool has_header_crlf(std::string_view value) noexcept {
  return auth::has_crlf(value);
}

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
  if (addr.empty()) usage("--listen requires <host:port>");
  std::string host;
  std::string_view port_sv;
  if (addr.front() == '[') {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 2 > addr.size() || addr[close + 1] != ':')
      usage("--listen IPv6 address must be [host]:port");
    host = std::string(addr.substr(1, close - 1)), port_sv = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) usage("--listen requires <host:port>");
    host = std::string(addr.substr(0, colon)), port_sv = addr.substr(colon + 1);
  }
  if (host.empty()) host = "0.0.0.0";
  int port = 0;
  if (!read_integer(port_sv, port) || port < 0 || port > 65535) usage("--listen port must be in 0..65535");
  return {std::move(host), port};
}

int ProgressRelay::map_event(const tela_progress_event& ev, const engine::ProgressBand& band) const noexcept {
  const double lo_norm = std::clamp(band.start, 0.0, 1.0);
  const double hi_norm = std::clamp(band.end, lo_norm, 1.0);
  const double sample_lo = 18.0 + lo_norm * 67.0;
  const double sample_hi = 18.0 + hi_norm * 67.0;
  const bool intermediate = (band.count > 1 && band.index + 1 < band.count);
  switch (ev.stage) {
    case TELA_STAGE_ENCODE_START: return 5;
    case TELA_STAGE_ENCODE_DONE: return 15;
    case TELA_STAGE_SAMPLE_START: return static_cast<int>(std::lround(sample_lo));
    case TELA_STAGE_BLOCK:
      if (ev.steps > 0 && ev.blocks > 0) {
        const double frac = std::clamp((double(ev.step) + double(ev.block) / double(ev.blocks)) / double(ev.steps), 0.0, 1.0);
        return static_cast<int>(std::lround(sample_lo + frac * (sample_hi - sample_lo)));
      }
      return last_pct;
    case TELA_STAGE_STEP_X0:
      if (ev.steps > 0) {
        const double frac = std::clamp(double(ev.step + 1) / double(ev.steps), 0.0, 1.0);
        return static_cast<int>(std::lround(sample_lo + frac * (sample_hi - sample_lo)));
      }
      return last_pct;
    case TELA_STAGE_DECODE_START: return intermediate ? static_cast<int>(std::lround(sample_hi)) : 86;
    case TELA_STAGE_DECODE_DONE: return intermediate ? static_cast<int>(std::lround(sample_hi)) : 95;
    case TELA_STAGE_DONE: return intermediate ? static_cast<int>(std::lround(sample_hi)) : 99;
    default: return last_pct;
  }
}

void ProgressRelay::on_event(const tela_progress_event* ev) {
  if (!ev) return;
  if (preview_capture) {
    try { preview_capture->on_event(*ev); } catch (...) {}
  }
  if (!on_progress || !*on_progress) return;
  engine::ProgressBand band{};
  if (engine) (void)tela_get_progress_pass(engine, &band.index, &band.count, &band.start, &band.end);
  const int pct = map_event(*ev, band);
  if (pct > last_pct) {
    last_pct = pct;
    (*on_progress)(pct);
  }
}

void ProgressRelay::callback(void* raw, const tela_progress_event* ev) {
  if (auto* ctx = static_cast<ProgressRelay*>(raw)) ctx->on_event(ev);
}

std::string validate_http_preview(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  if (trimmed.empty()) throw BadRequest("'preview' must not be empty", "preview");
  engine::PreviewSpec spec;
  try {
    spec = engine::parse_preview_spec("preview", trimmed);
  } catch (const std::exception& e) {
    throw BadRequest(e.what(), "preview");
  }
  if (spec.vae.mode == engine::PreviewVaeMode::explicit_path) {
    throw BadRequest("preview must be off, linear, vae, auto, or on (file paths and URLs are not allowed over HTTP)",
                     "preview");
  }
  return std::string(trimmed);
}

namespace {

namespace fs = std::filesystem;
using serve_detail::Clock;
using serve_detail::since_ms;

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free);

std::string strip_ansi_escapes(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size() && !(static_cast<unsigned char>(s[i]) >= '@' && static_cast<unsigned char>(s[i]) <= '~')) ++i;
      if (i < s.size()) ++i;
      continue;
    }
    out.push_back(s[i++]);
  }
  return out;
}

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }

std::pair<std::uint64_t, std::uint64_t> query_vram_mb(int device) {
  std::size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return {0, 0};
  }
  return {free_b >> 20, total_b >> 20};
}

struct ServerState {
  tela_engine* engine = nullptr;
  std::atomic<tela_engine*> live_engine{nullptr};
  std::atomic<bool> vram_resident{false};
  int device = 0;
  engine::VideoEncodeOptions video_encode{};
  ServeOptionPolicy policy;
  std::vector<parse::ModelRoot> model_roots;
  std::vector<std::string> last_options;
  std::mutex render_mu;
};

RenderResult execute_render(ServerState& st, const RenderSpec& job, const ProgressFn& on_progress,
                            const PreviewFn& on_preview = {}) {
  const fetch::ScopedOffline no_remote_fetch;
  const auto t0 = Clock::now();
  if (output_needs_ffmpeg(parse::path_from_utf8(job.out)))
    engine::require_media_tool("ffmpeg", "the served output " + job.out);
  const RefBundle refs = parse_refs(job.refs);
  check_audio_ref_mode(refs.audios.size(), job.options);

  const fs::path out_path = parse::path_from_utf8(job.out);
  const bool is_image_out = is_image_output_ext(out_path);
  const std::string req_model = !job.model.empty() ? job.model : find_option_value(job.options, "checkpoint");
  const std::string job_up = find_option_value(job.options, "upscaler");
  const std::string job_up_low = ascii_lower(job_up);
  const bool has_job_upscaler = !job_up.empty() && job_up_low != "off" && job_up_low != "none";
  const bool standalone_http_upscale =
      req_model.empty() &&
      (st.policy.startup_is_upscaler || (has_job_upscaler && job.prompt.empty() && !has_prompt_source(job.options)));

  std::string resolved_ckpt = standalone_http_upscale ? std::string{} : st.policy.startup_checkpoint;
  std::string target_family = standalone_http_upscale ? std::string{} : st.policy.startup_family;
  std::optional<engine::ModelSpec> pre_spec;
  if (!req_model.empty() && ascii_lower(req_model) != "default" && ascii_lower(req_model) != "tela") {
    const fs::path ckpt_path = parse::resolve_model(req_model, "diffusion_models", st.model_roots, "checkpoint", true, false);
    resolved_ckpt = ckpt_path.string();
    if (auto p = probe_cached(ckpt_path); p && p->family) {
      target_family = p->spec.family ? std::string(p->spec.family) : std::string(p->family->name);
      pre_spec = p->spec;
    }
  } else if (standalone_http_upscale && has_job_upscaler) {
    try {
      const engine::UpscalerSpec us = engine::parse_upscaler_spec("upscaler", job_up);
      const fs::path up_ckpt = engine::resolve_upscaler_path(us.checkpoint, st.model_roots, false);
      if (auto p = probe_cached(up_ckpt)) pre_spec = p->spec;
    } catch (...) {}
  } else if (!st.policy.startup_checkpoint.empty()) {
    if (auto p = probe_cached(parse::path_from_utf8(st.policy.startup_checkpoint))) pre_spec = p->spec;
  }

  const bool has_single_video_guide = refs.guides.size() == 1 && refs.sheets.empty() && refs.audios.empty();
  const bool pre_stream_source =
      pre_spec && pre_spec->supports_streaming_source && !is_image_out && has_single_video_guide;
  RefBundle eager_refs = refs;
  if (pre_stream_source) eager_refs.guides.clear();
  LoadedRefs media = load_render_refs(eager_refs, job.frames, standalone_http_upscale ? 0.0 : 24.0);
  std::vector<std::string> eff = build_effective_options(st.policy, resolved_ckpt, target_family, job.options);
  if (!job.preview.empty()) eff.push_back("preview=" + job.preview);
  if (refs.has_prompt_refs()) eff.push_back("prompt-refs=" + prompt_refs_value(refs));
  const std::string eff_preview_val = find_option_value(eff, "preview");
  const bool preview_enabled =
      on_preview && !eff_preview_val.empty() &&
      engine::parse_preview_spec("preview", eff_preview_val).hud != engine::PreviewMode::off;
  engine::VideoEncodeOptions encode = st.video_encode;
  if (job.video_flags.has_crf) encode.crf = job.video_encode.crf;
  if (!job.video_encode.pix_fmt.empty()) encode.pix_fmt = job.video_encode.pix_fmt;
  if (job.video_flags.has_codec) encode.codec = job.video_encode.codec;
  if (job.video_flags.has_preset) encode.preset = job.video_encode.preset;
  try { engine::validate_video_encode(encode); }
  catch (const std::exception& e) { throw BadRequest(e.what(), "video_preset"); }

  OwnedOutput owned;
  double fps = double(k_default_video_fps);
  bool streamed_output = false;
  {
    std::lock_guard<std::mutex> lk(st.render_mu);
    if (!st.engine) {
      std::vector<std::string> open_opts{"preload-codecs=on"};
      open_opts.insert(open_opts.end(), eff.begin(), eff.end());
      std::vector<const char*> ptrs;
      ptrs.reserve(open_opts.size());
      for (const std::string& o : open_opts) ptrs.push_back(o.c_str());
      tela_engine* eng = tela_open(ptrs.data(), int(ptrs.size()));
      if (!eng) throw std::runtime_error(tela_error(nullptr));
      st.engine = eng;
      st.live_engine.store(eng, std::memory_order_release);
      st.vram_resident.store(true, std::memory_order_release);
      st.last_options = eff;
    } else if (eff != st.last_options) {
      std::vector<std::string> reset_opts{"reset=on"};
      reset_opts.insert(reset_opts.end(), eff.begin(), eff.end());
      std::vector<const char*> ptrs;
      for (const std::string& o : reset_opts) ptrs.push_back(o.c_str());
      if (tela_set(st.engine, ptrs.data(), int(ptrs.size()))) { st.last_options.clear(); throw std::runtime_error(tela_error(st.engine)); }
      st.last_options = eff;
    }

    const engine::ModelSpec live_spec = engine::active_model_spec(st.engine);
    const std::optional<engine::ModelSpec> live_up_spec = engine::active_upscaler_spec(st.engine);
    const bool can_stream_source =
        live_spec.supports_streaming_source && !is_image_out && has_single_video_guide;
    const bool can_stream_sink =
        (live_up_spec ? live_up_spec->supports_streaming_sink : live_spec.supports_streaming_sink) &&
        !is_image_out && dub_source_video(eff).empty();

    const std::atomic<bool>* cancel = engine::cancel_flag(st.engine);
    std::unique_ptr<engine::VideoReader> stream_reader;
    if (can_stream_source) {
      stream_reader = std::make_unique<engine::VideoReader>(refs.guides[0].path, cancel);
    } else if (pre_stream_source && !refs.guides.empty()) {
      media.clips.push_back(engine::read_clip(refs.guides[0].path, job.frames > 0 ? job.frames + 32 : 0,
                                              standalone_http_upscale ? 0.0 : 24.0));
      media.guide_views = make_guide_views(media.clips, refs.guides);
    }

    std::unique_ptr<engine::VideoWriter> stream_writer;
    if (can_stream_sink) {
      engine::VideoWriterOptions wopts;
      wopts.encode = encode;
      wopts.cancel = cancel;
      if (!job.last_frame_out.empty()) wopts.save_last_frame_png = parse::path_from_utf8(job.last_frame_out);
      if (stream_reader && stream_reader->probe().has_audio) {
        wopts.default_audio = {engine::AudioSourceKind::copy_from_file, refs.guides[0].path,
                               stream_reader->probe().audio_codec, {}};
      }
      stream_writer = std::make_unique<engine::VideoWriter>(out_path, std::move(wopts));
    }

    const tela_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, job.prompt,
                                            job.width, job.height, job.frames, job.seed ? job.seed : random_seed(),
                                            job.prompt_neg, job.cfg);
    std::unique_ptr<ServePreviewCapture> preview_capture;
    if (preview_enabled) {
      try {
        preview_capture = std::make_unique<ServePreviewCapture>(on_preview, k_serve_preview_max_edge, st.engine,
                                                                job.preview_frames);
      } catch (...) {
        warn("serve", "preview capture unavailable; continuing render");
      }
    }
    ProgressRelay rctx{on_progress ? &on_progress : nullptr, st.engine, 0, preview_capture.get()};
    if (on_progress || preview_capture) tela_set_progress(st.engine, &ProgressRelay::callback, &rctx);
    struct Detach {
      tela_engine* eng;
      ServePreviewCapture* cap;
      ~Detach() {
        tela_set_progress(eng, nullptr, nullptr);
        if (cap) cap->finish();
      }
    } detach{st.engine, preview_capture.get()};

    st.vram_resident.store(true, std::memory_order_release);
    tela_outputs out{};
    if (stream_reader || stream_writer) {
      streamed_output = engine::render_stream(st.engine, inputs, {stream_reader.get(), stream_writer.get()}, out);
      if (stream_reader) stream_reader->close();
      if (stream_writer && streamed_output) stream_writer->finish();
    } else {
      if (tela_render(st.engine, &inputs, &out)) throw std::runtime_error(tela_error(st.engine));
    }
    tela_output_spec ospec{};
    tela_get_output_spec(st.engine, &ospec);
    if (ospec.fps > 0.f) fps = double(ospec.fps);
    if (streamed_output) owned.meta = out;
    else owned = copy_output(out);
  }
  const auto io0 = Clock::now();
  if (!streamed_output) {
    write_output_media(owned.view(), job.out, encode, fps, {}, dub_source_video(eff), job.output_compression);
    if (!job.last_frame_out.empty() && !owned.frames.empty() && owned.meta.frame_count > 0 && owned.meta.width > 0 &&
        owned.meta.height > 0) {
      tela_outputs last_view = owned.view();
      const std::size_t fbytes = std::size_t(owned.meta.width) * std::size_t(owned.meta.height) * 3;
      last_view.frames = owned.frames.data() + std::size_t(owned.meta.frame_count - 1) * fbytes;
      last_view.frame_count = 1;
      engine::write_image(last_view, parse::path_from_utf8(job.last_frame_out));
    }
  }
  const tela_outputs& out = owned.meta;
  const double dit_ms = out.sample_ms;
  return RenderResult{job.out, since_ms(t0), dit_ms, out.encode_ms, out.pack_ms, out.restore_ms, out.sample_ms,
                      out.decode_ms, streamed_output ? 0.0 : since_ms(io0), out.is_cache_hit != 0, out.frame_count,
                      out.width, out.height, out.audio_samples, out.audio_rate};
}

}

serve_detail::ServerCore::ServerCore(RenderBackend b, std::string h, int p, int workers)
    : backend(std::move(b)), bind_host(std::move(h)), max_workers(std::max(2, workers)),
      vram_loaded(!backend.start_free), last_idle_tp(Clock::now()), default_model(backend.default_model) {
  if (has_header_crlf(backend.cors_origin))
    throw BadRequest("cors_origin must not contain CR or LF characters", "cors_origin");
  if (has_header_crlf(backend.api_key))
    throw BadRequest("api_key must not contain CR or LF characters", "api_key");
  ready.store(backend.initially_ready, std::memory_order_release);
  if (backend.work_dir.empty()) {
    work_dir = fs::temp_directory_path() / ("tela_serve_" + std::to_string(os::process_id()) + "_" + std::to_string(random_seed()));
    owns_work_dir = true;
  } else work_dir = backend.work_dir;
  fs::create_directories(work_dir);

  // Pre-warm libstdc++ classic locale ctype cache on main thread to avoid TSan race in httplib workers.
  (void)std::use_facet<std::ctype<char>>(std::locale::classic()).narrow('A', 0);

  http.new_task_queue = [w = max_workers] { return new httplib::ThreadPool(static_cast<std::size_t>(w)); };
  http.set_payload_max_length(std::max<std::size_t>(1, backend.max_body_mb) << 20);
  http.set_read_timeout(30, 0);
  http.set_write_timeout(300, 0);
  http.set_keep_alive_timeout(15);
  http.set_keep_alive_max_count(100);
  register_routes();

  if (p == 0) {
    bound_port = http.bind_to_any_port(bind_host);
    if (bound_port <= 0) throw std::runtime_error("serve: failed to bind " + bind_host + ":0");
  } else {
    if (!http.bind_to_port(bind_host, p)) throw std::runtime_error("serve: failed to bind " + bind_host + ":" + std::to_string(p));
    bound_port = p;
  }
  worker = std::thread([this] { run_video_worker(); });
}

serve_detail::ServerCore::~ServerCore() noexcept { stop(); }

void serve_detail::ServerCore::start_bg() {
  std::lock_guard<std::mutex> lk(stop_mu);
  if (stopped || listen_thread.joinable()) return;
  listen_thread = std::thread([this] { http.listen_after_bind(); });
  http.wait_until_ready();
}

void serve_detail::ServerCore::stop() noexcept {
  std::unique_lock<std::mutex> lk(stop_mu);
  if (stopped) return;
  stopped = true;
  stop_cv.notify_all();
  draining.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> jlk(jobs_mu);
    worker_stop = true;
    queue.clear();
  }
  jobs_cv.notify_all();
  events_cv.notify_all();
  idle_cv.notify_all();
  if (backend.cancel) { try { backend.cancel(); } catch (...) {} }
  http.stop();
  if (listen_thread.joinable() && listen_thread.get_id() != std::this_thread::get_id()) listen_thread.join();
  stop_worker();
  if (owns_work_dir) { std::error_code ec; fs::remove_all(work_dir, ec); }
}

HttpServer::HttpServer(RenderBackend backend, std::string host, int port, int max_workers)
    : impl_(std::make_unique<Impl>(std::move(backend), std::move(host), port, max_workers)) {}
HttpServer::~HttpServer() noexcept = default;
int HttpServer::port() const noexcept { return impl_->bound_port; }
const std::string& HttpServer::host() const noexcept { return impl_->bind_host; }
void HttpServer::start() { impl_->start_bg(); }
void HttpServer::stop() noexcept { impl_->stop(); }
void HttpServer::set_ready(bool r) noexcept { impl_->on_ready_changed(r); }
void HttpServer::set_default_model(std::string model) { impl_->set_default_model(std::move(model)); }
void HttpServer::set_draining(bool d) noexcept { impl_->draining.store(d, std::memory_order_release); }
bool HttpServer::is_ready() const noexcept {
  return impl_->ready.load(std::memory_order_acquire) && !impl_->draining.load(std::memory_order_acquire);
}
std::uint64_t HttpServer::renders() const noexcept { return impl_->renders.load(std::memory_order_relaxed); }

void HttpServer::run(const std::atomic<bool>* external_stop) {
  start();
  if (!external_stop) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    impl_->stop_cv.wait(lk, [&] { return impl_->stopped; });
    return;
  }
  while (!external_stop->load(std::memory_order_acquire)) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    if (impl_->stop_cv.wait_for(lk, std::chrono::milliseconds(25), [&] { return impl_->stopped; })) return;
    if (!impl_->http.is_running()) break;
  }
  stop();
}

std::unique_ptr<ScopedLogSink> install_serve_log_sink(std::string_view log_format) {
  if (log_format != "json") return nullptr;
  return std::make_unique<ScopedLogSink>([](LogLevel level, std::string_view tag, std::string_view message) {
    const char* lvl = level == LogLevel::warn ? "warn" : (level == LogLevel::notice ? "notice" : "info");
    const std::string line =
        nlohmann::json{{"ts", unix_now()}, {"level", lvl}, {"tag", tag}, {"msg", strip_ansi_escapes(message)}}
            .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
        "\n";
    write_stderr_locked(line);
  });
}

int serve(const ServeConfig& cfg) {
  g_stop.store(false, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  const auto start_tp = Clock::now();
  const auto log_sink = install_serve_log_sink(cfg.log_format);

  ServerState st;
  auto close_engine_now = [&] {
    std::lock_guard<std::mutex> rlk(st.render_mu);
    st.live_engine.store(nullptr, std::memory_order_release);
    st.vram_resident.store(false, std::memory_order_release);
    if (st.engine) {
      tela_close(st.engine);
      st.engine = nullptr;
    }
  };
  const ScopeGuard close_engine{close_engine_now};
  st.device = cfg.device, st.video_encode = cfg.video_encode;
  partition_startup_options(cfg.engine_options, st.policy);
  if (!has_option_key(st.policy.global_options, "preview")) st.policy.global_options.emplace_back("preview=off");
  const std::string explicit_models = find_option_value(st.policy.global_options, "models");
  st.model_roots = parse::model_search_roots(explicit_models);

  cudaDeviceProp props{};
  std::string gpu_name = "CUDA GPU";
  if (os::has_cuda_driver()) {
    if (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess) gpu_name = parse::clean_gpu_name(props.name);
    else (void)cudaGetLastError();
  }
  std::mutex meta_mu;
  std::string active_model = "tela";
  engine::ModelSpec startup_spec{};
  std::exception_ptr load_error;

  if (cfg.start_free) {
    const fetch::ScopedOffline no_fetch;
    std::vector<std::string_view> views;
    views.reserve(cfg.engine_options.size());
    for (const std::string& o : cfg.engine_options) views.emplace_back(o);
    try {
      const engine::Options parsed = engine::parse_with_auto_preset(views);
      fs::path ckpt = parsed.checkpoint;
      bool standalone_up = false;
      if (!ckpt.empty()) {
        ckpt = parse::resolve_model(ckpt, "diffusion_models", st.model_roots, "checkpoint", true, false);
      } else if (parsed.upscaler) {
        standalone_up = true;
        ckpt = engine::resolve_upscaler_path(parsed.upscaler->checkpoint, st.model_roots, false);
      } else {
        for (const engine::Family& f : engine::families()) {
          if (f.find_default_ckpt) {
            if (const fs::path cand = f.find_default_ckpt(st.model_roots, false); !cand.empty()) {
              ckpt = cand;
              break;
            }
          }
        }
      }
      if (!ckpt.empty()) {
        st.policy.startup_checkpoint = parse::utf8_from_path(ckpt);
        active_model = parse::utf8_from_path(ckpt.filename());
        if (const auto probed = probe_cached(ckpt)) {
          startup_spec = probed->spec;
          st.policy.startup_family =
              probed->spec.family ? std::string(probed->spec.family)
                                  : (probed->family ? std::string(probed->family->name) : std::string{});
          st.policy.startup_is_upscaler = standalone_up || probed->spec.is_upscaler;
        }
      }
    } catch (const std::exception& e) {
      warn("serve", std::format("start-free startup probe skipped: {}", e.what()));
    } catch (...) {
      warn("serve", "start-free startup probe skipped");
    }
  }

  RenderBackend backend;
  backend.gpu_name = gpu_name, backend.default_model = active_model;
  backend.models_dir = parse::resolve_models_dir(explicit_models), backend.model_roots = st.model_roots;
  backend.work_dir = cfg.work_dir, backend.api_key = cfg.api_key, backend.cors_origin = cfg.cors_origin;
  backend.log_format = cfg.log_format, backend.job_ttl_s = cfg.job_ttl_s, backend.max_work_mb = cfg.max_work_mb;
  backend.max_body_mb = cfg.max_body_mb, backend.max_video_jobs = cfg.max_video_jobs;
  backend.max_image_artifacts = cfg.max_image_artifacts, backend.allow_local_paths = cfg.allow_local_paths;
  backend.allow_legacy_render = cfg.allow_legacy_render, backend.initially_ready = cfg.start_free;
  backend.start_free = cfg.start_free;
  backend.idle_unload_ms = static_cast<std::int64_t>(cfg.idle_unload_seconds) * 1000;
  backend.preload_codecs = serves_preloaded_codecs(st.policy.global_options);
  backend.strict_fastpath = serves_strict_fastpath(st.policy.global_options);
  backend.resolve_spec = [&](std::string_view model) -> std::optional<engine::ModelSpec> {
    std::string def_m; engine::ModelSpec def_s{};
    { std::lock_guard<std::mutex> lk(meta_mu); def_m = active_model; def_s = startup_spec; }
    const std::string low = ascii_lower(model);
    return (model.empty() || low == "default" || low == "tela" || model == def_m) ? std::optional<engine::ModelSpec>(def_s)
                                                                                  : probe_model_in_roots(model, st.model_roots);
  };
  backend.vram_mb = [&] { return query_vram_mb(st.device); };
  backend.is_vram_resident = [&st] { return st.vram_resident.load(std::memory_order_acquire); };
  const bool want_preload = backend.preload_codecs;
  backend.residency_status = [&st, want_preload]() -> engine::ResidencyStatus {
    if (tela_engine* eng = st.live_engine.load(std::memory_order_acquire)) return engine::residency_status(eng);
    return {.preload_requested = want_preload};
  };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (!st.engine) {
      st.vram_resident.store(false, std::memory_order_release);
      return query_vram_mb(st.device);
    }
    if (tela_free_vram(st.engine)) throw std::runtime_error(tela_error(st.engine));
    st.vram_resident.store(false, std::memory_order_release);
    return query_vram_mb(st.device);
  };
  backend.cancel = [&] { if (tela_engine* eng = st.live_engine.load(std::memory_order_acquire)) tela_cancel(eng); };
  backend.render = [&](const RenderSpec& job, const ProgressFn& on_progress) { return execute_render(st, job, on_progress); };
  backend.render_with_preview = [&](const RenderSpec& job, const ProgressFn& on_progress, const PreviewFn& on_preview) {
    return execute_render(st, job, on_progress, on_preview);
  };

  HttpServer server(std::move(backend), cfg.host, cfg.port);
  server.start();
  if (cfg.start_free) {
    log("serve", std::format("listening on {}:{} gpu={} (start-free: models load on first request{})",
                             server.host(), server.port(), gpu_name,
                             cfg.idle_unload_seconds > 0
                                 ? std::format(", idle_unload_s={}", cfg.idle_unload_seconds)
                                 : std::string{}));
  } else {
    log("serve", std::format("listening on {}:{} gpu={} (loading weights...)", server.host(), server.port(), gpu_name));
  }
  if (cfg.api_key.empty() && !auth::is_loopback_host(server.host())) {
    warn("serve", std::format("listening on {} with no --api-key: anyone able to reach this port can submit renders",
                              server.host()));
  } else if (!cfg.api_key.empty()) {
    log("serve", "API key required on /v1/* routes");
  }

  std::thread loader;
  if (!cfg.start_free) {
    loader = std::thread([&] {
      try {
        std::vector<std::string> open_options{"preload-codecs=on"};
        open_options.insert(open_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());
        if (!has_option_key(cfg.engine_options, "preview")) open_options.emplace_back("preview=off");
        std::vector<const char*> ptrs;
        for (const std::string& o : open_options) ptrs.push_back(o.c_str());
        tela_engine* eng = tela_open(ptrs.data(), int(ptrs.size()));
        if (!eng) throw std::runtime_error(tela_error(nullptr));
        tela_output_spec init_spec{};
        tela_get_output_spec(eng, &init_spec);
        {
          std::lock_guard<std::mutex> rlk(st.render_mu);
          st.engine = eng;
          st.live_engine.store(eng, std::memory_order_release);
          st.vram_resident.store(true, std::memory_order_release);
          st.policy.startup_family = init_spec.family ? init_spec.family : "";
          st.policy.startup_checkpoint = parse::utf8_from_path(engine::resolved_checkpoint(st.engine));
          st.last_options = build_effective_options(st.policy, st.policy.startup_checkpoint, st.policy.startup_family, {});
        }
        const std::string loaded_name =
            !st.policy.startup_checkpoint.empty()
                ? parse::utf8_from_path(parse::path_from_utf8(st.policy.startup_checkpoint).filename())
                : engine::render_meta(eng).model;
        engine::ModelSpec sp{};
        if (!st.policy.startup_checkpoint.empty()) {
          if (auto p = probe_cached(parse::path_from_utf8(st.policy.startup_checkpoint))) sp = p->spec;
        }
        else sp = {init_spec.family ? init_spec.family : "", 0, 16, init_spec.latent_c, init_spec.fps, init_spec.fps > 0.f, false};
        {
          std::lock_guard<std::mutex> rlk(st.render_mu);
          st.policy.startup_is_upscaler = sp.is_upscaler;
          st.last_options = build_effective_options(st.policy, st.policy.startup_checkpoint, st.policy.startup_family, {});
        }
        { std::lock_guard<std::mutex> lk(meta_mu); active_model = loaded_name; startup_spec = sp; }
        if (!loaded_name.empty()) server.set_default_model(loaded_name);
        server.set_ready(true);
        const std::string preset = engine::resolved_preset_label(eng);
        if (preset.empty()) {
          log("serve", std::format("ready model={} ready_s={:.2f}", loaded_name, since_ms(start_tp) / 1000.0));
        } else {
          log("serve", std::format("ready model={} preset={} ready_s={:.2f}", loaded_name, preset,
                                   since_ms(start_tp) / 1000.0));
        }
      } catch (...) {
        load_error = std::current_exception();
        g_stop.store(true, std::memory_order_release);
      }
    });
  }
  const ScopeGuard join_loader{[&] {
    g_stop.store(true, std::memory_order_release);
    if (loader.joinable()) loader.join();
  }};

  server.run(&g_stop);
  if (loader.joinable()) loader.join();
  close_engine_now();
  if (load_error) std::rethrow_exception(load_error);
  log("serve", std::format("shutdown complete (renders={})", static_cast<unsigned long long>(server.renders())));
  return 0;
}

ServeConfig parse_serve_args(const std::vector<std::string>& args) {
  ServeConfig cfg;
  cfg.cors_origin = os::env_var("TELA_CORS_ORIGIN");
  if (const std::string wd = os::env_var("TELA_WORK_DIR"); !wd.empty()) cfg.work_dir = wd;
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) std::tie(cfg.host, cfg.port) = parse_listen_addr(ls);

  VideoEncodeFlags video_flags;
  bool has_api_key = false;
  bool has_api_key_file = false;
  std::string raw_api_key;
  std::string api_key_file;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") std::tie(cfg.host, cfg.port) = parse_listen_addr(cur.need(key, eq));
    else if (key == "device") { const std::string v = cur.need(key, eq); cfg.device = parse_flag_int<int>(key, v); cfg.engine_options.push_back("device=" + v); }
    else if (key == "api-key") { has_api_key = true; raw_api_key = cur.need(key, eq); }
    else if (key == "api-key-file") { has_api_key_file = true; api_key_file = cur.need(key, eq); }
    else if (key == "cors-origin") { cfg.cors_origin = cur.need(key, eq); if (has_header_crlf(cfg.cors_origin)) usage("--cors-origin must not contain CR or LF"); }
    else if (key == "work-dir") cfg.work_dir = cur.need(key, eq);
    else if (key == "job-ttl-s") { cfg.job_ttl_s = parse_flag_int<int>(key, cur.need(key, eq)); if (cfg.job_ttl_s < 0) usage("--job-ttl-s must be 0 or more"); }
    else if (key == "max-work-mb") cfg.max_work_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq));
    else if (key == "max-body-mb") { cfg.max_body_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_body_mb == 0) usage("--max-body-mb must be positive"); }
    else if (key == "max-queue") { cfg.max_video_jobs = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_video_jobs == 0) usage("--max-queue must be positive"); }
    else if (key == "log-format") { cfg.log_format = ascii_lower(cur.need(key, eq)); if (cfg.log_format != "text" && cfg.log_format != "json") usage("--log-format must be text or json"); }
    else if (key == "allow-local-paths") cfg.allow_local_paths = eq ? parse::toggle(key, *eq) : true;
    else if (key == "allow-legacy-render") cfg.allow_legacy_render = eq ? parse::toggle(key, *eq) : true;
    else if (key == "start-free") cfg.start_free = eq ? parse::toggle(key, *eq) : true;
    else if (key == "idle-unload-seconds") {
      cfg.idle_unload_seconds = parse_flag_int<int>(key, cur.need(key, eq));
      constexpr int k_max_idle_unload_s = 86400 * 365;
      if (cfg.idle_unload_seconds < 0 || cfg.idle_unload_seconds > k_max_idle_unload_s)
        usage("--idle-unload-seconds must be in 0.." + std::to_string(k_max_idle_unload_s));
    } else if (key == "offline") fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, video_flags)) push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  cfg.api_key = auth::resolve_key(has_api_key, raw_api_key, has_api_key_file, api_key_file, os::env_var("TELA_API_KEY"));
  resolve_video_encode(cfg.video_encode, video_flags);
  return cfg;
}

namespace http {

int run(const std::vector<std::string>& args) {
  if (!args.empty() && (args[0] == "--help" || args[0] == "-h")) {
    std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), usage_text().c_str());
    return 0;
  }
  return serve(parse_serve_args(args));
}

}

}
