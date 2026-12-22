#pragma once

#include "core/log.h"
#include "engine/media.h"
#include "engine/pipeline.h"
#include "render_spec.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {

inline constexpr std::size_t k_max_video_jobs = 64;
inline constexpr std::size_t k_max_image_artifacts = 32;
inline constexpr int k_default_video_fps = 24;
inline constexpr int k_default_video_seconds = 4;
inline constexpr std::string_view k_default_video_size = "720x1280";

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 8765;
  int device = 0;
  std::string api_key;
  std::string cors_origin;
  std::filesystem::path work_dir;
  std::string log_format = "text";
  int job_ttl_s = 3600;
  std::size_t max_work_mb = 0;
  std::size_t max_body_mb = 256;
  std::size_t max_video_jobs = k_max_video_jobs;
  std::size_t max_image_artifacts = k_max_image_artifacts;
  bool allow_local_paths = false;
  bool allow_legacy_render = false;
  bool start_free = false;
  int idle_unload_seconds = 0;
  std::vector<std::string> engine_options;
  engine::VideoEncodeOptions video_encode{};
};

struct RenderResult {
  std::string out;
  double wall_ms = 0.0;
  double dit_ms = 0.0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double restore_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double io_ms = 0.0;
  bool cache_hit = false;
  int frames = 0;
  int width = 0;
  int height = 0;
  int audio_samples = 0;
  int audio_rate = 0;
};

using ProgressFn = std::function<void(int)>;

inline constexpr int k_serve_preview_max_frames = 8;

struct PreviewFrame {
  std::shared_ptr<const std::string> png;
  int step = 0;
  int steps = 0;
  int width = 0;
  int height = 0;
  std::uint64_t seq = 0;
  int frame_count = 1;
  float fps = 0;
  bool neural = false;
};

using PreviewFn = std::function<void(PreviewFrame)>;

class ServePreviewCapture;

struct ProgressRelay {
  const ProgressFn* on_progress = nullptr;
  const tela_engine* engine = nullptr;
  int last_pct = 0;
  ServePreviewCapture* preview_capture = nullptr;

  int map_event(const tela_progress_event& ev, const engine::ProgressBand& band) const noexcept;
  void on_event(const tela_progress_event* ev);
  static void callback(void* raw, const tela_progress_event* ev);
};

std::string validate_http_preview(std::string_view raw);

struct RenderBackend {
  std::function<RenderResult(const RenderSpec&, const ProgressFn&)> render;
  std::function<RenderResult(const RenderSpec&, const ProgressFn&, const PreviewFn&)> render_with_preview;
  std::function<std::pair<std::uint64_t, std::uint64_t>()> free_vram;
  std::function<std::pair<std::uint64_t, std::uint64_t>()> vram_mb;
  std::function<bool()> is_vram_resident;
  std::function<engine::ResidencyStatus()> residency_status;
  std::function<void()> cancel;
  std::function<nlohmann::json()> list_models;
  std::function<std::optional<engine::ModelSpec>(std::string_view)> resolve_spec;
  std::function<const engine::Family*(std::string_view)> resolve_family;
  std::function<void(std::span<const std::filesystem::path>, const std::filesystem::path&,
                     const engine::VideoEncodeOptions&, std::string_view)> concat_clips;
  std::string gpu_name = "CUDA GPU";
  std::string default_model = "tela";
  std::filesystem::path models_dir;
  std::vector<parse::ModelRoot> model_roots;
  std::filesystem::path work_dir;
  std::string api_key;
  std::string cors_origin;
  std::string log_format = "text";
  int job_ttl_s = 3600;
  std::size_t max_work_mb = 0;
  std::size_t max_body_mb = 256;
  std::size_t max_video_jobs = k_max_video_jobs;
  std::size_t max_image_artifacts = k_max_image_artifacts;
  bool allow_local_paths = false;
  bool allow_legacy_render = false;
  bool preload_codecs = true;
  bool strict_fastpath = false;
  bool initially_ready = true;
  bool start_free = false;
  std::int64_t idle_unload_ms = 0;
};

bool has_header_crlf(std::string_view value) noexcept;
std::pair<std::string, int> parse_listen_addr(std::string_view addr);
ServeConfig parse_serve_args(const std::vector<std::string>& args);

class HttpServer {
 public:
  HttpServer(RenderBackend backend, std::string host = "127.0.0.1", int port = 0, int max_workers = 32);
  ~HttpServer() noexcept;
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  int port() const noexcept;
  const std::string& host() const noexcept;
  void start();
  void run(const std::atomic<bool>* external_stop = nullptr);
  void stop() noexcept;

  void set_ready(bool ready) noexcept;
  void set_default_model(std::string model);
  void set_draining(bool draining) noexcept;
  bool is_ready() const noexcept;
  std::uint64_t renders() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::unique_ptr<ScopedLogSink> install_serve_log_sink(std::string_view log_format);
int serve(const ServeConfig& cfg);

}
