#pragma once

#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::cli {

using parse::ascii_lower;

enum class SpecPolicy : std::uint8_t { local_fs, http_upload };
enum class MetadataMode : std::uint8_t { none, sidecar, embed };

inline const char* metadata_mode_name(MetadataMode mode) noexcept {
  return mode == MetadataMode::sidecar ? "sidecar" : (mode == MetadataMode::embed ? "embed" : "none");
}

struct BadRequest : std::runtime_error {
  BadRequest(const std::string& message, std::optional<std::string> param_in = std::nullopt, int status_in = 400,
             std::optional<std::string> code_in = std::nullopt)
      : std::runtime_error(message), param(std::move(param_in)), status(status_in), code(std::move(code_in)) {}

  std::optional<std::string> param;
  int status = 400;
  std::optional<std::string> code;
};

struct VideoEncodeFlags {
  bool has_crf = false;
  bool has_codec = false;
  bool has_preset = false;
};

struct RenderSpec {
  std::string prompt, prompt_neg, model, size, out, last_frame_out, preview;
  std::vector<std::string> refs, options;
  int width = 0, height = 0, frames = 0;
  std::optional<double> seconds;
  float cfg = 0.0f;
  std::uint64_t seed = 0;
  engine::VideoEncodeOptions video_encode{};
  VideoEncodeFlags video_flags{};
  int output_compression = -1;
  int preview_frames = 1;
};

struct SizeSpec { bool is_wh = false; double mp = 0.0; std::string mp_text; int w = 0, h = 0; };
// Ref short-edge cap.
inline constexpr int k_ref_max_short_edge = 2048;
struct MediaRef { std::filesystem::path path; double mp = 0.0; std::uint64_t window_mask = 0; bool prompt_only = false; };
struct SheetRef { std::filesystem::path path; double mp = 0.0; std::uint64_t window_mask = 0; int short_edge = 0; bool prompt_only = false; };
using GuideRef = MediaRef;
enum class RefKind : std::uint8_t { image, video, audio };
struct ParsedRef {
  RefKind kind = RefKind::image;
  std::filesystem::path path;
  double mp = 0.0;
  std::uint64_t window_mask = 0;
  int short_edge = 0;
  bool prompt_only = false;
};

struct RefBundle {
  std::vector<GuideRef> guides;
  std::vector<SheetRef> sheets;
  std::vector<std::filesystem::path> audios;
  void add(const std::string& spec);
  bool has_prompt_refs() const noexcept;
};

struct LoadedRefs {
  std::vector<engine::Picture> sheets;
  std::vector<tela_picture> sheet_views;
  std::vector<engine::Clip> clips;
  std::vector<tela_video> guide_views;
  std::vector<engine::Pcm> sounds;
  std::vector<tela_audio_ref> audio_views;
};

struct OwnedOutput {
  std::vector<std::uint8_t> frames;
  std::vector<float> audio;
  tela_outputs meta{};
  tela_outputs view() const noexcept {
    tela_outputs v = meta;
    v.frames = frames.empty() ? nullptr : frames.data();
    v.audio = audio.empty() ? nullptr : audio.data();
    v.audio_samples = int(audio.size() / 2);
    return v;
  }
};
OwnedOutput copy_output(const tela_outputs& out);

struct ScopedTempFiles {
  std::vector<std::filesystem::path> paths;
  ScopedTempFiles() = default;
  ~ScopedTempFiles() noexcept { clear(); }
  ScopedTempFiles(const ScopedTempFiles&) = delete;
  ScopedTempFiles& operator=(const ScopedTempFiles&) = delete;
  ScopedTempFiles(ScopedTempFiles&& o) noexcept : paths(std::move(o.paths)) { o.paths.clear(); }
  ScopedTempFiles& operator=(ScopedTempFiles&& o) noexcept {
    if (this != &o) { clear(); paths = std::move(o.paths); o.paths.clear(); }
    return *this;
  }
  void clear() noexcept;
};

struct MediaResolver {
  SpecPolicy policy = SpecPolicy::http_upload;
  std::filesystem::path work_dir;
  ScopedTempFiles* temps = nullptr;
  std::atomic<std::uint64_t>* seq = nullptr;
  bool allow_local_paths = false;

  std::string resolve_prompt(std::string_view param, std::string_view value, bool strict_at_reject = false) const;
  std::string resolve_media(std::string_view param, std::string_view value, std::string_view fallback_ext = ".png") const;
  std::string materialize_upload(std::string_view param, std::string_view bytes, std::string_view filename,
                                 std::string_view content_type, std::string_view fallback_ext = ".png") const;
};

struct ServeOptionPolicy {
  std::vector<std::string> global_options, startup_family_options, default_preset_options;
  std::string startup_checkpoint, startup_family;
  bool startup_is_upscaler = false;
};

namespace base64 {
std::string encode(std::string_view input);
std::string decode(std::string_view input);
}

std::pair<std::string_view, std::string_view> split_media_option_modifiers(std::string_view value,
                                                                            std::string_view key = {});
std::filesystem::path extract_media_option_path(std::string_view value, std::string_view key = {});

template <class T>
inline bool read_integer(std::string_view text, T& out) {
  if (text.empty()) return false;
  std::string_view digits = text;
  if constexpr (std::is_signed_v<T>)
    if (digits.front() == '-') digits.remove_prefix(1);
  if (digits.empty()) return false;
  for (char c : digits)
    if (c < '0' || c > '9') return false;
  const auto [stop, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc{} && stop == text.data() + text.size();
}

std::uint64_t random_seed();
std::int64_t unix_now() noexcept;
using parse::path_from_utf8;
struct AudioSpec {
  bool is_mode = false;
  std::string path;
  std::string option_value;
};

bool is_audio_mode_word(std::string_view value);
AudioSpec parse_audio_spec(std::string_view raw);
std::optional<SizeSpec> parse_size(std::string_view text);
std::optional<RefKind> classify_media_ext(std::string_view ext) noexcept;
ParsedRef parse_ref_spec(const std::string& spec);
void apply_size_spec(const std::string& value, int& width, int& height, std::vector<std::string>& options,
                     const char* label = "--size");
std::string resolve_prompt_text(const std::string& value, std::string_view param = "prompt");
bool is_image_output_ext(const std::filesystem::path& path);
inline bool output_needs_ffmpeg(const std::filesystem::path& path) {
  if (path.empty()) return true;
  const std::string ext = ascii_lower(parse::utf8_from_path(path.extension()));
  return ext != ".safetensors" && ext != ".png";
}
bool serves_preloaded_codecs(const std::vector<std::string>& engine_options);
bool serves_strict_fastpath(const std::vector<std::string>& engine_options);
std::filesystem::path dub_source_video(const std::vector<std::string>& options);
void write_output_media(const tela_outputs& outputs, const std::filesystem::path& path,
                        const engine::VideoEncodeOptions& encode = {}, double fps = 24.0,
                        std::string_view metadata_json = {}, const std::filesystem::path& remux_video = {},
                        int image_compression = -1);
MetadataMode parse_metadata_mode(std::string_view raw);
std::filesystem::path metadata_sidecar_path(const std::filesystem::path& output_path);
void write_metadata_sidecar(const std::filesystem::path& output_path, const RenderSpec& spec);

std::vector<tela_picture> make_sheet_views(const std::vector<engine::Picture>& sheets, const std::vector<SheetRef>& refs);
std::vector<tela_video> make_guide_views(const std::vector<engine::Clip>& clips, const std::vector<GuideRef>& refs);
std::vector<tela_audio_ref> make_audio_views(const std::vector<engine::Pcm>& sounds);
tela_inputs build_inputs(const std::vector<tela_video>& guides, const std::vector<tela_picture>& sheets,
                       const std::vector<tela_audio_ref>& audios, const std::string& prompt, int width, int height,
                       int frames, std::uint64_t seed, const std::string& prompt_neg = {}, float cfg_scale = 0.0f);
RefBundle parse_refs(const std::vector<std::string>& refs);
std::string prompt_refs_value(const RefBundle& refs);
LoadedRefs load_refs(const RefBundle& refs, int max_clip_frames, double clip_target_fps = 24.0);
LoadedRefs load_render_refs(const RefBundle& refs, int frames, double clip_target_fps = 24.0);
void check_audio_ref_mode(std::size_t audio_ref_count, std::span<const std::string> opts);
void check_refs_exist(const RefBundle& refs, const std::string& prefix = {});

const engine::OptionDef* find_known_option(std::string_view normalized_key, const engine::Family* family = nullptr) noexcept;
const engine::OptionDef* find_known_role(engine::OptionRole role, const engine::Family* family = nullptr) noexcept;
bool has_prompt_source(std::span<const std::string> opts, const engine::Family* family = nullptr) noexcept;
bool has_option_key(std::span<const std::string> opts, std::string_view key);
std::string find_option_value(std::span<const std::string> opts, std::string_view key);

void validate_model_id(std::string_view requested);
void apply_spec_field(RenderSpec& spec, std::string_view raw_key, std::string_view value, SpecPolicy policy,
                      const engine::Family* family = nullptr, const MediaResolver* resolver = nullptr,
                      bool trusted_upload_path = false, std::string_view error_param = {});
void parse_spec_json(const nlohmann::json& j, RenderSpec& spec, SpecPolicy policy,
                     const engine::Family* family = nullptr, const MediaResolver* resolver = nullptr,
                     bool require_prompt = true);
nlohmann::json spec_to_json(const RenderSpec& spec);
RenderSpec load_spec_file(const std::filesystem::path& path);
void validate_spec_geometry(const RenderSpec& spec);
void validate_local_media_inputs(const RenderSpec& spec, const engine::Family* family = nullptr);
void preflight_validate_options(std::span<const std::string> opts, const engine::Family* family = nullptr,
                                const engine::ModelSpec* spec = nullptr);

void partition_startup_options(std::span<const std::string> engine_options, ServeOptionPolicy& policy,
                               const std::filesystem::path& default_preset = {});
std::vector<std::string> build_effective_options(const ServeOptionPolicy& policy, const std::string& resolved_ckpt,
                                                 const std::string& target_family,
                                                 std::span<const std::string> job_opts);
std::vector<std::string> build_shot_options(std::span<const std::string> base_opts,
                                            std::span<const std::string> shot_opts,
                                            std::string_view ff_key, std::string_view ff_val,
                                            std::string_view lf_key, std::string_view lf_val,
                                            std::string_view prompt_refs_val);

std::string checkpoint_format_label(std::string_view name);
bool is_probeable_model_entry(const std::filesystem::path& p);
std::optional<engine::ProbedModel> probe_cached(const std::filesystem::path& p);
std::optional<engine::ModelSpec> probe_model_in_roots(std::string_view model, std::span<const parse::ModelRoot> roots);
const engine::Family* probe_family_in_roots(std::string_view model, std::span<const parse::ModelRoot> roots);
nlohmann::json scan_diffusion_models(std::span<const parse::ModelRoot> roots, std::string_view active_model = {});
nlohmann::json scan_diffusion_models(const std::filesystem::path& models_dir, std::string_view active_model = {});
std::optional<nlohmann::json> find_model_entry(const nlohmann::json& list, std::string_view id_or_stem);

}
