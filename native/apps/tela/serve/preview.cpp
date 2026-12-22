#include "serve/preview.h"

#include "core/check.h"
#include "engine/media.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace tela::cli {
namespace {

// Per strip slot, before any staging allocation or transfer. A strip that cannot
// accommodate both endpoints is skipped rather than presented as motion.
constexpr std::size_t k_max_source_bytes = 64u << 20;
constexpr int k_strip_edge = 320;
constexpr int k_max_strip_pixels = 819200;
// The constructor limits both dimensions and count before any frame is acquired.
static_assert(k_serve_preview_max_frames * k_strip_edge * k_strip_edge <= k_max_strip_pixels);

int sample_count(int requested, int available, int w, int h, std::size_t pixel_bytes) {
  if (requested <= 0 || available <= 0 || w <= 0 || h <= 0) return 0;
  // Check source offsets in both modes. Only strip requests have a staging budget,
  // even when preallocating for one RGB frame or sampling a one-frame source.
  if (std::size_t(w) > std::numeric_limits<std::size_t>::max() / h / pixel_bytes / available) return 0;
  if (requested == 1) return 1;
  const auto pixels = std::size_t(w) * h;
  const int fit = int(k_max_source_bytes / pixel_bytes / pixels);
  const int wanted = std::min(requested, available);
  if (wanted > 1 && fit < 2) return 0;
  return std::min(wanted, fit);
}

std::size_t sample_index(int i, int n, int total) {
  return n == 1 ? std::size_t(total / 2) : std::size_t(i) * (total - 1) / (n - 1);
}

}  // namespace

int serve_detail::rgb_count(int requested, int available, int w, int h) {
  return sample_count(requested, available, w, h, 3);
}

int serve_detail::latent_count(const tela_progress_event& ev, int requested) {
  if (ev.latent_channels != k_latent_rgb_channels) return 0;
  return sample_count(requested, ev.video_t, ev.video_w, ev.video_h, k_latent_rgb_channels * sizeof(float));
}

ServePreviewCapture::SlotBuf::~SlotBuf() noexcept {
  if (device >= 0) {
    gpu::NothrowDeviceGuard dg(device);
    if (unfenced_stream) (void)cudaStreamSynchronize(unfenced_stream);
    if (dma_pending && dma_done) {
      dma_done.sync_nothrow();
      dma_pending = false;
    }
    dma_done.reset();
  }
}

ServePreviewCapture::ServePreviewCapture(PreviewFn on_preview, int max_edge, const tela_engine* engine,
                                         int preview_frames)
    : on_preview_(std::move(on_preview)), engine_(engine),
      max_edge_(std::clamp(max_edge, 16, preview_frames > 1 ? k_strip_edge : k_serve_preview_max_edge)),
      preview_frames_(std::clamp(preview_frames, 1, k_serve_preview_max_frames)) {
  for (Slot& s : slots_) s.buf = std::make_shared<SlotBuf>();
  worker_ = std::thread([this] { worker_loop(); });
}

ServePreviewCapture::~ServePreviewCapture() noexcept { finish(); }

void ServePreviewCapture::finish() noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (finished_) return;
    finished_ = true;
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  retired_bufs_.clear();
  for (Slot& s : slots_) s.buf.reset();
}

void ServePreviewCapture::prepare_sample_buffers(const tela_progress_event& ev) {
  const auto n = serve_detail::latent_count(ev, preview_frames_);
  const auto latent_floats = std::size_t(n) * k_latent_rgb_channels * ev.video_h * ev.video_w;
  const auto rgb_bytes = serve_detail::rgb_count(preview_frames_, 1, ev.width, ev.height)
                             ? std::size_t(ev.width) * ev.height * 3
                             : 0;
  const bool need_device = ev.cuda_stream != nullptr;
  const bool need_latent_grow = latent_floats > prepared_latent_floats_;
  const bool need_rgb_grow = rgb_bytes > prepared_rgb_bytes_;
  const std::size_t target_latent = std::max(prepared_latent_floats_, latent_floats);
  const std::size_t target_rgb = std::max(prepared_rgb_bytes_, rgb_bytes);
  const bool need_mode_switch = (need_device != prepared_device_) && target_latent > 0;
  const bool need_events = need_device && !prepared_device_;
  if (!need_latent_grow && !need_rgb_grow && !need_mode_switch && !need_events) return;

  const bool alloc_device = need_device;

  if (alloc_device && device_ < 0) {
    if (cudaGetDevice(&device_) != cudaSuccess) {
      (void)cudaGetLastError();
      device_ = -1;
    }
  }

  std::array<std::shared_ptr<SlotBuf>, 2> fresh;
  for (auto& b : fresh) {
    b = std::make_shared<SlotBuf>();
    if (alloc_device && device_ >= 0) {
      gpu::NothrowDeviceGuard dg(device_);
      b->device = device_;
      b->dma_done = gpu::Event::create();
    }
    if (target_latent > 0) {
      if (alloc_device) {
        auto pinned = std::make_unique<Pinned>(target_latent * sizeof(float));
        b->pinned_latent = std::move(pinned);
        b->pinned_floats = target_latent;
      } else {
        b->host_latent.resize(target_latent);
      }
    }
    if (target_rgb > 0) b->rgb_buf.reserve(target_rgb);
  }

  bool notify = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    for (int i = 0; i < 2; ++i) {
      Slot& s = slots_[std::size_t(i)];
      if (s.buf) {
        retired_bufs_.push_back(std::move(s.buf));
        notify = true;
      }
      s.buf = std::move(fresh[std::size_t(i)]);
      if (s.state == SlotState::ready) {
        s.state = SlotState::free;
        if (latest_slot_ == i) latest_slot_ = -1;
      }
    }
  }
  if (notify) cv_.notify_one();

  prepared_latent_floats_ = target_latent;
  prepared_rgb_bytes_ = target_rgb;
  prepared_device_ = alloc_device && device_ >= 0;
}

int ServePreviewCapture::try_claim_write_slot_locked() noexcept {
  auto dma_is_idle = [](SlotBuf& b) noexcept -> bool {
    if (b.unfenced_stream) return false;
    if (!b.dma_pending) return true;
    if (!b.dma_done) {
      b.dma_pending = false;
      return true;
    }
    try {
      if (b.dma_done.query()) {
        b.dma_pending = false;
        return true;
      }
    } catch (...) {
      return false;
    }
    return false;
  };

  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::free && s.buf && dma_is_idle(*s.buf)) {
      s.state = SlotState::writing;
      return i;
    }
  }
  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::ready && s.buf && dma_is_idle(*s.buf)) {
      s.state = SlotState::writing;
      if (latest_slot_ == i) latest_slot_ = -1;
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return i;
    }
  }
  dropped_.fetch_add(1, std::memory_order_relaxed);
  return -1;
}

void ServePreviewCapture::handle_frame_event(const tela_progress_event& ev) {
  const bool has_rgb = (ev.decoded_rgb != nullptr && ev.decoded_w > 0 && ev.decoded_h > 0);
  const int channels = ev.latent_channels;
  const int latent_frames = !has_rgb && ev.denoised ? serve_detail::latent_count(ev, preview_frames_) : 0;
  if (!has_rgb && !latent_frames) return;

  if (!ev.is_device && latent_frames) {
    const auto need = std::size_t(latent_frames) * channels * ev.video_h * ev.video_w;
    if (need > prepared_latent_floats_ || prepared_device_) prepare_sample_buffers(ev);
  }

  int wi = -1;
  std::uint64_t seq = 0;
  std::shared_ptr<SlotBuf> buf;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    wi = try_claim_write_slot_locked();
    if (wi < 0) return;
    buf = slots_[std::size_t(wi)].buf;
    seq = ++next_seq_;
  }

  bool committed = false;
  const ScopeGuard revert_slot{[&] {
    if (committed) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[std::size_t(wi)].state = SlotState::free;
  }};

  FrameMeta meta{};
  if (has_rgb) {
    const auto* rgb = ev.decoded_rgb;
    const int w = ev.decoded_w, h = ev.decoded_h;
    int total = 1;
    float fps = 0;
    if (preview_frames_ > 1 && engine_) {
      int vw = 0, vh = 0;
      if (tela_get_preview_frames(engine_, &rgb, &total, &vw, &vh, &fps) != 0 ||
          !rgb || total < 1 || vw != w || vh != h) {
        rgb = ev.decoded_rgb;
        total = 1;
        fps = 0;
      }
    }
    const int n = serve_detail::rgb_count(preview_frames_, total, w, h);
    if (!n) return;
    const auto [tw, th] = fit_preview_pixels(w, h, max_edge_);
    const auto bytes = std::size_t(w) * h * 3;
    // The engine owns RGB until the next step. Copy only selected frames.
    if (buf->rgb_buf.capacity() < bytes * n) buf->rgb_buf.reserve(bytes * n);
    buf->rgb_buf.resize(bytes * n);
    for (int i = 0; i < n; ++i)
      std::memcpy(buf->rgb_buf.data() + i * bytes, rgb + sample_index(i, n, total) * bytes, bytes);
    fps *= static_cast<float>(n) / static_cast<float>(total);
    buf->dma_pending = false;
    meta = FrameMeta{true, false, ev.step, ev.steps, 0, ev.decoded_w, ev.decoded_h, tw, th, seq, n, fps};
  } else {
    const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w);
    const std::size_t frame_floats = std::size_t(channels) * hw;
    const int n = latent_frames;
    bool from_pinned = false;
    if (ev.is_device) {
      if (!buf->pinned_latent || buf->pinned_floats < n * frame_floats || !buf->dma_done || !ev.cuda_stream) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const std::size_t hw_bytes = hw * sizeof(float);
      auto* dst = reinterpret_cast<float*>(buf->pinned_latent->data());
      auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
      // If submission or event recording fails, quarantine this slot. Only
      // the worker or finish() drains that stream when the buffer is retired.
      buf->unfenced_stream = stream;
      for (int i = 0; i < n; ++i) {
        const auto* src = ev.denoised + sample_index(i, n, ev.video_t) * hw;
        CUDA_CHECK(cudaMemcpy2DAsync(dst + i * frame_floats, hw_bytes, src, std::size_t(ev.video_t) * hw_bytes,
                                     hw_bytes, std::size_t(channels), cudaMemcpyDeviceToHost, stream));
      }
      buf->dma_done.record(stream);
      buf->dma_pending = true;
      buf->unfenced_stream = nullptr;
      from_pinned = true;
    } else {
      if (buf->host_latent.size() < n * frame_floats) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const std::size_t stride = std::size_t(ev.video_t) * hw;
      for (int i = 0; i < n; ++i) {
        for (int c = 0; c < channels; ++c) {
          const auto* src = ev.denoised + std::size_t(c) * stride + sample_index(i, n, ev.video_t) * hw;
          std::memcpy(buf->host_latent.data() + i * frame_floats + std::size_t(c) * hw, src, hw * sizeof(float));
        }
      }
      buf->dma_pending = false;
    }
    const int ref_w = ev.width > 0 ? ev.width : ev.video_w;
    const int ref_h = ev.height > 0 ? ev.height : ev.video_h;
    const auto [tw, th] = fit_preview_pixels(ref_w, ref_h, max_edge_);
    meta = FrameMeta{false, from_pinned, ev.step, ev.steps, channels, ev.video_w, ev.video_h, tw, th, seq, n, 0};
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stop_) {
      slots_[std::size_t(wi)].meta = meta;
      slots_[std::size_t(wi)].state = SlotState::ready;
      latest_slot_ = wi;
      committed = true;
    }
  }
  if (committed) cv_.notify_one();
}

void ServePreviewCapture::on_event(const tela_progress_event& ev) noexcept {
  if (!on_preview_) return;
  try {
    switch (ev.stage) {
      case TELA_STAGE_SAMPLE_START: prepare_sample_buffers(ev); break;
      case TELA_STAGE_STEP_X0: handle_frame_event(ev); break;
      case TELA_STAGE_DECODE_DONE:
        // A final middle frame must not replace the last motion strip.
        if (preview_frames_ == 1) handle_frame_event(ev);
        break;
      default: break;
    }
  } catch (...) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
  }
}

void ServePreviewCapture::encode_and_publish(const SlotBuf& buf, const FrameMeta& m,
                                             std::vector<std::uint8_t>& scratch_rgb,
                                             std::vector<std::uint8_t>& resized_rgb) {
  if (m.target_w <= 0 || m.target_h <= 0) return;
  const std::uint8_t* src_rgb = nullptr;
  const int enc_w = m.target_w;
  const int enc_h = m.target_h;

  const int strip_w = enc_w * m.frame_count;
  if (strip_w > k_max_strip_pixels / enc_h) return;
  const auto row = std::size_t(enc_w) * 3;
  const auto pixels = std::size_t(m.src_w) * m.src_h;
  std::vector<uint8_t> strip;
  if (m.frame_count > 1) strip.resize(std::size_t(strip_w) * enc_h * 3);
  for (int i = 0; i < m.frame_count; ++i) {
    if (m.is_rgb) {
      src_rgb = buf.rgb_buf.data() + i * pixels * 3;
    } else {
      const float* z = m.from_pinned ? reinterpret_cast<const float*>(buf.pinned_latent->data())
                                     : buf.host_latent.data();
      scratch_rgb.resize(pixels * 3);
      if (!project_latent_rgb(z + i * pixels * m.channels, m.channels, m.src_h, m.src_w, scratch_rgb.data())) return;
      src_rgb = scratch_rgb.data();
    }
    if (m.src_w != enc_w || m.src_h != enc_h) {
      resized_rgb.resize(row * enc_h);
      if (m.is_rgb) downsample_rgb_box(src_rgb, m.src_w, m.src_h, resized_rgb.data(), enc_w, enc_h);
      else resize_rgb(src_rgb, m.src_w, m.src_h, resized_rgb.data(), enc_w, enc_h);
      src_rgb = resized_rgb.data();
    }
    if (m.frame_count == 1) break;
    for (int y = 0; y < enc_h; ++y)
      std::memcpy(strip.data() + (std::size_t(y) * m.frame_count + i) * row, src_rgb + y * row, row);
  }
  const auto png_vec = engine::encode_png(strip.empty() ? src_rgb : strip.data(), strip_w, enc_h);
  auto png = std::make_shared<std::string>(reinterpret_cast<const char*>(png_vec.data()), png_vec.size());
  on_preview_(PreviewFrame{std::move(png), m.step, m.steps, enc_w, enc_h, m.seq, m.frame_count, m.fps, m.is_rgb});
}

void ServePreviewCapture::worker_loop() {
  std::vector<std::uint8_t> scratch_rgb;
  std::vector<std::uint8_t> resized_rgb;
  while (true) {
    int ri = -1;
    std::shared_ptr<SlotBuf> local_buf;
    FrameMeta local_meta{};
    std::vector<std::shared_ptr<SlotBuf>> local_retired;
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto has_pending = [&] {
        return latest_slot_ >= 0 && slots_[std::size_t(latest_slot_)].state == SlotState::ready;
      };
      cv_.wait(lk, [&] { return stop_ || has_pending() || !retired_bufs_.empty(); });
      if (!retired_bufs_.empty()) local_retired.swap(retired_bufs_);
      if (has_pending()) {
        ri = latest_slot_;
        latest_slot_ = -1;
        Slot& s = slots_[std::size_t(ri)];
        s.state = SlotState::reading;
        local_buf = s.buf;
        local_meta = s.meta;
      } else if (stop_) {
        lk.unlock();
        local_retired.clear();
        return;
      }
    }
    if (ri >= 0 && local_buf) {
      if (local_buf->dma_pending) {
        gpu::NothrowDeviceGuard dg(local_buf->device);
        if (local_buf->dma_done) local_buf->dma_done.sync_nothrow();
        local_buf->dma_pending = false;
      }
      try {
        encode_and_publish(*local_buf, local_meta, scratch_rgb, resized_rgb);
      } catch (...) {}
      local_buf.reset();
      {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[std::size_t(ri)].state = SlotState::free;
      }
    }
    local_retired.clear();
  }
}

}
