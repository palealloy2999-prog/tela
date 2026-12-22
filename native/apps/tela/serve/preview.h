#pragma once

#include "core/cuda_raii.h"
#include "core/ring.h"
#include "../preview.h"
#include "serve.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace tela::cli {

inline constexpr int k_serve_preview_max_edge = 512;

namespace serve_detail {
int rgb_count(int requested, int available, int w, int h);
int latent_count(const tela_progress_event& ev, int requested);
}  // namespace serve_detail

class ServePreviewCapture {
 public:
  explicit ServePreviewCapture(PreviewFn on_preview, int max_edge = k_serve_preview_max_edge,
                               const tela_engine* engine = nullptr, int preview_frames = 1);
  ~ServePreviewCapture() noexcept;
  ServePreviewCapture(const ServePreviewCapture&) = delete;
  ServePreviewCapture& operator=(const ServePreviewCapture&) = delete;

  void on_event(const tela_progress_event& ev) noexcept;
  void finish() noexcept;

  std::uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }

 private:
  enum class SlotState : std::uint8_t { free, writing, ready, reading };

  struct FrameMeta {
    bool is_rgb = false;
    bool from_pinned = false;
    int step = 0;
    int steps = 0;
    int channels = 0;
    int src_w = 0;
    int src_h = 0;
    int target_w = 0;
    int target_h = 0;
    std::uint64_t seq = 0;
    int frame_count = 1;
    float fps = 0;
  };

  struct SlotBuf {
    std::unique_ptr<Pinned> pinned_latent;
    std::size_t pinned_floats = 0;
    std::vector<float> host_latent;
    std::vector<std::uint8_t> rgb_buf;
    gpu::Event dma_done;
    bool dma_pending = false;
    cudaStream_t unfenced_stream = nullptr;
    int device = -1;

    ~SlotBuf() noexcept;
  };

  struct Slot {
    SlotState state = SlotState::free;
    std::shared_ptr<SlotBuf> buf;
    FrameMeta meta{};
  };

  void prepare_sample_buffers(const tela_progress_event& ev);
  void handle_frame_event(const tela_progress_event& ev);
  int try_claim_write_slot_locked() noexcept;
  void worker_loop();
  void encode_and_publish(const SlotBuf& buf, const FrameMeta& meta, std::vector<std::uint8_t>& scratch_rgb,
                          std::vector<std::uint8_t>& resized_rgb);

  PreviewFn on_preview_;
  const tela_engine* engine_;
  int max_edge_;
  int preview_frames_;
  int device_ = -1;
  bool prepared_device_ = false;
  std::size_t prepared_latent_floats_ = 0;
  std::size_t prepared_rgb_bytes_ = 0;

  std::mutex mu_;
  std::condition_variable cv_;
  std::array<Slot, 2> slots_;
  std::vector<std::shared_ptr<SlotBuf>> retired_bufs_;
  int latest_slot_ = -1;
  std::uint64_t next_seq_ = 0;
  bool stop_ = false;
  bool finished_ = false;
  std::thread worker_;

  std::atomic<std::uint64_t> dropped_{0};
};

}
