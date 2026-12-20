// NTC-Trainer in-repo Vulkan material preview.
// Reference | MLP decompress | Residual + Settings panel.
// No NVIDIA SDK source. Uses system vulkan-1.dll and Khronos headers.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <shellapi.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "vulkan-1.lib")

namespace {

struct RgbaImage {
  int w = 0;
  int h = 0;
  std::vector<uint8_t> bgra;  // tightly packed BGRA8 for Vulkan B8G8R8A8 blit
};

struct Session {
  std::string title;
  std::string reference_path;
  std::string mlp_path;
  std::string residual_path;  // optional; computed if empty
  std::string ntc_cli;
  std::string material_manifest;
  std::string output_ntc;
  std::string work_dir;
  std::string settings_out;
  double current_loss = 0.0;
  double min_loss = 0.0;
  int min_loss_step = 0;
  int step = 0;
  double learning_rate = 0.0;
  bool has_learning_rate = false;
  double residual_amp = 8.0;
  int k_pixels_per_batch = 64;
  int training_steps = 100000;
  double bits_per_pixel = 5.0;
  double network_learning_rate = 0.0;
  bool has_network_lr = false;
  bool training = false;
  std::string loss_note;
  std::string status;
  std::string language = "en";  // "en" (default) or "zh"
};

// ---------------------------------------------------------------------------
// Unicode paths.
// Internal path strings are UTF-8. Command-line arguments from the CRT are in
// the ANSI code page, so argv is converted to UTF-8 once in main(). Session
// JSON is UTF-8 and may contain \uXXXX escapes. Every file-system or process
// API is called through its wide-character form.
// ---------------------------------------------------------------------------

static std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
  return w;
}

static std::string wide_to_utf8(const std::wstring& w) {
  if (w.empty()) return {};
  int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(size_t(n > 0 ? n : 0), '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}

static std::string acp_to_utf8(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_ACP, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_ACP, 0, s.data(), int(s.size()), w.data(), n);
  return wide_to_utf8(w);
}

static void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(char(cp));
  } else if (cp < 0x800) {
    out.push_back(char(0xC0 | (cp >> 6)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(char(0xE0 | (cp >> 12)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(char(0xF0 | (cp >> 18)));
    out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  }
}

static int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Decode JSON string escapes (including \uXXXX and surrogate pairs) into UTF-8.
static std::string json_unescape(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    char c = raw[i];
    if (c != '\\' || i + 1 >= raw.size()) {
      out.push_back(c);
      continue;
    }
    char e = raw[++i];
    switch (e) {
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      case 'u': {
        auto read_hex4 = [&](size_t at, uint32_t& v) -> bool {
          if (at + 4 > raw.size()) return false;
          v = 0;
          for (size_t k = 0; k < 4; ++k) {
            int d = hex_digit(raw[at + k]);
            if (d < 0) return false;
            v = (v << 4) | uint32_t(d);
          }
          return true;
        };
        uint32_t cp = 0;
        if (!read_hex4(i + 1, cp)) { out.push_back('\\'); out.push_back('u'); break; }
        i += 4;
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 < raw.size() && raw[i + 1] == '\\' && raw[i + 2] == 'u') {
          uint32_t lo = 0;
          if (read_hex4(i + 3, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            i += 6;
          }
        }
        append_utf8(out, cp);
        break;
      }
      default:
        out.push_back('\\');
        out.push_back(e);
        break;
    }
  }
  return out;
}

static std::string read_file(const std::string& path) {
  std::ifstream in(utf8_to_wide(path).c_str(), std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static std::string json_get_string(const std::string& json, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  auto pos = json.find(pat);
  if (pos == std::string::npos) return {};
  pos = json.find(':', pos);
  if (pos == std::string::npos) return {};
  pos = json.find('"', pos);
  if (pos == std::string::npos) return {};
  auto end = json.find('"', pos + 1);
  while (end != std::string::npos && json[end - 1] == '\\') {
    end = json.find('"', end + 1);
  }
  if (end == std::string::npos) return {};
  return json_unescape(json.substr(pos + 1, end - pos - 1));
}

static double json_get_number(const std::string& json, const std::string& key, double def) {
  const std::string pat = "\"" + key + "\"";
  auto pos = json.find(pat);
  if (pos == std::string::npos) return def;
  pos = json.find(':', pos);
  if (pos == std::string::npos) return def;
  pos++;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) pos++;
  if (pos < json.size() && json[pos] == 'n') return def;  // null
  try {
    return std::stod(json.substr(pos));
  } catch (...) {
    return def;
  }
}

static bool json_get_bool(const std::string& json, const std::string& key, bool def) {
  const std::string pat = "\"" + key + "\"";
  auto pos = json.find(pat);
  if (pos == std::string::npos) return def;
  pos = json.find(':', pos);
  if (pos == std::string::npos) return def;
  auto sub = json.substr(pos + 1, 10);
  if (sub.find("true") != std::string::npos) return true;
  if (sub.find("false") != std::string::npos) return false;
  return def;
}

static RgbaImage load_image_bgra(const std::string& path) {
  RgbaImage out;
  int w = 0, h = 0, n = 0;
  std::string bytes = read_file(path);
  stbi_uc* data = bytes.empty() ? nullptr
      : stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()), int(bytes.size()), &w, &h, &n, 4);
  if (!data) {
    throw std::runtime_error("failed to load image: " + path);
  }
  out.w = w;
  out.h = h;
  out.bgra.resize(size_t(w) * size_t(h) * 4);
  for (int i = 0; i < w * h; ++i) {
    out.bgra[size_t(i) * 4 + 0] = data[i * 4 + 2];
    out.bgra[size_t(i) * 4 + 1] = data[i * 4 + 1];
    out.bgra[size_t(i) * 4 + 2] = data[i * 4 + 0];
    out.bgra[size_t(i) * 4 + 3] = data[i * 4 + 3];
  }
  stbi_image_free(data);
  return out;
}

static RgbaImage make_residual(const RgbaImage& ref, const RgbaImage& mlp, double amp) {
  RgbaImage out;
  out.w = std::min(ref.w, mlp.w);
  out.h = std::min(ref.h, mlp.h);
  out.bgra.resize(size_t(out.w) * size_t(out.h) * 4);
  for (int y = 0; y < out.h; ++y) {
    for (int x = 0; x < out.w; ++x) {
      size_t ri = (size_t(y) * ref.w + x) * 4;
      size_t mi = (size_t(y) * mlp.w + x) * 4;
      size_t oi = (size_t(y) * out.w + x) * 4;
      for (int c = 0; c < 3; ++c) {
        int d = std::abs(int(ref.bgra[ri + c]) - int(mlp.bgra[mi + c]));
        int v = int(std::lround(d * amp));
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        out.bgra[oi + c] = uint8_t(v);
      }
      out.bgra[oi + 3] = 255;
    }
  }
  return out;
}

static double mean_mse(const RgbaImage& ref, const RgbaImage& mlp) {
  int w = std::min(ref.w, mlp.w);
  int h = std::min(ref.h, mlp.h);
  if (w <= 0 || h <= 0) return 0.0;
  double acc = 0.0;
  int n = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      size_t ri = (size_t(y) * ref.w + x) * 4;
      size_t mi = (size_t(y) * mlp.w + x) * 4;
      for (int c = 0; c < 3; ++c) {
        double d = (double(ref.bgra[ri + c]) - double(mlp.bgra[mi + c])) / 255.0;
        acc += d * d;
        ++n;
      }
    }
  }
  return n ? acc / n : 0.0;
}

static void check_vk(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed (%d)", what, int(r));
    throw std::runtime_error(buf);
  }
}

struct GpuImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint32_t width = 0;
  uint32_t height = 0;
};


// Setting panel interface language. Text is UTF-8; drawing uses the wide GDI API
// with a CJK-capable font so Chinese labels render correctly.
struct PanelText {
  const char* setting;
  const char* dashboard;
  const char* current_loss;
  const char* min_loss;
  const char* current_minus_min;
  const char* step;
  const char* learning_rate;
  const char* training;
  const char* on;
  const char* off;
  const char* controls;
  const char* fields[5];
  const char* default_value;
  const char* apply;
  const char* batch_note;
};

static const PanelText kPanelEn = {
    "Setting", "NTC material dashboard", "Current Loss", "Min Loss", "Current - Min", "Step",
    "Learning Rate", "Training", "ON", "OFF", "View / Train controls",
    {"Residual amp", "kPixelsPerBatch", "trainingSteps", "bitsPerPixel", "network LR"},
    "default", "[ Apply / Recompress ]",
    "kPixelsPerBatch = kilopixels/step on GPU via ntc-cli. Lower it to reduce VRAM.",
};

static const PanelText kPanelZh = {
    "设置", "NTC 材质面板", "当前 Loss", "最小 Loss", "当前 - 最小", "步数",
    "学习率", "训练", "开", "关", "查看 / 训练控制",
    {"残差放大", "kPixelsPerBatch", "训练步数", "每像素位数", "网络学习率"},
    "默认", "[ 应用 / 重新压缩 ]",
    "kPixelsPerBatch 是 GPU 上 ntc-cli 每步处理的千像素数。显存不足时请调低。",
};

static const PanelText& panel_text(const Session& s) {
  return s.language == "zh" ? kPanelZh : kPanelEn;
}

// Translate status / note sentences written by the preview pipeline or by Apply.
static std::string localize_message(const Session& s, const std::string& msg) {
  if (s.language != "zh" || msg.empty()) return msg;
  static const std::pair<const char*, const char*> table[] = {
      {"Training OFF (viewing compressed material)", "训练关闭（正在查看已压缩材质）"},
      {"Viewing compressed material", "正在查看已压缩材质"},
      {"Current Loss is reconstruction MSE (reference vs decompressed MLP). "
       "Training PSNR history was not stored in this package.",
       "当前 Loss 是重建均方误差（参考图与 MLP 解压结果之差）。此压缩包未保存训练 PSNR 历史。"},
      {"Current/Min Loss derived from recorded ntc-cli intermediate PSNR lines.",
       "当前/最小 Loss 由记录的 ntc-cli 中间 PSNR 计算得出。"},
      {"Recompress finished", "重新压缩完成"},
      {"Compressing with ntc-cli (Vulkan)...", "正在用 ntc-cli（Vulkan）压缩..."},
      {"Settings stored. Provide ntc-cli + material to live-recompress.",
       "设置已保存。需要 ntc-cli 和材质才能实时重新压缩。"},
      {"Invalid number", "无效数字"},
  };
  for (const auto& kv : table) {
    if (msg == kv.first) return kv.second;
  }
  const std::string exit_prefix = "Compress exit ";
  if (msg.rfind(exit_prefix, 0) == 0) return "压缩退出码 " + msg.substr(exit_prefix.size());
  const std::string fail_prefix = "Recompress failed: ";
  if (msg.rfind(fail_prefix, 0) == 0) return "重新压缩失败：" + msg.substr(fail_prefix.size());
  return msg;
}

static size_t utf8_char_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) return 2;
  if ((c & 0xF0) == 0xE0) return 3;
  if ((c & 0xF8) == 0xF0) return 4;
  return 1;
}

class PreviewApp {
 public:
  Session session;
  RgbaImage ref_img, mlp_img, res_img, panel_img;
  int focused_field = 0;  // 0 residual_amp, 1 kPixels, 2 steps, 3 bpp, 4 net_lr
  std::string edit_buf;
  bool editing = false;
  bool dirty_panel = true;
  bool dirty_images = true;
  bool quit = false;
  int auto_close_ms = -1;
  std::string screenshot_path;
  DWORD start_tick = 0;

  HWND hwnd = nullptr;
  HINSTANCE hinstance = nullptr;

  VkInstance instance = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkFormat swap_format = VK_FORMAT_B8G8R8A8_UNORM;
  VkExtent2D swap_extent{};
  std::vector<VkImage> swap_images;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkSemaphore image_available = VK_NULL_HANDLE;
  VkSemaphore render_finished = VK_NULL_HANDLE;
  GpuImage gpu_ref{}, gpu_mlp{}, gpu_res{}, gpu_panel{};
  VkPhysicalDeviceMemoryProperties mem_props{};

  static PreviewApp* g_self;

  static LRESULT CALLBACK WndProc(HWND h, UINT msg, WPARAM w, LPARAM l) {
    if (g_self) return g_self->handle(h, msg, w, l);
    return DefWindowProcW(h, msg, w, l);
  }

  LRESULT handle(HWND h, UINT msg, WPARAM w, LPARAM l) {
    switch (msg) {
      case WM_CLOSE:
        DestroyWindow(h);
        return 0;
      case WM_DESTROY:
        quit = true;
        PostQuitMessage(0);
        return 0;
      case WM_LBUTTONDOWN: {
        int x = LOWORD(l);
        int y = HIWORD(l);
        on_click(x, y);
        return 0;
      }
      case WM_KEYDOWN:
        on_key(int(w));
        return 0;
      case WM_CHAR:
        on_char(wchar_t(w));
        return 0;
      case WM_MOUSEWHEEL: {
        int delta = GET_WHEEL_DELTA_WPARAM(w);
        on_wheel(delta > 0 ? 1 : -1);
        return 0;
      }
      default:
        return DefWindowProcW(h, msg, w, l);
    }
  }

  void on_click(int x, int y) {
    const int panel_x = int(swap_extent.width) - 340;
    if (x < panel_x) return;
    int ly = y - 48;
    if (ly < 0) return;
    int row = ly / 28;
    // rows: metrics(0-5), then fields
    if (row >= 7 && row <= 11) {
      focused_field = row - 7;
      editing = true;
      edit_buf = field_value(focused_field);
      dirty_panel = true;
    } else if (row == 13) {
      apply_settings();
    }
  }

  std::string field_value(int idx) {
    char buf[64];
    switch (idx) {
      case 0: std::snprintf(buf, sizeof(buf), "%.3g", session.residual_amp); break;
      case 1: std::snprintf(buf, sizeof(buf), "%d", session.k_pixels_per_batch); break;
      case 2: std::snprintf(buf, sizeof(buf), "%d", session.training_steps); break;
      case 3: std::snprintf(buf, sizeof(buf), "%.3g", session.bits_per_pixel); break;
      case 4:
        if (session.has_network_lr) std::snprintf(buf, sizeof(buf), "%.6g", session.network_learning_rate);
        else std::snprintf(buf, sizeof(buf), "");
        break;
      default: buf[0] = 0;
    }
    return buf;
  }

  void commit_edit() {
    if (!editing) return;
    try {
      switch (focused_field) {
        case 0: session.residual_amp = std::max(0.25, std::stod(edit_buf)); rebuild_residual(); break;
        case 1: {
          int v = std::stoi(edit_buf);
          if (v <= 0 || v > 1000000) {
            session.status = "kPixelsPerBatch out of range (1..1000000)";
          } else {
            session.k_pixels_per_batch = v;
            session.status = "kPixelsPerBatch updated (Apply to recompress)";
          }
          break;
        }
        case 2: {
          int v = std::stoi(edit_buf);
          if (v <= 0) session.status = "trainingSteps must be > 0";
          else session.training_steps = v;
          break;
        }
        case 3: {
          double v = std::stod(edit_buf);
          if (v <= 0) session.status = "bitsPerPixel must be > 0";
          else session.bits_per_pixel = v;
          break;
        }
        case 4:
          if (edit_buf.empty()) {
            session.has_network_lr = false;
          } else {
            session.network_learning_rate = std::stod(edit_buf);
            session.has_network_lr = true;
          }
          break;
      }
    } catch (...) {
      session.status = "Invalid number";
    }
    editing = false;
    dirty_panel = true;
    write_settings_out();
  }

  void on_key(int vk) {
    if (vk == VK_ESCAPE) {
      quit = true;
      return;
    }
    if (vk == VK_TAB) {
      commit_edit();
      focused_field = (focused_field + 1) % 5;
      editing = true;
      edit_buf = field_value(focused_field);
      dirty_panel = true;
      return;
    }
    if (vk == VK_RETURN) {
      if (editing) commit_edit();
      else apply_settings();
      return;
    }
    if (vk == VK_BACK && editing && !edit_buf.empty()) {
      edit_buf.pop_back();
      dirty_panel = true;
    }
    if (vk == VK_UP || vk == VK_DOWN) {
      int dir = (vk == VK_UP) ? 1 : -1;
      nudge_field(dir);
    }
  }

  void on_char(wchar_t ch) {
    if (!editing) return;
    if (ch >= 32 && ch < 127) {
      edit_buf.push_back(char(ch));
      dirty_panel = true;
    }
  }

  void on_wheel(int dir) { nudge_field(dir); }

  void nudge_field(int dir) {
    switch (focused_field) {
      case 0: session.residual_amp = std::clamp(session.residual_amp * (dir > 0 ? 1.25 : 0.8), 0.25, 64.0); rebuild_residual(); break;
      case 1: session.k_pixels_per_batch = std::clamp(session.k_pixels_per_batch + dir * 64, 1, 1000000); break;
      case 2: session.training_steps = std::clamp(session.training_steps + dir * 32, 1, 10000000); break;
      case 3: session.bits_per_pixel = std::clamp(session.bits_per_pixel + dir * 0.25, 0.25, 20.0); break;
      case 4:
        if (!session.has_network_lr) { session.has_network_lr = true; session.network_learning_rate = 0.01; }
        session.network_learning_rate = std::max(1e-8, session.network_learning_rate * (dir > 0 ? 1.25 : 0.8));
        break;
    }
    if (editing) edit_buf = field_value(focused_field);
    dirty_panel = true;
    write_settings_out();
  }

  void rebuild_residual() {
    res_img = make_residual(ref_img, mlp_img, session.residual_amp);
    dirty_images = true;
    dirty_panel = true;
  }

  void write_settings_out() {
    if (session.settings_out.empty()) return;
    std::ofstream out(utf8_to_wide(session.settings_out).c_str(), std::ios::binary);
    out << "{\n";
    out << "  \"residual_amp\": " << session.residual_amp << ",\n";
    out << "  \"k_pixels_per_batch\": " << session.k_pixels_per_batch << ",\n";
    out << "  \"training_steps\": " << session.training_steps << ",\n";
    out << "  \"bits_per_pixel\": " << session.bits_per_pixel << ",\n";
    if (session.has_network_lr)
      out << "  \"network_learning_rate\": " << session.network_learning_rate << ",\n";
    else
      out << "  \"network_learning_rate\": null,\n";
    out << "  \"current_loss\": " << session.current_loss << ",\n";
    out << "  \"min_loss\": " << session.min_loss << ",\n";
    out << "  \"min_loss_step\": " << session.min_loss_step << ",\n";
    out << "  \"step\": " << session.step << "\n";
    out << "}\n";
  }

  void apply_settings() {
    commit_edit();
    write_settings_out();
    if (session.ntc_cli.empty() || session.material_manifest.empty() || session.output_ntc.empty()) {
      session.status = "Settings stored. Provide ntc-cli + material to live-recompress.";
      dirty_panel = true;
      return;
    }
    session.training = true;
    session.status = "Compressing with ntc-cli (Vulkan)...";
    dirty_panel = true;
    render_once();  // show status

    std::ostringstream cmd;
    cmd << "\"" << session.ntc_cli << "\""
        << " --loadManifest=\"" << session.material_manifest << "\""
        << " --compress"
        << " --bitsPerPixel=" << session.bits_per_pixel
        << " --generateMips"
        << " --saveCompressed=\"" << session.output_ntc << "\""
        << " --kPixelsPerBatch=" << session.k_pixels_per_batch
        << " --trainingSteps=" << session.training_steps;
    if (session.has_network_lr) {
      cmd << " --networkLearningRate=" << session.network_learning_rate;
    }
    cmd << " --vk";

    std::string log_path = session.work_dir.empty() ? "preview_compress.log" : (session.work_dir + "\\preview_compress.log");
    std::string full = cmd.str() + " > \"" + log_path + "\" 2>&1";
    // cmd /s /c strips only the outer quotes, so a quoted executable path stays intact.
    int rc = _wsystem((L"cmd /d /s /c \"" + utf8_to_wide(full) + L"\"").c_str());

    std::string log = read_file(log_path);
    // decompress
    std::string dec_dir = session.work_dir + "\\recompress_dec";
    CreateDirectoryW(utf8_to_wide(dec_dir).c_str(), nullptr);
    std::ostringstream dcmd;
    dcmd << "\"" << session.ntc_cli << "\""
         << " --loadCompressed=\"" << session.output_ntc << "\""
         << " --decompress --saveImages=\"" << dec_dir << "\""
         << " --bcFormat=none --imageFormat=bmp --vk";
    std::string dlog = session.work_dir + "\\preview_decompress.log";
    std::string dfull = dcmd.str() + " > \"" + dlog + "\" 2>&1";
    _wsystem((L"cmd /d /s /c \"" + utf8_to_wide(dfull) + L"\"").c_str());

    // reload mlp from same filename stem as before
    try {
      // Prefer matching basename of previous mlp
      std::string mlp_name = session.mlp_path;
      auto slash = mlp_name.find_last_of("\\/");
      std::string base = (slash == std::string::npos) ? mlp_name : mlp_name.substr(slash + 1);
      std::string candidate = dec_dir + "\\" + base;
      WIN32_FIND_DATAW fd;
      const std::wstring pattern = utf8_to_wide(dec_dir + "\\*.bmp");
      HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
      if (h != INVALID_HANDLE_VALUE) {
        // If exact name missing, take first bmp (single-map sessions) or matching
        bool loaded = false;
        do {
          std::string fname = wide_to_utf8(fd.cFileName);
          std::string p = dec_dir + "\\" + fname;
          if (_stricmp(fname.c_str(), base.c_str()) == 0) {
            mlp_img = load_image_bgra(p);
            session.mlp_path = p;
            loaded = true;
            break;
          }
        } while (FindNextFileW(h, &fd));
        if (!loaded) {
          // reset and take first
          FindClose(h);
          h = FindFirstFileW(pattern.c_str(), &fd);
          if (h != INVALID_HANDLE_VALUE) {
            std::string p = dec_dir + "\\" + wide_to_utf8(fd.cFileName);
            mlp_img = load_image_bgra(p);
            session.mlp_path = p;
            loaded = true;
          }
        }
        if (h != INVALID_HANDLE_VALUE) FindClose(h);
        if (!loaded) throw std::runtime_error("no decompressed bmp");
      } else {
        throw std::runtime_error("decompress produced no bmp");
      }
      rebuild_residual();
      session.current_loss = mean_mse(ref_img, mlp_img);
      if (session.current_loss < session.min_loss || session.min_loss_step == 0) {
        session.min_loss = session.current_loss;
        session.min_loss_step = session.training_steps;
      }
      session.step = session.training_steps;
      session.training = false;
      session.status = (rc == 0) ? "Recompress finished" : ("Compress exit " + std::to_string(rc));
      // parse PSNR if present
      parse_psnr_log(log);
    } catch (const std::exception& e) {
      session.training = false;
      session.status = std::string("Recompress failed: ") + e.what();
    }
    dirty_images = true;
    dirty_panel = true;
    write_settings_out();
  }

  void parse_psnr_log(const std::string& log) {
    // Training: N steps, ... intermediate PSNR: X dB
    double best = -1.0;
    int best_step = 0;
    double last = -1.0;
    int last_step = 0;
    std::istringstream ss(log);
    std::string line;
    while (std::getline(ss, line)) {
      auto p = line.find("Training:");
      auto q = line.find("intermediate PSNR:");
      if (p == std::string::npos || q == std::string::npos) continue;
      int step = 0;
      double psnr = 0.0;
      if (std::sscanf(line.c_str() + p, "Training: %d steps", &step) != 1) continue;
      auto r = line.find("PSNR:");
      if (r == std::string::npos) continue;
      if (std::sscanf(line.c_str() + r, "PSNR: %lf", &psnr) != 1) continue;
      last = psnr;
      last_step = step;
      if (psnr > best) { best = psnr; best_step = step; }
    }
    // Keep Current/Min Loss as reconstruction MSE. A log line of
    // "intermediate PSNR: inf" would otherwise become loss 0.
    if (last_step > 0) {
      session.step = last_step;
    }
    (void)best;
    (void)best_step;
    (void)last;
  }

  uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & flags) == flags) {
        return i;
      }
    }
    throw std::runtime_error("no suitable memory type");
  }

  GpuImage create_image(uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    GpuImage img;
    img.width = w;
    img.height = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_B8G8R8A8_UNORM;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check_vk(vkCreateImage(device, &ci, nullptr, &img.image), "vkCreateImage");
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check_vk(vkAllocateMemory(device, &ai, nullptr, &img.memory), "vkAllocateMemory(image)");
    check_vk(vkBindImageMemory(device, img.image, img.memory, 0), "vkBindImageMemory");
    return img;
  }

  void destroy_image(GpuImage& img) {
    if (img.image) vkDestroyImage(device, img.image, nullptr);
    if (img.memory) vkFreeMemory(device, img.memory, nullptr);
    img = {};
  }

  void upload_image(GpuImage& img, const RgbaImage& src) {
    if (img.image) destroy_image(img);
    img = create_image(src.w, src.h, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    VkDeviceSize size = VkDeviceSize(src.bgra.size());
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check_vk(vkCreateBuffer(device, &bci, nullptr, &staging), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, staging, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check_vk(vkAllocateMemory(device, &ai, nullptr, &staging_mem), "vkAllocateMemory(staging)");
    check_vk(vkBindBufferMemory(device, staging, staging_mem, 0), "vkBindBufferMemory");
    void* mapped = nullptr;
    check_vk(vkMapMemory(device, staging_mem, 0, size, 0, &mapped), "vkMapMemory");
    std::memcpy(mapped, src.bgra.data(), size_t(size));
    vkUnmapMemory(device, staging_mem);

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check_vk(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer(upload)");

    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = img.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {img.width, img.height, 1};
    vkCmdCopyBufferToImage(cmd, staging, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(upload)");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check_vk(vkResetFences(device, 1, &fence), "vkResetFences");
    check_vk(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit(upload)");
    check_vk(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(upload)");

    vkDestroyBuffer(device, staging, nullptr);
    vkFreeMemory(device, staging_mem, nullptr);
  }

  RgbaImage render_panel_bitmap(int w, int h) {
    RgbaImage img;
    img.w = w;
    img.h = h;
    img.bgra.assign(size_t(w) * size_t(h) * 4, 0);
    // dark background BGRA
    for (size_t i = 0; i < img.bgra.size(); i += 4) {
      img.bgra[i + 0] = 0x26;
      img.bgra[i + 1] = 0x25;
      img.bgra[i + 2] = 0x25;
      img.bgra[i + 3] = 255;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HDC hdc_screen = GetDC(nullptr);
    HDC hdc = CreateCompatibleDC(hdc_screen);
    HBITMAP dib = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ old = SelectObject(hdc, dib);
    RECT rc{0, 0, w, h};
    HBRUSH br = CreateSolidBrush(RGB(0x25, 0x25, 0x26));
    FillRect(hdc, &rc, br);
    DeleteObject(br);
    SetBkMode(hdc, TRANSPARENT);
    const bool zh = session.language == "zh";
    const PanelText& L = panel_text(session);
    auto text = [&](int x, int y, const char* s, COLORREF c) {
      SetTextColor(hdc, c);
      std::wstring ws = utf8_to_wide(s);
      TextOutW(hdc, x, y, ws.c_str(), int(ws.size()));
    };
    const wchar_t* face = zh ? L"Microsoft YaHei UI" : L"Segoe UI";
    const wchar_t* face_sm = zh ? L"Microsoft YaHei UI" : L"Consolas";
    HFONT font = CreateFontW(18, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             DEFAULT_PITCH | FF_SWISS, face);
    HFONT font_sm = CreateFontW(16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                DEFAULT_PITCH | FF_SWISS, face_sm);
    HGDIOBJ oldf = SelectObject(hdc, font);
    text(16, 12, L.setting, RGB(0x4f, 0xc1, 0xff));
    SelectObject(hdc, font_sm);
    text(16, 36, L.dashboard, RGB(0x9a, 0x9a, 0x9a));

    char line[256];
    int y = 64;
    auto row = [&](const char* label, const char* value) {
      text(16, y, label, RGB(0x9a, 0x9a, 0x9a));
      text(170, y, value, RGB(0xd4, 0xd4, 0xd4));
      y += 28;
    };
    std::snprintf(line, sizeof(line), "%.6g", session.current_loss);
    row(L.current_loss, line);
    std::snprintf(line, sizeof(line), "%.6g @ %d", session.min_loss, session.min_loss_step);
    row(L.min_loss, line);
    std::snprintf(line, sizeof(line), "%.6g", session.current_loss - session.min_loss);
    row(L.current_minus_min, line);
    std::snprintf(line, sizeof(line), "%d", session.step);
    row(L.step, line);
    if (session.has_learning_rate) std::snprintf(line, sizeof(line), "%.6g", session.learning_rate);
    else std::snprintf(line, sizeof(line), "%s", zh ? "无" : "n/a");
    row(L.learning_rate, line);
    std::snprintf(line, sizeof(line), "%s", session.training ? L.on : L.off);
    row(L.training, line);

    y += 8;
    text(16, y, L.controls, RGB(0x4f, 0xc1, 0xff));
    y += 24;
    const char* const* labels = L.fields;
    for (int i = 0; i < 5; ++i) {
      std::string val = (editing && focused_field == i) ? (edit_buf + "|") : field_value(i);
      if (val.empty()) val = L.default_value;
      COLORREF lc = (focused_field == i) ? RGB(0x4f, 0xc1, 0xff) : RGB(0xd4, 0xd4, 0xd4);
      text(16, y, labels[i], RGB(0x9a, 0x9a, 0x9a));
      text(170, y, val.c_str(), lc);
      y += 28;
    }
    y += 8;
    text(16, y, L.apply, RGB(0x89, 0xd1, 0x85));
    y += 28;
    // wrap status/note roughly
    auto wrap = [&](const std::string& s, COLORREF c) {
      std::string cur;
      size_t cols = 0;
      for (size_t i = 0; i < s.size();) {
        size_t len = utf8_char_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = 1;
        char ch = s[i];
        cur.append(s, i, len);
        cols += len >= 3 ? 2 : 1;  // CJK glyphs are about twice as wide
        i += len;
        if (cols >= 42 || ch == '\n') {
          cols = 0;
          text(16, y, cur.c_str(), c);
          y += 18;
          cur.clear();
        }
      }
      if (!cur.empty()) {
        text(16, y, cur.c_str(), c);
        y += 18;
      }
    };
    wrap(localize_message(session, session.status), RGB(0xf4, 0x87, 0x71));
    wrap(localize_message(session, session.loss_note), RGB(0xce, 0x91, 0x78));
    wrap(L.batch_note, RGB(0xce, 0x91, 0x78));

    SelectObject(hdc, oldf);
    DeleteObject(font);
    DeleteObject(font_sm);
    GdiFlush();
    std::memcpy(img.bgra.data(), bits, size_t(w) * size_t(h) * 4);
    SelectObject(hdc, old);
    DeleteObject(dib);
    DeleteDC(hdc);
    ReleaseDC(nullptr, hdc_screen);
    return img;
  }

  void create_window() {
    hinstance = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hinstance;
    wc.lpszClassName = L"NTCTrainerVulkanPreview";
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(IDC_ARROW));
    RegisterClassExW(&wc);
    std::wstring title = utf8_to_wide(session.title);
    hwnd = CreateWindowExW(0, wc.lpszClassName, title.c_str(),
                           WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                           80, 60, 1400, 820, nullptr, nullptr, hinstance, nullptr);
    if (!hwnd) throw std::runtime_error("CreateWindowExW failed");
    ShowWindow(hwnd, SW_SHOWNOACTIVATE);
    UpdateWindow(hwnd);
  }

  void create_device() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "NTC-Trainer Preview";
    app.apiVersion = VK_API_VERSION_1_1;
    const char* exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = exts;
    check_vk(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    VkWin32SurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    sci.hinstance = hinstance;
    sci.hwnd = hwnd;
    check_vk(vkCreateWin32SurfaceKHR(instance, &sci, nullptr, &surface), "vkCreateWin32SurfaceKHR");

    uint32_t count = 0;
    check_vk(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (!count) throw std::runtime_error("no Vulkan devices");
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    phys = devices[0];
    for (auto d : devices) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(d, &props);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
    }
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops.data());
    queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; ++i) {
      VkBool32 present = VK_FALSE;
      vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &present);
      if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
        queue_family = i;
        break;
      }
    }
    if (queue_family == UINT32_MAX) throw std::runtime_error("no graphics+present queue");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dexts;
    check_vk(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = queue_family;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    check_vk(vkCreateCommandPool(device, &pci, nullptr, &cmd_pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check_vk(vkAllocateCommandBuffers(device, &cai, &cmd), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    check_vk(vkCreateFence(device, &fci, nullptr, &fence), "vkCreateFence");
    VkSemaphoreCreateInfo sci2{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check_vk(vkCreateSemaphore(device, &sci2, nullptr, &image_available), "vkCreateSemaphore");
    check_vk(vkCreateSemaphore(device, &sci2, nullptr, &render_finished), "vkCreateSemaphore");
  }

  void create_swapchain() {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps);
    uint32_t fmt_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmt_count, formats.data());
    VkSurfaceFormatKHR chosen = formats[0];
    for (auto& f : formats) {
      if (f.format == VK_FORMAT_B8G8R8A8_UNORM) { chosen = f; break; }
    }
    swap_format = chosen.format;
    if (caps.currentExtent.width != UINT32_MAX) swap_extent = caps.currentExtent;
    else {
      RECT rc{};
      GetClientRect(hwnd, &rc);
      swap_extent.width = std::clamp(uint32_t(rc.right - rc.left), caps.minImageExtent.width, caps.maxImageExtent.width);
      swap_extent.height = std::clamp(uint32_t(rc.bottom - rc.top), caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && image_count > caps.maxImageCount) image_count = caps.maxImageCount;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface;
    sci.minImageCount = image_count;
    sci.imageFormat = swap_format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = swap_extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    check_vk(vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain), "vkCreateSwapchainKHR");
    uint32_t n = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &n, nullptr);
    swap_images.resize(n);
    vkGetSwapchainImagesKHR(device, swapchain, &n, swap_images.data());
  }

  void blit_to(VkCommandBuffer cbuf, VkImage src, uint32_t sw, uint32_t sh, VkImage dst,
               int dx0, int dy0, int dx1, int dy1) {
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {0, 0, 0};
    blit.srcOffsets[1] = {int32_t(sw), int32_t(sh), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[0] = {dx0, dy0, 0};
    blit.dstOffsets[1] = {dx1, dy1, 1};
    vkCmdBlitImage(cbuf, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
  }

  void render_once() {
    if (dirty_panel) {
      panel_img = render_panel_bitmap(340, int(swap_extent.height));
      upload_image(gpu_panel, panel_img);
      dirty_panel = false;
    }
    if (dirty_images) {
      upload_image(gpu_ref, ref_img);
      upload_image(gpu_mlp, mlp_img);
      upload_image(gpu_res, res_img);
      dirty_images = false;
    }

    check_vk(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    uint32_t index = 0;
    VkResult acq = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, image_available, VK_NULL_HANDLE, &index);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) return;
    check_vk(acq == VK_SUBOPTIMAL_KHR ? VK_SUCCESS : acq, "vkAcquireNextImageKHR");
    check_vk(vkResetFences(device, 1, &fence), "vkResetFences");
    check_vk(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check_vk(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");

    VkImage swap = swap_images[index];
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = swap;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkClearColorValue clear{{0.08f, 0.08f, 0.09f, 1.0f}};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, swap, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);

    const int panel_w = 340;
    const int gap = 8;
    const int label_h = 28;
    int content_w = int(swap_extent.width) - panel_w - gap * 2;
    int pane_w = (content_w - gap * 2) / 3;
    int pane_h = int(swap_extent.height) - label_h - gap * 2;
    if (pane_w < 1) pane_w = 1;
    if (pane_h < 1) pane_h = 1;
    int y0 = label_h + gap;
    blit_to(cmd, gpu_ref.image, gpu_ref.width, gpu_ref.height, swap, gap, y0, gap + pane_w, y0 + pane_h);
    blit_to(cmd, gpu_mlp.image, gpu_mlp.width, gpu_mlp.height, swap, gap * 2 + pane_w, y0, gap * 2 + pane_w * 2, y0 + pane_h);
    blit_to(cmd, gpu_res.image, gpu_res.width, gpu_res.height, swap, gap * 3 + pane_w * 2, y0, gap * 3 + pane_w * 3, y0 + pane_h);
    blit_to(cmd, gpu_panel.image, gpu_panel.width, gpu_panel.height, swap,
            int(swap_extent.width) - panel_w, 0, int(swap_extent.width), int(swap_extent.height));

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = 0;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &image_available;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &render_finished;
    check_vk(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_finished;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain;
    present.pImageIndices = &index;
    vkQueuePresentKHR(queue, &present);
  }

  void cleanup() {
    if (device) vkDeviceWaitIdle(device);
    destroy_image(gpu_ref);
    destroy_image(gpu_mlp);
    destroy_image(gpu_res);
    destroy_image(gpu_panel);
    if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
    if (image_available) vkDestroySemaphore(device, image_available, nullptr);
    if (render_finished) vkDestroySemaphore(device, render_finished, nullptr);
    if (fence) vkDestroyFence(device, fence, nullptr);
    if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
    if (device) vkDestroyDevice(device, nullptr);
    if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
    if (hwnd) DestroyWindow(hwnd);
  }

  int run() {
    g_self = this;
    start_tick = GetTickCount();
    create_window();
    create_device();
    create_swapchain();
    dirty_images = true;
    dirty_panel = true;
    write_settings_out();

    MSG msg{};
    while (!quit) {
      while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) quit = true;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
      }
      if (quit) break;
      if (auto_close_ms > 0 && int(GetTickCount() - start_tick) >= auto_close_ms) {
        quit = true;
        break;
      }
      try {
        render_once();
      } catch (const std::exception& e) {
        session.status = e.what();
        dirty_panel = true;
      }
      Sleep(16);
    }
    // optional screenshot via desktop BitBlt before cleanup? leave to Python WGC
    cleanup();
    g_self = nullptr;
    return 0;
  }
};

PreviewApp* PreviewApp::g_self = nullptr;

static Session load_session(const std::string& path) {
  std::string json = read_file(path);
  if (json.empty()) throw std::runtime_error("cannot read session: " + path);
  Session s;
  s.title = json_get_string(json, "title");
  if (s.title.empty()) s.title = "NTC-Trainer Vulkan Preview";
  s.reference_path = json_get_string(json, "reference");
  s.mlp_path = json_get_string(json, "mlp");
  s.residual_path = json_get_string(json, "residual");
  s.ntc_cli = json_get_string(json, "ntc_cli");
  s.material_manifest = json_get_string(json, "material_manifest");
  s.output_ntc = json_get_string(json, "output_ntc");
  s.work_dir = json_get_string(json, "work_dir");
  s.settings_out = json_get_string(json, "settings_out");
  s.loss_note = json_get_string(json, "loss_note");
  s.status = json_get_string(json, "status");
  {
    const std::string lang = json_get_string(json, "language");
    if (lang == "en" || lang == "zh") {
      s.language = lang;
    }
    // else keep the Session default (en)
  }
  s.current_loss = json_get_number(json, "current_loss", 0.0);
  s.min_loss = json_get_number(json, "min_loss", s.current_loss);
  s.min_loss_step = int(json_get_number(json, "min_loss_step", 0));
  s.step = int(json_get_number(json, "step", 0));
  s.residual_amp = json_get_number(json, "residual_amp", 8.0);
  s.k_pixels_per_batch = int(json_get_number(json, "k_pixels_per_batch", 64));
  s.training_steps = int(json_get_number(json, "training_steps", 100000));
  s.bits_per_pixel = json_get_number(json, "bits_per_pixel", 5.0);
  s.training = json_get_bool(json, "training", false);
  // learning rates optional
  if (json.find("\"learning_rate\"") != std::string::npos && json.find("\"learning_rate\": null") == std::string::npos) {
    s.learning_rate = json_get_number(json, "learning_rate", 0.0);
    s.has_learning_rate = true;
  }
  if (json.find("\"network_learning_rate\"") != std::string::npos && json.find("\"network_learning_rate\": null") == std::string::npos) {
    s.network_learning_rate = json_get_number(json, "network_learning_rate", 0.0);
    s.has_network_lr = true;
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string session_path;
    int auto_close_ms = -1;
    std::string screenshot;
    // Read arguments as UTF-16 so non-ASCII paths survive regardless of the
    // ANSI code page the CRT used to build argv.
    std::vector<std::string> args_utf8;
    {
      int wargc = 0;
      LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
      if (wargv) {
        for (int i = 0; i < wargc; ++i) args_utf8.push_back(wide_to_utf8(wargv[i]));
        LocalFree(wargv);
      } else {
        for (int i = 0; i < argc; ++i) args_utf8.push_back(acp_to_utf8(argv[i]));
      }
    }
    for (size_t i = 1; i < args_utf8.size(); ++i) {
      std::string a = args_utf8[i];
      if (a == "--session" && i + 1 < argc) session_path = args_utf8[++i];
      else if (a == "--auto-close-ms" && i + 1 < argc) auto_close_ms = std::atoi(args_utf8[++i].c_str());
      else if (a == "--screenshot" && i + 1 < argc) screenshot = args_utf8[++i];
      else if (a == "--vk") { /* accepted for CLI compatibility */ }
      else if (a == "--help") {
        std::puts("ntc-trainer-preview-vk --session session.json [--auto-close-ms N]");
        return 0;
      }
    }
    if (session_path.empty()) {
      std::fprintf(stderr, "error: --session is required\n");
      return 2;
    }
    PreviewApp app;
    app.session = load_session(session_path);
    app.auto_close_ms = auto_close_ms;
    app.screenshot_path = screenshot;
    app.ref_img = load_image_bgra(app.session.reference_path);
    app.mlp_img = load_image_bgra(app.session.mlp_path);
    if (!app.session.residual_path.empty()) {
      app.res_img = load_image_bgra(app.session.residual_path);
    } else {
      app.res_img = make_residual(app.ref_img, app.mlp_img, app.session.residual_amp);
    }
    if (app.session.current_loss == 0.0 && app.session.min_loss_step == 0) {
      app.session.current_loss = mean_mse(app.ref_img, app.mlp_img);
      app.session.min_loss = app.session.current_loss;
    }
    return app.run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
