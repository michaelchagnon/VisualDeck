// SPDX-License-Identifier: MPL-2.0
// A stand-in for the NDI runtime, for tests of plugins/ndi only. The structures are written
// from the NDI SDK documentation's member lists (docs.ndi.video, "Frame Types"), in the
// documented order, so this checks that the plugin's ctypes layouts match a C compiler's.
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char* p_ndi_name; const char* p_url_address; } src_t;
typedef struct { bool show_local_sources; const char* p_groups; const char* p_extra_ips; } find_t;
typedef struct { src_t source_to_connect_to; int color_format; int bandwidth; bool allow_video_fields;
                 const char* p_ndi_recv_name; } recv_t;
typedef struct { int xres, yres; uint32_t FourCC; int frame_rate_N, frame_rate_D; float picture_aspect_ratio;
                 int frame_format_type; int64_t timecode; uint8_t* p_data; int line_stride_in_bytes;
                 const char* p_metadata; int64_t timestamp; } video_t;
typedef struct { const char* p_ndi_name; const char* p_groups; bool clock_video; bool clock_audio; } send_t;

static src_t sources[2] = {{"TEST (A)", "1.2.3.4:5961"}, {"TEST (B ok)", "1.2.3.4:5962"}};
static int frees = 0, inits = 0;
static char recv_name[256], send_name[256], recv_color = -1;
static int64_t last_send[12];   // xres, yres, fourcc, N, D, stride, first 4 bytes, format, timecode>0, clock_video
static uint8_t pixels[2 * 6 * 4 + 8];

bool NDIlib_initialize(void) { inits++; return true; }
void* NDIlib_find_create_v2(const find_t* f) { return f && f->show_local_sources ? (void*)1 : NULL; }
bool NDIlib_find_wait_for_sources(void* f, uint32_t ms) { return true; }
const src_t* NDIlib_find_get_current_sources(void* f, uint32_t* n) { *n = 2; return sources; }
void NDIlib_find_destroy(void* f) {}
void* NDIlib_recv_create_v3(const recv_t* r) {
    strncpy(recv_name, r->source_to_connect_to.p_ndi_name, 255);
    recv_color = (char)r->color_format;
    return (void*)2;
}
void NDIlib_recv_destroy(void* r) {}
int NDIlib_recv_capture_v2(void* r, video_t* v, void* a, void* m, uint32_t ms) {
    if (strstr(recv_name, "ERR")) return 4;
    if (strstr(recv_name, "IDLE")) return 0;
    // 6x2 pixels, stride 28 bytes (4 bytes of padding per row), RGBX for "(B ok)", RGBA otherwise
    memset(pixels, 0, sizeof pixels);
    for (int y = 0; y < 2; y++) for (int x = 0; x < 6; x++) {
        uint8_t* p = pixels + y * 28 + x * 4;
        p[0] = 10 * x; p[1] = 100 + y; p[2] = 200; p[3] = 7;
    }
    v->xres = 6; v->yres = 2; v->FourCC = strstr(recv_name, "ok") ? 0x58424752u : 0x41424752u;
    v->frame_rate_N = 30000; v->frame_rate_D = 1001; v->picture_aspect_ratio = 3.0f; v->frame_format_type = 1;
    v->timecode = 0; v->p_data = pixels; v->line_stride_in_bytes = 28; v->p_metadata = NULL; v->timestamp = 0;
    return 1;
}
void NDIlib_recv_free_video_v2(void* r, const video_t* v) { if (v->p_data == pixels) frees++; }
void* NDIlib_send_create(const send_t* s) { strncpy(send_name, s->p_ndi_name, 255); last_send[11] = s->clock_video; return (void*)3; }
void NDIlib_send_send_video_v2(void* s, const video_t* v) {
    last_send[0] = v->xres; last_send[1] = v->yres; last_send[2] = v->FourCC; last_send[3] = v->frame_rate_N;
    last_send[4] = v->frame_rate_D; last_send[5] = v->line_stride_in_bytes;
    for (int i = 0; i < 4; i++) last_send[6 + i] = v->p_data[i];
    last_send[10] = v->frame_format_type * 1000 + (v->timecode == INT64_MAX);
}
void NDIlib_send_destroy(void* s) {}
// test helpers
int fake_frees(void) { return frees; }
int fake_inits(void) { return inits; }
int fake_recv_color(void) { return recv_color; }
const char* fake_recv_name(void) { return recv_name; }
const char* fake_send_name(void) { return send_name; }
const int64_t* fake_last_send(void) { return last_send; }
