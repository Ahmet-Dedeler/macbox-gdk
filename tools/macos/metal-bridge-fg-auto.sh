#!/bin/sh
# Prints the part of the Metal bridge (tools/macos/metal-bridge.sh) that
# serves MACBOX_FG_AUTO=1: UI handling and motion-unit calibration for frame
# interpolation from a render pass's own velocity target. metal-bridge.sh
# prints it inline where the frame-interpolation state is
# declared; it is kept apart because metal-bridge.sh is at the repository's
# file size limit. Objective-C, in a shell script for the same reason as
# metal-bridge.sh: the asset policy allows shell scripts but not C files.
cat <<'OBJC'
// `MACBOX_FG_AUTO=1` (`K_FG_SNAPSHOT`, `K_FG_PREUI`): what the snapshots of
// a render pass's own velocity target need beyond the upscaler path's.
//
// UI (`MACBOX_FG_AUTO_UI=mask|off|zero-motion`, default mask): a title that
// draws its UI into the presented image would have it warped by the
// interpolator. `mask` interpolates the pre-UI images and shows, wherever
// the current real frame's final image differs from its pre-UI image by more
// than `MACBOX_FG_AUTO_UI_EPS` (default 0.02, a 5-tap cross), the real
// frame's final pixel. `K_FG_PREUI` gives two pre-UI copies of the presented
// texture around its first render pass since it was last presented: as it
// was before that pass ("before", default: the scene, when compute or a copy
// made it and the first render pass already draws UI) and as that pass left
// it ("after": the scene, when a render pass upscales or resolves it);
// `MACBOX_FG_AUTO_UI_PRE=before|after|auto` picks one (only that copy is
// taken). `auto` takes both and falls back from "before" to "after" only when
// "before" differs from the final image over more than 60% of it while
// "after" differs over less than half that, for more than 2 s, and back when
// "before" stays below 30% for 2 s (`fg_pre_update`); every switch resets the
// interpolation history. `zero-motion` interpolates the final
// images with zero motion wherever the previous and the current final pixel
// are the same. `off` interpolates the final images as they are.
//
// Motion units (`SNAP_CALIBRATE`, when `MACBOX_FG_AUTO_MV` is unset): while
// calibrating no frame is interpolated; each present compares, on a coarse
// grid, the current image against the previous one warped by the motion read
// as pixels, UV or NDC, each either sign, and not warped at all. Frames where
// the camera moves count; after `FG_CAL_FRAMES` of them the hypothesis with the
// least error is applied, unless it is not `FG_CAL_GAIN` better than zero
// motion: then the target is rejected (frame generation stays off for it) and
// calibrated again after `FG_CAL_RETRY` snapshots, `FG_CAL_TRIES` times in all.
static int fg_ui_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("MACBOX_FG_AUTO_UI");
        m = 0;
        if (e && (!strcasecmp(e, "off") || !strcmp(e, "0") || !strcasecmp(e, "none"))) m = 1;
        else if (e && (!strcasecmp(e, "zero-motion") || !strcasecmp(e, "zero") || !strcasecmp(e, "zm"))) m = 2;
    }
    return m;
}
static const char *const fg_ui_mode_names[3] = { "mask", "off", "zero-motion" };

static float fg_ui_eps(void)
{
    static float v = -1.0f;
    if (v < 0.0f) {
        const char *e = getenv("MACBOX_FG_AUTO_UI_EPS");
        float x = e ? strtof(e, NULL) : 0.02f;
        v = (isfinite(x) && x >= 0.0f && x <= 1.0f) ? x : 0.02f;
    }
    return v;
}

// The current snapshot came from `K_FG_SNAPSHOT`, and is a calibration one.
static int fg_snap_auto;
static _Atomic int fg_snap_cal;
// The frame's pre-UI copies (`K_FG_PREUI`), under `submit_lock`: [0] after
// the presented texture's first render pass, [1] before it; the texture they
// were copied from (0: pair with any presented texture).
static id<MTLTexture> fg_preui_tex[2];
static u64 fg_preui_w[2], fg_preui_h[2], fg_preui_fmt[2], fg_preui_usage[2];
static int fg_preui_valid[2];
static uintptr_t fg_preui_src[2];
static u64 fg_preui_missing;
// What `fg_prev_color` holds: 0 a final image, 1 the "after" pre-UI image,
// 2 the "before" one.
static int fg_prev_kind;
// Which pre-UI copy the mask uses: 0 after, 1 before (`fg_pre_update`).
static _Atomic int fg_pre_use = 1;
static const char *const fg_pre_names[2] = { "after", "before" };
// Interpolated-and-masked output and the real frame's final image, per async slot.
static id<MTLTexture> fg_comp_ring[2];
static u64 fg_comp_w[2], fg_comp_h[2], fg_comp_fmt[2], fg_comp_usage[2];
static id<MTLTexture> fg_fin_ring[2];
static u64 fg_fin_w[2], fg_fin_h[2], fg_fin_fmt[2], fg_fin_usage[2];
static id<MTLTexture> fg_motion_zm;
static u64 fg_zm_w, fg_zm_h, fg_zm_fmt, fg_zm_usage;

#define FG_CAL_GW 64
#define FG_CAL_GH 36
#define FG_CAL_SLOTS 8
#define FG_CAL_FRAMES 60
#define FG_CAL_MIN_FRAMES 20
#define FG_CAL_MAX_FRAMES 900
#define FG_CAL_RETRY 1800
#define FG_CAL_TRIES 3
#define FG_CAL_GAIN 0.85
static os_unfair_lock fg_cal_lock = OS_UNFAIR_LOCK_INIT;
// 0 none yet, 1 calibrating, 2 chosen, 3 rejected.
static int fg_cal_state;
static float fg_cal_sx = 1.0f, fg_cal_sy = 1.0f;
static double fg_cal_err[7];
static u64 fg_cal_moving, fg_cal_frames, fg_cal_rejected_snaps;
static int fg_cal_tries, fg_cal_waiting_said;
static const char *const fg_cal_names[7] = { "zero", "px", "px,-", "uv", "uv,-", "ndc", "ndc,-" };
static id<MTLBuffer> fg_cal_buf;
static u64 fg_cal_seq;
static id<MTLBuffer> fg_mask_cnt;
static u64 fg_mask_seq;
// `MACBOX_FG_AUTO_UI_PRE=auto`: since when the switch condition holds (ns, 0 not).
static os_unfair_lock fg_pre_lock = OS_UNFAIR_LOCK_INIT;
static u64 fg_pre_since;

static id<MTLComputePipelineState> fg_cal_pso, fg_zm_pso;
static id<MTLFunction> fg_mask_vs, fg_mask_fs;
static int fg_auto_lib_failed;
static struct { u64 fmt; __strong id<MTLRenderPipelineState> pipe; } fg_mask_pipes[4];

static int fg_auto_lib(void)
{
    if (fg_cal_pso && fg_zm_pso && fg_mask_vs && fg_mask_fs) return 1;
    if (fg_auto_lib_failed || !device) return 0;
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgCalArgs { uint gw; uint gh; uint mw; uint mh; uint cw; uint ch; uint base; uint pad; };\n"
        @"static inline float lum(float4 c) { return dot(c.rgb, float3(0.299f, 0.587f, 0.114f)); }\n"
        @"kernel void fg_cal(texture2d<float, access::sample> cur [[texture(0)]],\n"
        @"                   texture2d<float, access::sample> prev [[texture(1)]],\n"
        @"                   texture2d<float, access::read> mv [[texture(2)]],\n"
        @"                   constant FgCalArgs &a [[buffer(0)]],\n"
        @"                   device float *out [[buffer(1)]],\n"
        @"                   uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.gw || gid.y >= a.gh) return;\n"
        @"    constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);\n"
        @"    float2 msz = float2(a.mw, a.mh);\n"
        @"    float2 mp = (float2(gid) + 0.5f) / float2(a.gw, a.gh) * msz;\n"
        @"    uint2 mpi = min(uint2(mp), uint2(a.mw - 1u, a.mh - 1u));\n"
        @"    float2 m = mv.read(mpi).xy;\n"
        @"    if (!isfinite(m.x) || !isfinite(m.y)) m = float2(0.0f);\n"
        @"    float2 c2m = float2(a.cw, a.ch) / msz;\n"
        @"    float2 cp = mp * c2m;\n"
        @"    float2 sc[3] = { float2(1.0f), msz, float2(0.5f * msz.x, -0.5f * msz.y) };\n"
        @"    float2 taps[5] = { float2(0.0f), float2(3.0f, 0.0f), float2(-3.0f, 0.0f), float2(0.0f, 3.0f), float2(0.0f, -3.0f) };\n"
        @"    float lc[5];\n"
        @"    for (int t = 0; t < 5; t++) lc[t] = lum(cur.sample(s, cp + taps[t]));\n"
        @"    uint o = a.base + (gid.y * a.gw + gid.x) * 8u;\n"
        @"    for (int k = 0; k < 7; k++) {\n"
        @"        float2 d = float2(0.0f);\n"
        @"        if (k > 0) d = ((k & 1) ? 1.0f : -1.0f) * m * sc[(k - 1) / 2] * c2m;\n"
        @"        float e = 0.0f;\n"
        @"        for (int t = 0; t < 5; t++) e += fabs(lc[t] - lum(prev.sample(s, cp + taps[t] + d)));\n"
        @"        out[o + uint(k)] = e;\n"
        @"    }\n"
        @"    out[o + 7u] = (fabs(m.x) > 1e-6f || fabs(m.y) > 1e-6f) ? 1.0f : 0.0f;\n"
        @"}\n"
        @"struct FgZmArgs { uint mw; uint mh; uint cw; uint ch; float eps; uint pad0; uint pad1; uint pad2; };\n"
        @"kernel void fg_zero_static(texture2d<float, access::read> prev [[texture(0)]],\n"
        @"                           texture2d<float, access::read> cur [[texture(1)]],\n"
        @"                           texture2d<float, access::read> mv [[texture(2)]],\n"
        @"                           texture2d<float, access::write> out [[texture(3)]],\n"
        @"                           constant FgZmArgs &a [[buffer(0)]],\n"
        @"                           uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.mw || gid.y >= a.mh) return;\n"
        @"    float2 c2m = float2(a.cw, a.ch) / float2(a.mw, a.mh);\n"
        @"    uint2 cp = min(uint2((float2(gid) + 0.5f) * c2m), uint2(a.cw - 1u, a.ch - 1u));\n"
        @"    float3 d = fabs(prev.read(cp).rgb - cur.read(cp).rgb);\n"
        @"    float4 m = mv.read(gid);\n"
        @"    if (max(d.r, max(d.g, d.b)) <= a.eps) m.xy = float2(0.0f);\n"
        @"    out.write(m, gid);\n"
        @"}\n"
        @"struct FgMaskArgs { float eps; uint slot; uint has_alt; uint pad; };\n"
        @"vertex float4 fg_mask_vertex(uint vid [[vertex_id]]) {\n"
        @"    float2 p = float2((vid << 1) & 2, vid & 2);\n"
        @"    return float4(p * 2.0f - 1.0f, 0.0f, 1.0f);\n"
        @"}\n"
        @"fragment float4 fg_mask_fragment(float4 pos [[position]],\n"
        @"                                 texture2d<float, access::read> interp [[texture(0)]],\n"
        @"                                 texture2d<float, access::read> fin [[texture(1)]],\n"
        @"                                 texture2d<float, access::read> pre [[texture(2)]],\n"
        @"                                 texture2d<float, access::read> alt [[texture(3)]],\n"
        @"                                 constant FgMaskArgs &a [[buffer(0)]],\n"
        @"                                 device atomic_uint *cnt [[buffer(1)]])\n"
        @"{\n"
        @"    uint2 p = uint2(pos.xy);\n"
        @"    int2 hi = int2(fin.get_width() - 1u, fin.get_height() - 1u);\n"
        @"    int2 taps[5] = { int2(0, 0), int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };\n"
        @"    bool ui = false;\n"
        @"    for (int t = 0; t < 5 && !ui; t++) {\n"
        @"        uint2 q = uint2(clamp(int2(p) + taps[t], int2(0), hi));\n"
        @"        float3 d = fabs(fin.read(q).rgb - pre.read(q).rgb);\n"
        @"        ui = max(d.r, max(d.g, d.b)) > a.eps;\n"
        @"    }\n"
        @"    if (((p.x | p.y) & 3u) == 0u) {\n"
        @"        if (ui) atomic_fetch_add_explicit(&cnt[a.slot * 2u], 1u, memory_order_relaxed);\n"
        @"        if (a.has_alt != 0u) {\n"
        @"            bool ui2 = false;\n"
        @"            for (int t = 0; t < 5 && !ui2; t++) {\n"
        @"                uint2 q = uint2(clamp(int2(p) + taps[t], int2(0), hi));\n"
        @"                float3 d = fabs(fin.read(q).rgb - alt.read(q).rgb);\n"
        @"                ui2 = max(d.r, max(d.g, d.b)) > a.eps;\n"
        @"            }\n"
        @"            if (ui2) atomic_fetch_add_explicit(&cnt[a.slot * 2u + 1u], 1u, memory_order_relaxed);\n"
        @"        }\n"
        @"    }\n"
        @"    return ui ? fin.read(p) : interp.read(p);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> cal = lib ? [lib newFunctionWithName:@"fg_cal"] : nil;
    id<MTLFunction> zm = lib ? [lib newFunctionWithName:@"fg_zero_static"] : nil;
    fg_cal_pso = cal ? [device newComputePipelineStateWithFunction:cal error:&err] : nil;
    fg_zm_pso = zm ? [device newComputePipelineStateWithFunction:zm error:&err] : nil;
    fg_mask_vs = lib ? [lib newFunctionWithName:@"fg_mask_vertex"] : nil;
    fg_mask_fs = lib ? [lib newFunctionWithName:@"fg_mask_fragment"] : nil;
    fg_cal_buf = [device newBufferWithLength:sizeof(float) * 8 * FG_CAL_GW * FG_CAL_GH * FG_CAL_SLOTS
                                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    fg_mask_cnt = [device newBufferWithLength:sizeof(uint32_t) * 128
                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!fg_cal_pso || !fg_zm_pso || !fg_mask_vs || !fg_mask_fs || !fg_cal_buf || !fg_mask_cnt) {
        fg_auto_lib_failed = 1;
        fprintf(stderr, "macbox_metal: fg auto: helper shaders failed: %s\n", err.localizedDescription.UTF8String ?: "?");
        return 0;
    }
    make_resident(fg_cal_buf);
    make_resident(fg_mask_cnt);
    return 1;
}

static id<MTLRenderPipelineState> fg_mask_pipe(MTLPixelFormat f)
{
    if (!fg_auto_lib()) return nil;
    for (int i = 0; i < 4; i++)
        if (fg_mask_pipes[i].pipe && fg_mask_pipes[i].fmt == (u64)f) return fg_mask_pipes[i].pipe;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fg_mask_vs;
    d.fragmentFunction = fg_mask_fs;
    d.colorAttachments[0].pixelFormat = f;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) {
        static int said;
        if (!said++) fprintf(stderr, "macbox_metal: fg auto: ui mask pipeline failed for format %lu: %s\n",
                             (unsigned long)f, e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    static int next;
    fg_mask_pipes[next].fmt = (u64)f;
    fg_mask_pipes[next].pipe = p;
    next = (next + 1) & 3;
    return p;
}

static void fg_cal_clear_locked(void)
{
    for (int k = 0; k < 7; k++) fg_cal_err[k] = 0.0;
    fg_cal_moving = 0;
    fg_cal_frames = 0;
    fg_cal_waiting_said = 0;
}

// A calibrating `K_FG_SNAPSHOT`: the state for this snapshot (`reset`: the
// first of a newly locked target) and, once chosen, the motion scale.
static int fg_cal_snapshot(int reset, float *sx, float *sy)
{
    os_unfair_lock_lock(&fg_cal_lock);
    if (reset || fg_cal_state == 0) {
        fg_cal_state = 1;
        fg_cal_tries = 1;
        fg_cal_clear_locked();
    }
    if (fg_cal_state == 3 && ++fg_cal_rejected_snaps >= FG_CAL_RETRY && fg_cal_tries < FG_CAL_TRIES) {
        fg_cal_state = 1;
        fg_cal_tries++;
        fg_cal_clear_locked();
        fprintf(stderr, "macbox_metal: fg auto: mv calib again (try %d of %d)\n", fg_cal_tries, FG_CAL_TRIES);
    }
    int st = fg_cal_state;
    *sx = st == 2 ? fg_cal_sx : 1.0f;
    *sy = st == 2 ? fg_cal_sy : 1.0f;
    os_unfair_lock_unlock(&fg_cal_lock);
    return st;
}

// One calibration frame's grid (`fg_cal`), on its command buffer's completion.
static void fg_cal_result(const float *v, NSUInteger mw, NSUInteger mh)
{
    const NSUInteger points = FG_CAL_GW * FG_CAL_GH;
    double e[7] = { 0 };
    NSUInteger moving = 0;
    for (NSUInteger i = 0; i < points; i++) {
        for (int k = 0; k < 7; k++) e[k] += (double)v[i * 8 + (NSUInteger)k];
        if (v[i * 8 + 7] > 0.5f) moving++;
    }
    for (int k = 0; k < 7; k++) e[k] /= (double)points;
    os_unfair_lock_lock(&fg_cal_lock);
    if (fg_cal_state != 1) {
        os_unfair_lock_unlock(&fg_cal_lock);
        return;
    }
    fg_cal_frames++;
    // The camera moved: motion in at least 5% of the grid, and the images differ.
    if (moving * 20 >= points && isfinite(e[0]) && e[0] >= 0.01) {
        fg_cal_moving++;
        for (int k = 0; k < 7; k++) fg_cal_err[k] += e[k];
    }
    int decide = fg_cal_moving >= FG_CAL_FRAMES
        || (fg_cal_frames >= FG_CAL_MAX_FRAMES && fg_cal_moving >= FG_CAL_MIN_FRAMES);
    if (!decide) {
        if (fg_cal_frames >= FG_CAL_MAX_FRAMES && !fg_cal_waiting_said) {
            fg_cal_waiting_said = 1;
            fprintf(stderr, "macbox_metal: fg auto: mv calib waiting for camera motion (%llu of %d moving frames after %llu)\n",
                    (unsigned long long)fg_cal_moving, FG_CAL_FRAMES, (unsigned long long)fg_cal_frames);
        }
        os_unfair_lock_unlock(&fg_cal_lock);
        return;
    }
    int best = 1;
    for (int k = 2; k < 7; k++)
        if (fg_cal_err[k] < fg_cal_err[best]) best = k;
    double n = (double)fg_cal_moving;
    char errs[256];
    int at = 0;
    for (int k = 0; k < 7 && at < (int)sizeof(errs); k++)
        at += snprintf(errs + at, sizeof(errs) - (size_t)at, "%s%s=%.4f", k ? " " : "", fg_cal_names[k], fg_cal_err[k] / n);
    double gain = fg_cal_err[0] > 0.0 ? 1.0 - fg_cal_err[best] / fg_cal_err[0] : 0.0;
    float sign = (best & 1) ? 1.0f : -1.0f;
    float sx = 1.0f, sy = 1.0f;
    switch ((best - 1) / 2) {
    case 1: sx = (float)mw; sy = (float)mh; break;
    case 2: sx = 0.5f * (float)mw; sy = -0.5f * (float)mh; break;
    default: break;
    }
    if (fg_cal_err[best] <= FG_CAL_GAIN * fg_cal_err[0]) {
        fg_cal_state = 2;
        fg_cal_sx = sign * sx;
        fg_cal_sy = sign * sy;
        fprintf(stderr, "macbox_metal: fg auto: mv calib err %s (%llu moving of %llu frames) -> %s scale=%.1f,%.1f (%.0f%% below zero motion)\n",
                errs, (unsigned long long)fg_cal_moving, (unsigned long long)fg_cal_frames, fg_cal_names[best],
                fg_cal_sx, fg_cal_sy, gain * 100.0);
    } else {
        fg_cal_state = 3;
        fg_cal_rejected_snaps = 0;
        fprintf(stderr, "macbox_metal: fg auto: mv calib err %s (%llu moving of %llu frames) -> %s\n",
                errs, (unsigned long long)fg_cal_moving, (unsigned long long)fg_cal_frames, fg_cal_names[best]);
        fprintf(stderr, "macbox_metal: fg auto: rejected: the best motion reading (%s) is only %.0f%% below zero motion "
                "(needs %.0f%%); frame generation stays off for this target%s\n",
                fg_cal_names[best], gain * 100.0, (1.0 - FG_CAL_GAIN) * 100.0,
                fg_cal_tries < FG_CAL_TRIES ? ", calibrating again later" : "");
    }
    os_unfair_lock_unlock(&fg_cal_lock);
}

// Encodes one calibration frame: `cur` against `prev` warped by `mv`.
static void fg_cal_encode(id<MTLCommandBuffer> cb, id<MTLTexture> cur, id<MTLTexture> prev, id<MTLTexture> mv)
{
    if (!cur || !prev || !mv || !fg_auto_lib()) return;
    if ((cur.usage & MTLTextureUsageShaderRead) == 0 || (prev.usage & MTLTextureUsageShaderRead) == 0) return;
    NSUInteger slot = (NSUInteger)(fg_cal_seq++ % FG_CAL_SLOTS);
    uint32_t base = (uint32_t)(slot * 8 * FG_CAL_GW * FG_CAL_GH);
    uint32_t args[8] = { FG_CAL_GW, FG_CAL_GH, (uint32_t)mv.width, (uint32_t)mv.height,
                         (uint32_t)cur.width, (uint32_t)cur.height, base, 0 };
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    // Cross-CB ordering is handled by `queue_order_event` on the present CB.
    [c setComputePipelineState:fg_cal_pso];
    [c setTexture:cur atIndex:0];
    [c setTexture:prev atIndex:1];
    [c setTexture:mv atIndex:2];
    [c setBytes:args length:sizeof(args) atIndex:0];
    [c setBuffer:fg_cal_buf offset:0 atIndex:1];
    [c dispatchThreadgroups:MTLSizeMake((FG_CAL_GW + 7) / 8, (FG_CAL_GH + 7) / 8, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [c updateFence:fence];
    [c endEncoding];
    id<MTLBuffer> buf = fg_cal_buf;
    NSUInteger mw = mv.width, mh = mv.height;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusCompleted)
            fg_cal_result((const float *)buf.contents + base, mw, mh);
    }];
}

// `MACBOX_FG_AUTO_UI=zero-motion`: `mv` with zero motion where `prev` and
// `cur` agree, into `out`.
static int fg_zm_encode(id<MTLCommandBuffer> cb, id<MTLTexture> prev, id<MTLTexture> cur, id<MTLTexture> mv, id<MTLTexture> out)
{
    if (!prev || !cur || !mv || !out || !fg_auto_lib()) return 0;
    struct { uint32_t mw, mh, cw, ch; float eps; uint32_t pad[3]; } args = {
        (uint32_t)mv.width, (uint32_t)mv.height, (uint32_t)cur.width, (uint32_t)cur.height, 1.0f / 512.0f, { 0, 0, 0 }
    };
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c waitForFence:fence];
    [c setComputePipelineState:fg_zm_pso];
    [c setTexture:prev atIndex:0];
    [c setTexture:cur atIndex:1];
    [c setTexture:mv atIndex:2];
    [c setTexture:out atIndex:3];
    [c setBytes:&args length:sizeof(args) atIndex:0];
    [c dispatchThreadgroups:MTLSizeMake((mv.width + 15) / 16, (mv.height + 15) / 16, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [c updateFence:fence];
    [c endEncoding];
    return 1;
}

// `MACBOX_FG_AUTO_UI_PRE`: 0 after, 1 before (default), -1 auto.
static int fg_pre_forced(void)
{
    static int m = -2;
    if (m == -2) {
        const char *e = getenv("MACBOX_FG_AUTO_UI_PRE");
        m = 1;
        if (e && !strcasecmp(e, "after")) m = 0;
        else if (e && !strcasecmp(e, "auto")) m = -1;
    }
    return m;
}

// The pre-UI copy to interpolate for presented texture `src`: 0 none, 1 the
// "after" copy, 2 the "before" one; `*alt` the other copy's index (or -1),
// measured alongside. A copy pairs with `src` only if it was taken from it.
static int fg_preui_pick(id<MTLTexture> src, int *alt)
{
    *alt = -1;
    if (!src) return 0;
    int ok[2];
    for (int i = 0; i < 2; i++)
        ok[i] = fg_preui_valid[i] && fg_preui_tex[i] && fg_preui_w[i] == (u64)src.width
            && fg_preui_h[i] == (u64)src.height && fg_preui_fmt[i] == (u64)src.pixelFormat
            && (fg_preui_src[i] == 0 || fg_preui_src[i] == (uintptr_t)(__bridge void *)src);
    int forced = fg_pre_forced();
    int want = forced >= 0 ? forced : atomic_load_explicit(&fg_pre_use, memory_order_relaxed);
    int use = ok[want] ? want : (ok[1 - want] ? 1 - want : -1);
    if (use < 0) return 0;
    if (ok[1 - use]) *alt = 1 - use;
    return use + 1;
}

static void fg_preui_clear(void)
{
    fg_preui_valid[0] = 0;
    fg_preui_valid[1] = 0;
}

// `MACBOX_FG_AUTO_UI_PRE=auto`: a measured mask, the share of blocks that
// differ from copy `kind` (0 after, 1 before), `used`, and from the other,
// `other` (< 0: not measured). Leaves "before" only when it is clearly
// broken (over 60%, "after" under half of it) for over 2 s, and comes back
// when "before" stays under 30% for 2 s: each switch resets the
// interpolation history, and "before" covers menus and loading screens.
static void fg_pre_update(int kind, double used, double other)
{
    if (fg_pre_forced() >= 0) return;
    double c[2];
    c[kind] = used;
    c[1 - kind] = other;
    if (c[0] < 0.0 || c[1] < 0.0) return;
    u64 now = now_ns();
    os_unfair_lock_lock(&fg_pre_lock);
    int cur = atomic_load_explicit(&fg_pre_use, memory_order_relaxed), next = cur;
    int cond = cur == 1 ? (c[1] > 0.60 && c[0] < 0.5 * c[1]) : (c[1] < 0.30);
    if (!cond) fg_pre_since = 0;
    else if (!fg_pre_since) fg_pre_since = now;
    else if (now - fg_pre_since > 2000000000ull) {
        next = 1 - cur;
        fg_pre_since = 0;
    }
    if (next != cur) atomic_store_explicit(&fg_pre_use, next, memory_order_relaxed);
    os_unfair_lock_unlock(&fg_pre_lock);
    if (next != cur) {
        static _Atomic int said;
        if (atomic_fetch_add(&said, 1) < 32)
            fprintf(stderr, "macbox_metal: fg auto: ui mask now uses the copy %s the first pass (after=%.1f%% before=%.1f%% for over 2 s)\n",
                    fg_pre_names[next], c[0] * 100.0, c[1] * 100.0);
    }
}

// `MACBOX_FG_AUTO_UI=mask`: `out` = `fin` where it differs from `pre` (the
// real frame's UI), else `interp`; `pre` is pre-UI copy `kind` (1 after, 2
// before), `alt` (or nil) the other one, measured too. Logs the UI's share
// now and then.
static int fg_mask_encode(id<MTLCommandBuffer> cb, id<MTLTexture> interp, id<MTLTexture> fin, id<MTLTexture> pre,
                          id<MTLTexture> alt, int kind, id<MTLTexture> out)
{
    if (!interp || !fin || !pre || !out || fin.width != pre.width || fin.height != pre.height
        || out.width != fin.width || out.height != fin.height || kind < 1 || kind > 2)
        return 0;
    if (alt && (alt.width != fin.width || alt.height != fin.height)) alt = nil;
    id<MTLRenderPipelineState> pipe = fg_mask_pipe(out.pixelFormat);
    if (!pipe) return 0;
    u64 seq = ++fg_mask_seq;
    uint32_t slot = (uint32_t)(seq & 63u);
    ((uint32_t *)fg_mask_cnt.contents)[slot * 2u] = 0;
    ((uint32_t *)fg_mask_cnt.contents)[slot * 2u + 1u] = 0;
    struct { float eps; uint32_t slot, has_alt, pad; } args = { fg_ui_eps(), slot, alt ? 1u : 0u, 0u };
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = out;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
    [r waitForFence:fence beforeStages:MTLRenderStageFragment];
    [r setRenderPipelineState:pipe];
    [r setFragmentTexture:interp atIndex:0];
    [r setFragmentTexture:fin atIndex:1];
    [r setFragmentTexture:pre atIndex:2];
    [r setFragmentTexture:alt ? alt : pre atIndex:3];
    [r setFragmentBytes:&args length:sizeof(args) atIndex:0];
    [r setFragmentBuffer:fg_mask_cnt offset:0 atIndex:1];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [r updateFence:fence afterStages:MTLRenderStageFragment];
    [r endEncoding];
    id<MTLBuffer> cnt = fg_mask_cnt;
    double samples = (double)((out.width + 3) / 4) * (double)((out.height + 3) / 4);
    float eps = fg_ui_eps();
    u64 missing = fg_preui_missing;
    int say = seq == 1 || seq % 600 == 0, has_alt = alt != nil, k = kind - 1;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        const uint32_t *n = (const uint32_t *)cnt.contents;
        double used = (double)n[slot * 2u] / samples;
        double other = has_alt ? (double)n[slot * 2u + 1u] / samples : -1.0;
        fg_pre_update(k, used, other);
        static _Atomic int lines;
        if (!say || atomic_fetch_add(&lines, 1) >= 64) return;
        char o[48] = "not copied";
        if (has_alt) snprintf(o, sizeof(o), "%.1f%%", other * 100.0);
        fprintf(stderr, "macbox_metal: fg auto: ui mask coverage %.1f%% with the copy %s the first pass (%s: %s; eps=%.3f, masked frame %llu, %llu frames without a pre-UI image)\n",
                used * 100.0, fg_pre_names[k], fg_pre_names[1 - k], o, eps, (unsigned long long)seq, (unsigned long long)missing);
    }];
    return 1;
}
OBJC
