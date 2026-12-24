/*
 * ps3recomp - D3D12 RSX Backend
 *
 * Translates RSX GPU commands to Direct3D 12 rendering.
 * Implements the rsx_backend callback interface.
 *
 * Architecture:
 *   rsx_commands.c (state tracking) → rsx_backend callbacks → this file
 *                                                               ↓
 *                                                         D3D12 device
 *                                                         swap chain
 *                                                         command lists
 *                                                         pipeline states
 *
 * Current scope (Phase 1):
 *   - Device/swap chain creation
 *   - Clear to RSX clear color
 *   - Present with vsync
 *   - Basic triangle rendering (vertex position + color)
 *
 * Future phases:
 *   - Texture upload and sampling
 *   - RSX vertex/fragment program → HLSL translation
 *   - Framebuffer resolve and display buffer management
 *   - Depth/stencil buffer creation
 */

#ifndef PS3RECOMP_RSX_D3D12_BACKEND_H
#define PS3RECOMP_RSX_D3D12_BACKEND_H

#include "rsx_commands.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize the D3D12 backend.
 * Creates a Win32 window, D3D12 device, swap chain, and registers
 * as the active rsx_backend.
 * Returns 0 on success, -1 on failure. */
int rsx_d3d12_backend_init(u32 width, u32 height, const char* title);

/* Set the RSX IO range whose rendered pixels the guest reads through main
 * memory. Configure before starting the render thread. Zero bytes disables it. */
void rsx_d3d12_backend_set_main_rt_readback_range(u32 io_offset, u32 bytes);

/* Optional additional range that must be visible at texture label release. */
void rsx_d3d12_backend_set_main_rt_sync_range(u32 io_offset, u32 bytes);

/* Mark a texture-read semaphore label offset as belonging to Edge geometry
 * ring-buffer releases so it does not trigger synchronous MAIN-RAM RT syncs. */
void rsx_d3d12_backend_ignore_main_rt_sync_label(u32 sem_offset);

/* Scale the X component of one fragment constant for a specific BC1 material.
 * The signature is the first two blocks of a 512x512 diffuse texture on unit 1. */
void rsx_d3d12_backend_set_material_gain(u32 shader_hash, const u8 signature[16],
                                       u32 constant, float gain);

/* Shut down the D3D12 backend and release all resources. */
void rsx_d3d12_backend_shutdown(void);

/* Process Win32 messages. Returns 0 normally, -1 if window closed. */
int rsx_d3d12_backend_pump_messages(void);

/* Force a present (useful for debugging). */
void rsx_d3d12_backend_present(void);

#ifdef __cplusplus
}
#endif
#endif
