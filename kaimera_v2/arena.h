/* Kaimera v2 arena — exportable VRAM shared between the SYCL and Vulkan
 * children of one Kaimera engine. © 2026 Adonis Carcamo. Proprietary. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* fd passing over a unix socket (SCM_RIGHTS) */
int kaimera_fd_send(const char *sock_path, int fd, uint64_t size);
int kaimera_fd_recv(const char *sock_path, uint64_t *size_out); /* blocks; returns fd */

#ifdef __cplusplus
}
#endif
