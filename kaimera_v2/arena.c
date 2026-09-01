/* fd passing over unix sockets — the deployment shape of the v2 handoff.
 * © 2026 Adonis Carcamo. Proprietary. */
#include "arena.h"
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

int kaimera_fd_send(const char *sock_path, int fd, uint64_t size) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    strncpy(a.sun_path, sock_path, sizeof(a.sun_path) - 1);
    unlink(sock_path);
    if (bind(s, (struct sockaddr *)&a, sizeof(a)) || listen(s, 1)) {
        close(s); return -1;
    }
    int c = accept(s, NULL, NULL);
    if (c < 0) { close(s); return -1; }

    struct msghdr msg = {0};
    struct iovec io = { .iov_base = &size, .iov_len = sizeof(size) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    msg.msg_iov = &io; msg.msg_iovlen = 1;
    msg.msg_control = cbuf; msg.msg_controllen = sizeof(cbuf);
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET; cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &fd, sizeof(int));
    int ok = sendmsg(c, &msg, 0) > 0 ? 0 : -1;
    close(c); close(s); unlink(sock_path);
    return ok;
}

int kaimera_fd_recv(const char *sock_path, uint64_t *size_out) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    strncpy(a.sun_path, sock_path, sizeof(a.sun_path) - 1);
    for (int i = 0; i < 200; i++) {           /* wait for the sender to bind */
        if (connect(s, (struct sockaddr *)&a, sizeof(a)) == 0) goto connected;
        usleep(50 * 1000);
    }
    close(s); return -1;
connected:;
    uint64_t size = 0;
    struct msghdr msg = {0};
    struct iovec io = { .iov_base = &size, .iov_len = sizeof(size) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    msg.msg_iov = &io; msg.msg_iovlen = 1;
    msg.msg_control = cbuf; msg.msg_controllen = sizeof(cbuf);
    if (recvmsg(s, &msg, 0) <= 0) { close(s); return -1; }
    close(s);
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    if (!cm || cm->cmsg_type != SCM_RIGHTS) return -1;
    int fd; memcpy(&fd, CMSG_DATA(cm), sizeof(int));
    if (size_out) *size_out = size;
    return fd;
}
