/* Kaimera v2 arena — fd+meta passing over unix sockets (SCM_RIGHTS).
 * Header-only so both backends can include it. (c) 2026 Adonis Carcamo. */
#pragma once
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static inline int kaimera_arena_send(const char *sock_path, int fd,
                                     const void *meta, size_t meta_len) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un a; memset(&a, 0, sizeof(a)); a.sun_family = AF_UNIX;
    strncpy(a.sun_path, sock_path, sizeof(a.sun_path) - 1);
    unlink(sock_path);
    if (bind(s, (struct sockaddr *)&a, sizeof(a)) || listen(s, 1)) { close(s); return -1; }
    int c = accept(s, NULL, NULL);
    if (c < 0) { close(s); return -1; }
    uint64_t len = meta_len;
    struct msghdr msg; memset(&msg, 0, sizeof(msg));
    struct iovec io = { &len, sizeof(len) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    msg.msg_iov = &io; msg.msg_iovlen = 1;
    msg.msg_control = cbuf; msg.msg_controllen = sizeof(cbuf);
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET; cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &fd, sizeof(int));
    int ok = sendmsg(c, &msg, 0) > 0 ? 0 : -1;
    if (!ok && meta_len) ok = write(c, meta, meta_len) == (ssize_t)meta_len ? 0 : -1;
    char ack = 0; if (!ok) { if (read(c, &ack, 1) != 1) ok = -1; }  /* lifetime ack */
    close(c); close(s); unlink(sock_path);
    return ok;
}

static inline int kaimera_arena_recv(const char *sock_path, void *meta,
                                     size_t meta_cap, size_t *meta_len,
                                     int *ack_fd_out) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un a; memset(&a, 0, sizeof(a)); a.sun_family = AF_UNIX;
    strncpy(a.sun_path, sock_path, sizeof(a.sun_path) - 1);
    int connected = 0;
    for (int i = 0; i < 400; i++) {
        if (connect(s, (struct sockaddr *)&a, sizeof(a)) == 0) { connected = 1; break; }
        usleep(25 * 1000);
    }
    if (!connected) { close(s); return -1; }
    uint64_t len = 0;
    struct msghdr msg; memset(&msg, 0, sizeof(msg));
    struct iovec io = { &len, sizeof(len) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    msg.msg_iov = &io; msg.msg_iovlen = 1;
    msg.msg_control = cbuf; msg.msg_controllen = sizeof(cbuf);
    if (recvmsg(s, &msg, 0) <= 0) { close(s); return -1; }
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    if (!cm || cm->cmsg_type != SCM_RIGHTS) { close(s); return -1; }
    int fd; memcpy(&fd, CMSG_DATA(cm), sizeof(int));
    if (len > meta_cap) { close(s); return -1; }
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(s, (char *)meta + got, len - got);
        if (r <= 0) break;
        got += r;
    }
    if (meta_len) *meta_len = got;
    if (ack_fd_out) *ack_fd_out = s;   /* caller acks after the copy, then closes */
    return fd;
}
