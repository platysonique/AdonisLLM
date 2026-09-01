/* Two-process arena test — the REAL deployment shape:
 *   ./test_two_process writer   (L0: alloc+fill+export, send fd via socket)
 *   ./test_two_process reader   (VK: recv fd, import SAME VRAM, verify)
 * © 2026 Adonis Carcamo. Proprietary. */
#include "arena.h"
#include <level_zero/ze_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define SOCK "/tmp/kaimera_v2_test.sock"
#define CHECK_ZE(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { \
    fprintf(stderr, "ZE FAIL %s -> 0x%x\n", #x, r_); exit(2); } } while (0)
#define CHECK_VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "VK FAIL %s -> %d\n", #x, r_); exit(3); } } while (0)
enum { N = 64 * 1024 * 1024 };

static void fill(unsigned char *p) {
    for (size_t i = 0; i < N; i++) p[i] = (unsigned char)(i * 2654435761u >> 13);
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int run_writer(void) {
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t n = 1; ze_driver_handle_t drv; CHECK_ZE(zeDriverGet(&n, &drv));
    uint32_t nd = 1; ze_device_handle_t dev; CHECK_ZE(zeDeviceGet(drv, &nd, &dev));
    ze_context_desc_t cd = { ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx; CHECK_ZE(zeContextCreate(drv, &cd, &ctx));
    ze_external_memory_export_desc_t ex = {
        .stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC,
        .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF };
    ze_device_mem_alloc_desc_t mad = {
        .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, .pNext = &ex };
    void *buf; CHECK_ZE(zeMemAllocDevice(ctx, &mad, N, 4096, dev, &buf));
    unsigned char *pat = malloc(N); fill(pat);
    ze_command_queue_desc_t qd = { .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                   .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS };
    ze_command_list_handle_t cl;
    CHECK_ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    CHECK_ZE(zeCommandListAppendMemoryCopy(cl, buf, pat, N, NULL, 0, NULL));
    ze_external_memory_export_fd_t ef = {
        .stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD,
        .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF };
    ze_memory_allocation_properties_t map = {
        .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, .pNext = &ef };
    CHECK_ZE(zeMemGetAllocProperties(ctx, buf, &map, &dev));
    printf("[writer] VRAM filled, exporting fd=%d over %s\n", ef.fd, SOCK);
    if (kaimera_fd_send(SOCK, ef.fd, N)) { fprintf(stderr, "fd send failed\n"); return 1; }
    printf("[writer] fd delivered; holding allocation 10s for reader\n");
    sleep(10);                       /* keep allocation alive across the read */
    return 0;
}

static int run_reader(void) {
    uint64_t size = 0;
    double t0 = now_ms();
    int fd = kaimera_fd_recv(SOCK, &size);
    if (fd < 0) { fprintf(stderr, "fd recv failed\n"); return 1; }
    double t_ipc = now_ms() - t0;
    printf("[reader] got fd=%d size=%luMB via SCM_RIGHTS in %.2f ms\n",
           fd, size >> 20, t_ipc);

    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "kaimera-v2-reader", .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                 .pApplicationInfo = &ai };
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, NULL);
    VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
    VkPhysicalDevice pd = pds[0];
    for (uint32_t i = 0; i < np; i++) {
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.vendorID == 0x8086 &&
            pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pd = pds[i];
    }
    const char *dext[] = { "VK_KHR_external_memory", "VK_KHR_external_memory_fd",
                           "VK_EXT_external_memory_dma_buf" };
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3, .ppEnabledExtensionNames = dext };
    VkDevice dev; CHECK_VK(vkCreateDevice(pd, &dci, NULL, &dev));

    PFN_vkGetMemoryFdPropertiesKHR gfp = (PFN_vkGetMemoryFdPropertiesKHR)
        vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
    VkMemoryFdPropertiesKHR fdp = { VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    CHECK_VK(gfp(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
    VkExternalMemoryBufferCreateInfo em = {
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &em,
        .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
    VkBuffer eb; CHECK_VK(vkCreateBuffer(dev, &bci, NULL, &eb));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, eb, &mr);
    uint32_t bits = mr.memoryTypeBits & fdp.memoryTypeBits;
    if (!bits) bits = mr.memoryTypeBits;
    uint32_t mti = 0; while (!((bits >> mti) & 1)) mti++;
    VkImportMemoryFdInfoKHR im = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = fd };
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &im, .allocationSize = mr.size, .memoryTypeIndex = mti };
    VkDeviceMemory em2;
    double t1 = now_ms();
    CHECK_VK(vkAllocateMemory(dev, &mai, NULL, &em2));
    CHECK_VK(vkBindBufferMemory(dev, eb, em2, 0));
    double t_import = now_ms() - t1;

    /* staging read-back + verify */
    VkBufferCreateInfo sci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
    VkBuffer sb; CHECK_VK(vkCreateBuffer(dev, &sci, NULL, &sb));
    VkMemoryRequirements sr; vkGetBufferMemoryRequirements(dev, sb, &sr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t smti = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((sr.memoryTypeBits >> i & 1) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            { smti = i; break; }
    VkMemoryAllocateInfo smai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = sr.size, .memoryTypeIndex = smti };
    VkDeviceMemory sm; CHECK_VK(vkAllocateMemory(dev, &smai, NULL, &sm));
    CHECK_VK(vkBindBufferMemory(dev, sb, sm, 0));
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VkCommandPool pool; CHECK_VK(vkCreateCommandPool(dev, &cpi, NULL, &pool));
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .commandBufferCount = 1 };
    VkCommandBuffer cb; CHECK_VK(vkAllocateCommandBuffers(dev, &cbi, &cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK_VK(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy cp = { .size = size };
    vkCmdCopyBuffer(cb, eb, sb, 1, &cp);
    CHECK_VK(vkEndCommandBuffer(cb));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cb };
    CHECK_VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    CHECK_VK(vkQueueWaitIdle(q));
    void *mapd; CHECK_VK(vkMapMemory(dev, sm, 0, size, 0, &mapd));
    unsigned char *pat = malloc(size); fill(pat);
    int ok = memcmp(mapd, pat, size) == 0;
    printf("[reader] import=%.3f ms, verify: %s\n", t_import,
           ok ? "BYTES MATCH ACROSS PROCESSES — two-process zero-copy PROVEN"
              : "MISMATCH");
    return ok ? 0 : 4;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "writer") == 0) return run_writer();
    if (argc > 1 && strcmp(argv[1], "reader") == 0) return run_reader();
    fprintf(stderr, "usage: %s writer|reader\n", argv[0]);
    return 1;
}
