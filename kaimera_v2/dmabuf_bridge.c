/* KAIMERA v2 PRIMITIVE — cross-API zero-copy VRAM sharing on one Arc GPU.
 *
 * Proves (or honestly refutes) the load-bearing mechanism of the v2 ladder:
 *   1. Allocate device memory via Level-Zero with dma-buf export
 *   2. Fill it with a pattern through an L0 immediate command list (SYCL side)
 *   3. Export the dma-buf fd
 *   4. Import the SAME VRAM into Vulkan (VK_EXT_external_memory_dma_buf)
 *   5. Read it back through Vulkan and byte-verify
 *   6. Time the cross-API path vs a tmpfs file round-trip (the v0 handoff)
 *
 * © 2026 Adonis Carcamo. Proprietary. Part of the AdonisLLM Kaimera estate.
 */
#include <fcntl.h>
#include <level_zero/ze_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK_ZE(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { \
    fprintf(stderr, "ZE FAIL %s -> 0x%x\n", #x, r_); exit(2); } } while (0)
#define CHECK_VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "VK FAIL %s -> %d\n", #x, r_); exit(3); } } while (0)

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

enum { N = 64 * 1024 * 1024 };   /* 64MB — KV-slot scale */

int main(void) {
    /* ---------------- Level-Zero side (the "SYCL child") ---------------- */
    CHECK_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv;
    CHECK_ZE(zeDriverGet(&nd, &drv));
    uint32_t ndev = 1; ze_device_handle_t dev;
    CHECK_ZE(zeDeviceGet(drv, &ndev, &dev));
    ze_device_properties_t dp = { ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
    CHECK_ZE(zeDeviceGetProperties(dev, &dp));
    printf("L0 device : %s\n", dp.name);

    ze_context_desc_t cd = { ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx;
    CHECK_ZE(zeContextCreate(drv, &cd, &ctx));

    /* exportable device allocation */
    ze_external_memory_export_desc_t exp_desc = {
        .stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC,
        .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
    };
    ze_device_mem_alloc_desc_t mad = {
        .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        .pNext = &exp_desc,
    };
    void *gpu_buf;
    CHECK_ZE(zeMemAllocDevice(ctx, &mad, N, 4096, dev, &gpu_buf));

    /* pattern, written through an IMMEDIATE command list (one submit) */
    unsigned char *pattern = malloc(N);
    for (size_t i = 0; i < N; i++) pattern[i] = (unsigned char)(i * 2654435761u >> 13);
    ze_command_queue_desc_t qd = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
    };
    ze_command_list_handle_t cl;
    CHECK_ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    double t0 = now_ms();
    CHECK_ZE(zeCommandListAppendMemoryCopy(cl, gpu_buf, pattern, N, NULL, 0, NULL));
    double t_upload = now_ms() - t0;
    printf("L0 write  : %zuMB pattern to VRAM in %.2f ms\n", (size_t)N >> 20, t_upload);

    /* export the dma-buf fd */
    ze_external_memory_export_fd_t exp_fd = {
        .stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD,
        .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
    };
    ze_memory_allocation_properties_t map = {
        .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
        .pNext = &exp_fd,
    };
    CHECK_ZE(zeMemGetAllocProperties(ctx, gpu_buf, &map, &dev));
    int fd = exp_fd.fd;
    printf("L0 export : dma-buf fd=%d\n", fd);

    /* ---------------- Vulkan side (the "decode child") ---------------- */
    const char *iext[] = { "VK_KHR_external_memory_capabilities",
                           "VK_KHR_get_physical_device_properties2" };
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pApplicationName = "kaimera-v2-bridge",
                             .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                 .pApplicationInfo = &ai,
                                 .enabledExtensionCount = 2,
                                 .ppEnabledExtensionNames = iext };
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, NULL);
    VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
    VkPhysicalDevice pd = pds[0];
    for (uint32_t i = 0; i < np; i++) {           /* pick the Arc (discrete Intel) */
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.vendorID == 0x8086 &&
            pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pd = pds[i];
    }
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    printf("VK device : %s\n", pp.deviceName);

    const char *dext[] = { "VK_KHR_external_memory",
                           "VK_KHR_external_memory_fd",
                           "VK_EXT_external_memory_dma_buf" };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = 0, .queueCount = 1,
                                    .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .enabledExtensionCount = 3,
                               .ppEnabledExtensionNames = dext };
    VkDevice vdev; CHECK_VK(vkCreateDevice(pd, &dci, NULL, &vdev));

    /* import fd properties -> memory type */
    PFN_vkGetMemoryFdPropertiesKHR pGetFdProps =
        (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(vdev, "vkGetMemoryFdPropertiesKHR");
    VkMemoryFdPropertiesKHR fdp = { VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    CHECK_VK(pGetFdProps(vdev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));

    VkExternalMemoryBufferCreateInfo embi = {
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &embi,
                               .size = N,
                               .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
    VkBuffer ext_buf; CHECK_VK(vkCreateBuffer(vdev, &bci, NULL, &ext_buf));
    VkMemoryRequirements mreq; vkGetBufferMemoryRequirements(vdev, ext_buf, &mreq);
    uint32_t bits = mreq.memoryTypeBits & fdp.memoryTypeBits;
    if (!bits) bits = mreq.memoryTypeBits;
    uint32_t mti = 0; while (!((bits >> mti) & 1)) mti++;

    int fd_dup = dup(fd);                          /* import consumes the fd */
    VkImportMemoryFdInfoKHR imp = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = fd_dup };
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp,
                                 .allocationSize = mreq.size, .memoryTypeIndex = mti };
    VkDeviceMemory ext_mem;
    double t1 = now_ms();
    CHECK_VK(vkAllocateMemory(vdev, &mai, NULL, &ext_mem));
    CHECK_VK(vkBindBufferMemory(vdev, ext_buf, ext_mem, 0));
    double t_import = now_ms() - t1;
    printf("VK import : SAME VRAM imported in %.3f ms (zero bytes copied)\n", t_import);

    /* read back through Vulkan: device->host staging copy */
    VkBufferCreateInfo sci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = N,
                               .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
    VkBuffer stage; CHECK_VK(vkCreateBuffer(vdev, &sci, NULL, &stage));
    VkMemoryRequirements sreq; vkGetBufferMemoryRequirements(vdev, stage, &sreq);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t smti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((sreq.memoryTypeBits >> i & 1) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            { smti = i; break; }
    VkMemoryAllocateInfo smai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                  .allocationSize = sreq.size, .memoryTypeIndex = smti };
    VkDeviceMemory smem; CHECK_VK(vkAllocateMemory(vdev, &smai, NULL, &smem));
    CHECK_VK(vkBindBufferMemory(vdev, stage, smem, 0));

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .queueFamilyIndex = 0 };
    VkCommandPool pool; CHECK_VK(vkCreateCommandPool(vdev, &cpi, NULL, &pool));
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    VkCommandBuffer cb; CHECK_VK(vkAllocateCommandBuffers(vdev, &cbi, &cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK_VK(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy cp = { .size = N };
    vkCmdCopyBuffer(cb, ext_buf, stage, 1, &cp);
    CHECK_VK(vkEndCommandBuffer(cb));
    VkQueue q; vkGetDeviceQueue(vdev, 0, 0, &q);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
                        .pCommandBuffers = &cb };
    double t2 = now_ms();
    CHECK_VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    CHECK_VK(vkQueueWaitIdle(q));
    double t_read = now_ms() - t2;

    void *mapped; CHECK_VK(vkMapMemory(vdev, smem, 0, N, 0, &mapped));
    int ok = memcmp(mapped, pattern, N) == 0;
    printf("VK verify : %zuMB read back through Vulkan in %.2f ms — %s\n",
           (size_t)N >> 20, t_read,
           ok ? "BYTES MATCH: the L0-written VRAM is readable by Vulkan"
              : "MISMATCH — primitive refuted on this stack");

    /* -------- baseline: the v0 path (tmpfs file round-trip) -------- */
    double t3 = now_ms();
    FILE *f = fopen("/dev/shm/kaimera_v2_baseline.bin", "wb");
    fwrite(pattern, 1, N, f); fclose(f);
    unsigned char *rb = malloc(N);
    f = fopen("/dev/shm/kaimera_v2_baseline.bin", "rb");
    size_t got = fread(rb, 1, N, f); fclose(f);
    double t_v0 = now_ms() - t3;
    unlink("/dev/shm/kaimera_v2_baseline.bin");
    printf("v0 path   : same %zuMB via tmpfs round-trip = %.2f ms (read %zu)\n",
           (size_t)N >> 20, t_v0, got >> 20);
    printf("\nVERDICT   : %s | cross-API import %.3f ms vs v0 transfer %.2f ms "
           "(%.0fx) — handoff cost %s\n",
           ok ? "PRIMITIVE PROVEN" : "PRIMITIVE REFUTED",
           t_import, t_v0, t_v0 / (t_import > 0.001 ? t_import : 0.001),
           ok ? "effectively eliminated" : "n/a");
    return ok ? 0 : 4;
}
