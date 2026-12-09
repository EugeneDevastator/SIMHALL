"""
Vulkan transparent quads demo
A = add 1000 quads   D = remove 1000 quads   ESC = quit

pip install vulkan glfw numpy
winget install KhronosGroup.VulkanSDK
"""

import ctypes, time, math, sys, os, subprocess, tempfile
import numpy as np
import glfw
import vulkan as vk

W, H         = 1280, 720
MAX_QUADS    = 200_000
QUAD_FLOATS  = 8
BUFFER_BYTES = MAX_QUADS * QUAD_FLOATS * 4

COLORS = [
    (0.95, 0.27, 0.27, 0.7),
    (0.27, 0.62, 0.95, 0.7),
    (0.35, 0.85, 0.55, 0.7),
    (0.95, 0.75, 0.25, 0.7),
    (0.75, 0.35, 0.95, 0.7),
    (0.95, 0.55, 0.25, 0.7),
    (0.25, 0.85, 0.85, 0.7),
    (0.95, 0.35, 0.75, 0.7),
]

VERT_GLSL = b"""
#version 450
struct Quad { vec2 pos; vec2 size; vec4 color; };
layout(set=0,binding=0) readonly buffer QB { Quad quads[]; };
layout(location=0) out vec4 fragColor;
const vec2 CORNERS[6] = vec2[](
    vec2(-1.0, 1.0), vec2(1.0, 1.0), vec2(-1.0,-1.0),
    vec2(-1.0,-1.0), vec2(1.0, 1.0), vec2( 1.0,-1.0));
void main() {
    Quad q = quads[gl_InstanceIndex];
    vec2 p = q.pos + CORNERS[gl_VertexIndex] * q.size;
    gl_Position = vec4(p, 0.0, 1.0);
    fragColor = q.color;
}
"""

FRAG_GLSL = b"""
#version 450
layout(location=0) in vec4 fragColor;
layout(location=0) out vec4 outColor;
void main() { outColor = fragColor; }
"""

def compile_glsl(src: bytes, stage: str) -> bytes:
    suffix = ".vert" if stage == "vert" else ".frag"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(src)
        src_path = f.name
    out_path = src_path + ".spv"
    try:
        result = subprocess.run(
            ["glslc", src_path, "-o", out_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"glslc failed [{stage}]:\n{result.stderr}"
            )
        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError(f"glslc produced no output [{stage}]")
        with open(out_path, "rb") as f:
            spv = f.read()
        if len(spv) % 4 != 0:
            raise RuntimeError(f"SPV not 4-byte aligned [{stage}], size={len(spv)}")
        return spv
    finally:
        if os.path.exists(src_path): os.unlink(src_path)
        if os.path.exists(out_path): os.unlink(out_path)

def find_memory_type(phys, type_filter, props):
    mem_props = vk.vkGetPhysicalDeviceMemoryProperties(phys)
    for i in range(mem_props.memoryTypeCount):
        if (type_filter & (1 << i)) and \
           (mem_props.memoryTypes[i].propertyFlags & props) == props:
            return i
    raise RuntimeError("No suitable memory type")

def make_buffer(device, phys, size, usage, mem_flags):
    buf = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(
        size=size,
        usage=usage,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
    ), None)
    req = vk.vkGetBufferMemoryRequirements(device, buf)
    mem = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(
        allocationSize=req.size,
        memoryTypeIndex=find_memory_type(phys, req.memoryTypeBits, mem_flags),
    ), None)
    vk.vkBindBufferMemory(device, buf, mem, 0)
    return buf, mem

# ── init glfw (no OpenGL) ─────────────────────────────────────────────────────

glfw.init()
glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
window = glfw.create_window(W, H, "vulkan quads", None, None)

# ── instance ──────────────────────────────────────────────────────────────────

exts = list(glfw.get_required_instance_extensions())

instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
    pApplicationInfo=vk.VkApplicationInfo(
        pApplicationName="quads",
        applicationVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        pEngineName="none",
        engineVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        apiVersion=vk.VK_API_VERSION_1_0,
    ),
    enabledExtensionCount=len(exts),
    ppEnabledExtensionNames=exts,
), None)

# ── surface ───────────────────────────────────────────────────────────────────
# glfw returns the surface handle as a plain Python int
surface_int = ctypes.c_uint64(0)
result = glfw.create_window_surface(instance, window, None, ctypes.byref(surface_int))
if result != 0:
    raise RuntimeError(f"Surface creation failed: {result}")
surface = surface_int.value

# ── load instance-level extension functions ───────────────────────────────────
vkGetPhysicalDeviceSurfaceSupportKHR = vk.vkGetInstanceProcAddr(
    instance, "vkGetPhysicalDeviceSurfaceSupportKHR")
vkGetPhysicalDeviceSurfaceCapabilitiesKHR = vk.vkGetInstanceProcAddr(
    instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
vkGetPhysicalDeviceSurfaceFormatsKHR = vk.vkGetInstanceProcAddr(
    instance, "vkGetPhysicalDeviceSurfaceFormatsKHR")
vkGetPhysicalDeviceSurfacePresentModesKHR = vk.vkGetInstanceProcAddr(
    instance, "vkGetPhysicalDeviceSurfacePresentModesKHR")
vkDestroySurfaceKHR = vk.vkGetInstanceProcAddr(instance, "vkDestroySurfaceKHR")

# ── physical device + queues ──────────────────────────────────────────────────

phys = vk.vkEnumeratePhysicalDevices(instance)[0]

qprops = vk.vkGetPhysicalDeviceQueueFamilyProperties(phys)
gfx_family = next(
    i for i, q in enumerate(qprops)
    if q.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT
)
present_family = next(
    i for i in range(len(qprops))
    if vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface)
)

families    = list({gfx_family, present_family})
queue_infos = [vk.VkDeviceQueueCreateInfo(
    queueFamilyIndex=f, queueCount=1, pQueuePriorities=[1.0]
) for f in families]

dev_exts = [vk.VK_KHR_SWAPCHAIN_EXTENSION_NAME]
device = vk.vkCreateDevice(phys, vk.VkDeviceCreateInfo(
    pQueueCreateInfos=queue_infos,
    enabledExtensionCount=len(dev_exts),
    ppEnabledExtensionNames=dev_exts,
    pEnabledFeatures=vk.VkPhysicalDeviceFeatures(),
), None)

gfx_queue     = vk.vkGetDeviceQueue(device, gfx_family,     0)
present_queue = vk.vkGetDeviceQueue(device, present_family, 0)

# ── load device-level extension functions ─────────────────────────────────────
vkCreateSwapchainKHR    = vk.vkGetDeviceProcAddr(device, "vkCreateSwapchainKHR")
vkGetSwapchainImagesKHR = vk.vkGetDeviceProcAddr(device, "vkGetSwapchainImagesKHR")
vkAcquireNextImageKHR   = vk.vkGetDeviceProcAddr(device, "vkAcquireNextImageKHR")
vkQueuePresentKHR       = vk.vkGetDeviceProcAddr(device, "vkQueuePresentKHR")
vkDestroySwapchainKHR   = vk.vkGetDeviceProcAddr(device, "vkDestroySwapchainKHR")

# ── swapchain ─────────────────────────────────────────────────────────────────

caps    = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface)
formats = vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface)
pmodes  = vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface)

surf_fmt = next(
    (f for f in formats
     if f.format     == vk.VK_FORMAT_B8G8R8A8_UNORM
     and f.colorSpace == vk.VK_COLOR_SPACE_SRGB_NONLINEAR_KHR),
    formats[0]
)
pmode = (vk.VK_PRESENT_MODE_MAILBOX_KHR
         if vk.VK_PRESENT_MODE_MAILBOX_KHR in pmodes
         else vk.VK_PRESENT_MODE_FIFO_KHR)

img_count = caps.minImageCount + 1
if caps.maxImageCount > 0:
    img_count = min(img_count, caps.maxImageCount)

sc_create = vk.VkSwapchainCreateInfoKHR(
    surface=surface,
    minImageCount=img_count,
    imageFormat=surf_fmt.format,
    imageColorSpace=surf_fmt.colorSpace,
    imageExtent=vk.VkExtent2D(W, H),
    imageArrayLayers=1,
    imageUsage=vk.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    preTransform=caps.currentTransform,
    compositeAlpha=vk.VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
    presentMode=pmode,
    clipped=vk.VK_TRUE,
)
if gfx_family != present_family:
    sc_create.imageSharingMode    = vk.VK_SHARING_MODE_CONCURRENT
    sc_create.pQueueFamilyIndices = families
else:
    sc_create.imageSharingMode = vk.VK_SHARING_MODE_EXCLUSIVE

swapchain  = vkCreateSwapchainKHR(device, sc_create, None)
sc_images  = vkGetSwapchainImagesKHR(device, swapchain)
sc_format  = surf_fmt.format
sc_extent  = vk.VkExtent2D(W, H)

sc_views = []
for img in sc_images:
    sc_views.append(vk.vkCreateImageView(device, vk.VkImageViewCreateInfo(
        image=img,
        viewType=vk.VK_IMAGE_VIEW_TYPE_2D,
        format=sc_format,
        components=vk.VkComponentMapping(
            r=vk.VK_COMPONENT_SWIZZLE_IDENTITY,
            g=vk.VK_COMPONENT_SWIZZLE_IDENTITY,
            b=vk.VK_COMPONENT_SWIZZLE_IDENTITY,
            a=vk.VK_COMPONENT_SWIZZLE_IDENTITY,
        ),
        subresourceRange=vk.VkImageSubresourceRange(
            aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel=0, levelCount=1,
            baseArrayLayer=0, layerCount=1,
        ),
    ), None))

# ── render pass ───────────────────────────────────────────────────────────────

render_pass = vk.vkCreateRenderPass(device, vk.VkRenderPassCreateInfo(
    pAttachments=[vk.VkAttachmentDescription(
        format=sc_format,
        samples=vk.VK_SAMPLE_COUNT_1_BIT,
        loadOp=vk.VK_ATTACHMENT_LOAD_OP_CLEAR,
        storeOp=vk.VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp=vk.VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        stencilStoreOp=vk.VK_ATTACHMENT_STORE_OP_DONT_CARE,
        initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED,
        finalLayout=vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    )],
    pSubpasses=[vk.VkSubpassDescription(
        pipelineBindPoint=vk.VK_PIPELINE_BIND_POINT_GRAPHICS,
        colorAttachmentCount=1,
        pColorAttachments=[vk.VkAttachmentReference(
            attachment=0,
            layout=vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        )],
    )],
    pDependencies=[vk.VkSubpassDependency(
        srcSubpass=vk.VK_SUBPASS_EXTERNAL, dstSubpass=0,
        srcStageMask=vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        srcAccessMask=0,
        dstStageMask=vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        dstAccessMask=vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    )],
), None)

# ── framebuffers ──────────────────────────────────────────────────────────────

framebuffers = [
    vk.vkCreateFramebuffer(device, vk.VkFramebufferCreateInfo(
        renderPass=render_pass,
        attachmentCount=1,
        pAttachments=[v],
        width=W, height=H, layers=1,
    ), None)
    for v in sc_views
]

# ── descriptor layout + pipeline layout ──────────────────────────────────────

dsl = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(
    bindingCount=1,
    pBindings=[vk.VkDescriptorSetLayoutBinding(
        binding=0,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1,
        stageFlags=vk.VK_SHADER_STAGE_VERTEX_BIT,
    )],
), None)

pipeline_layout = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
    setLayoutCount=1,
    pSetLayouts=[dsl],
), None)

# ── shaders ───────────────────────────────────────────────────────────────────

print("Compiling shaders...")
vert_spv = compile_glsl(VERT_GLSL, "vert")
frag_spv = compile_glsl(FRAG_GLSL, "frag")

def make_shader(spv):
    return vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(
        codeSize=len(spv),
        pCode=spv,
    ), None)

vert_mod = make_shader(vert_spv)
frag_mod = make_shader(frag_spv)

# ── graphics pipeline ─────────────────────────────────────────────────────────

blend_attach = vk.VkPipelineColorBlendAttachmentState(
    blendEnable=vk.VK_TRUE,
    srcColorBlendFactor=vk.VK_BLEND_FACTOR_SRC_ALPHA,
    dstColorBlendFactor=vk.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    colorBlendOp=vk.VK_BLEND_OP_ADD,
    srcAlphaBlendFactor=vk.VK_BLEND_FACTOR_ONE,
    dstAlphaBlendFactor=vk.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    alphaBlendOp=vk.VK_BLEND_OP_ADD,
    colorWriteMask=(
        vk.VK_COLOR_COMPONENT_R_BIT | vk.VK_COLOR_COMPONENT_G_BIT |
        vk.VK_COLOR_COMPONENT_B_BIT | vk.VK_COLOR_COMPONENT_A_BIT
    ),
)

pipeline = vk.vkCreateGraphicsPipelines(device, None, 1, [
    vk.VkGraphicsPipelineCreateInfo(
        stageCount=2,
        pStages=[
            vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VK_SHADER_STAGE_VERTEX_BIT,
                module=vert_mod, pName="main"),
            vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VK_SHADER_STAGE_FRAGMENT_BIT,
                module=frag_mod, pName="main"),
        ],
        pVertexInputState=vk.VkPipelineVertexInputStateCreateInfo(),
        pInputAssemblyState=vk.VkPipelineInputAssemblyStateCreateInfo(
            topology=vk.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
        pViewportState=vk.VkPipelineViewportStateCreateInfo(
            viewportCount=1,
            pViewports=[vk.VkViewport(0, 0, float(W), float(H), 0.0, 1.0)],
            scissorCount=1,
            pScissors=[vk.VkRect2D(vk.VkOffset2D(0, 0), vk.VkExtent2D(W, H))],
        ),
        pRasterizationState=vk.VkPipelineRasterizationStateCreateInfo(
            polygonMode=vk.VK_POLYGON_MODE_FILL,
            cullMode=vk.VK_CULL_MODE_NONE,
            frontFace=vk.VK_FRONT_FACE_CLOCKWISE,
            lineWidth=1.0,
        ),
        pMultisampleState=vk.VkPipelineMultisampleStateCreateInfo(
            rasterizationSamples=vk.VK_SAMPLE_COUNT_1_BIT),
        pColorBlendState=vk.VkPipelineColorBlendStateCreateInfo(
            attachmentCount=1,
            pAttachments=[blend_attach],
        ),
        layout=pipeline_layout,
        renderPass=render_pass,
        subpass=0,
    )
], None)[0]

# ── storage buffer ────────────────────────────────────────────────────────────

stor_buf, stor_mem = make_buffer(
    device, phys,
    BUFFER_BYTES,
    vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
)

# ── descriptor pool + set ─────────────────────────────────────────────────────

desc_pool = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
    maxSets=1,
    poolSizeCount=1,
    pPoolSizes=[vk.VkDescriptorPoolSize(
        type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1,
    )],
), None)

desc_set = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
    descriptorPool=desc_pool,
    descriptorSetCount=1,
    pSetLayouts=[dsl],
))[0]

vk.vkUpdateDescriptorSets(device, 1, [
    vk.VkWriteDescriptorSet(
        dstSet=desc_set,
        dstBinding=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[vk.VkDescriptorBufferInfo(
            buffer=stor_buf,
            offset=0,
            range=BUFFER_BYTES,
        )],
    )
], 0, None)

# ── command pool + buffers ────────────────────────────────────────────────────

cmd_pool = vk.vkCreateCommandPool(device, vk.VkCommandPoolCreateInfo(
    flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    queueFamilyIndex=gfx_family,
), None)

cmd_bufs = vk.vkAllocateCommandBuffers(device, vk.VkCommandBufferAllocateInfo(
    commandPool=cmd_pool,
    level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount=len(sc_images),
))

# ── sync objects ──────────────────────────────────────────────────────────────

MAX_FRAMES = 2
img_avail = [vk.vkCreateSemaphore(device, vk.VkSemaphoreCreateInfo(), None)
             for _ in range(MAX_FRAMES)]
rend_done = [vk.vkCreateSemaphore(device, vk.VkSemaphoreCreateInfo(), None)
             for _ in range(MAX_FRAMES)]
in_flight = [vk.vkCreateFence(device,
             vk.VkFenceCreateInfo(flags=vk.VK_FENCE_CREATE_SIGNALED_BIT), None)
             for _ in range(MAX_FRAMES)]

# ── quad state ────────────────────────────────────────────────────────────────

quad_data  = np.zeros((MAX_QUADS, QUAD_FLOATS), dtype=np.float32)
quad_vel   = np.zeros((MAX_QUADS, 2),           dtype=np.float32)
quad_count = 0

def upload_quads():
    if quad_count == 0:
        return
    nbytes = quad_count * QUAD_FLOATS * 4
    ptr = vk.vkMapMemory(device, stor_mem, 0, nbytes, 0)
    # ptr is a ctypes void* wrapped as int — cast it
    dst = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8))
    src = quad_data[:quad_count].tobytes()
    ctypes.memmove(dst, src, nbytes)
    vk.vkUnmapMemory(device, stor_mem)



def add_quads(n=1000):
    global quad_count
    n = min(n, MAX_QUADS - quad_count)
    if n <= 0:
        return
    pal = np.array(COLORS, dtype=np.float32)
    idx = np.random.randint(0, len(COLORS), n)
    rows = np.empty((n, QUAD_FLOATS), dtype=np.float32)
    rows[:, 0] = np.random.uniform(-0.9, 0.9, n)
    rows[:, 1] = np.random.uniform(-0.9, 0.9, n)
    rows[:, 2] = np.random.uniform(0.02, 0.10, n)
    rows[:, 3] = np.random.uniform(0.02, 0.08, n)
    rows[:, 4:] = pal[idx]
    quad_data[quad_count:quad_count + n] = rows
    speed = np.random.uniform(0.1, 0.4, n)
    angle = np.random.uniform(0, 2 * math.pi, n)
    quad_vel[quad_count:quad_count + n, 0] = np.cos(angle) * speed
    quad_vel[quad_count:quad_count + n, 1] = np.sin(angle) * speed
    quad_count += n
    upload_quads()
    print(f"  quads: {quad_count:,}")

def remove_quads(n=1000):
    global quad_count
    quad_count = max(0, quad_count - n)
    print(f"  quads: {quad_count:,}")

def update_quads(dt):
    if quad_count == 0:
        return
    pos = quad_data[:quad_count, 0:2]
    sz  = quad_data[:quad_count, 2:4]
    vel = quad_vel[:quad_count]
    pos += vel * dt
    flip_x = (pos[:, 0] + sz[:, 0] > 1.0) | (pos[:, 0] - sz[:, 0] < -1.0)
    flip_y = (pos[:, 1] + sz[:, 1] > 1.0) | (pos[:, 1] - sz[:, 1] < -1.0)
    vel[flip_x, 0] *= -1.0
    vel[flip_y, 1] *= -1.0
    pos[:, 0] = np.clip(pos[:, 0], -1.0 + sz[:, 0], 1.0 - sz[:, 0])
    pos[:, 1] = np.clip(pos[:, 1], -1.0 + sz[:, 1], 1.0 - sz[:, 1])
    upload_quads()

# ── keyboard ──────────────────────────────────────────────────────────────────

def on_key(win, key, sc, action, mods):
    if action not in (glfw.PRESS, glfw.REPEAT):
        return
    if   key == glfw.KEY_A:      add_quads(1000)
    elif key == glfw.KEY_D:      remove_quads(1000)
    elif key == glfw.KEY_ESCAPE: glfw.set_window_should_close(win, True)

glfw.set_key_callback(window, on_key)

# ── record ────────────────────────────────────────────────────────────────────

def record(cmd, fb):
    vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo(
        flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
    vk.vkCmdBeginRenderPass(cmd, vk.VkRenderPassBeginInfo(
        renderPass=render_pass,
        framebuffer=fb,
        renderArea=vk.VkRect2D(vk.VkOffset2D(0, 0), sc_extent),
        clearValueCount=1,
        pClearValues=[vk.VkClearValue(
            color=vk.VkClearColorValue(float32=[0.08, 0.08, 0.10, 1.0]))],
    ), vk.VK_SUBPASS_CONTENTS_INLINE)
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline)
    vk.vkCmdBindDescriptorSets(
        cmd, vk.VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipeline_layout, 0, 1, [desc_set], 0, None)
    if quad_count > 0:
        vk.vkCmdDraw(cmd, 6, quad_count, 0, 0)
    vk.vkCmdEndRenderPass(cmd)
    vk.vkEndCommandBuffer(cmd)

# ── main loop ─────────────────────────────────────────────────────────────────

print("Controls:  A = +1000 quads   D = -1000 quads   ESC = quit")
add_quads(1000)

frame      = 0
last_t     = time.perf_counter()
fps_t      = last_t
fps_frames = 0

while not glfw.window_should_close(window):
    glfw.poll_events()

    now    = time.perf_counter()
    dt     = now - last_t
    last_t = now

    fps_frames += 1
    if now - fps_t >= 0.5:
        fps = fps_frames / (now - fps_t)
        glfw.set_window_title(
            window,
            f"vulkan quads  |  {fps:.0f} FPS  |  {quad_count:,} quads"
            f"  |  A=+1000  D=-1000  ESC=quit"
        )
        fps_t = now
        fps_frames = 0

    update_quads(dt)

    f = frame % MAX_FRAMES
    vk.vkWaitForFences(device, 1, [in_flight[f]], vk.VK_TRUE, 2_000_000_000)
    vk.vkResetFences(device, 1, [in_flight[f]])

    img_idx = vkAcquireNextImageKHR(
        device, swapchain, 2_000_000_000, img_avail[f], None)

    cmd = cmd_bufs[img_idx]
    vk.vkResetCommandBuffer(cmd, 0)
    record(cmd, framebuffers[img_idx])

    vk.vkQueueSubmit(gfx_queue, 1, [vk.VkSubmitInfo(
        waitSemaphoreCount=1,
        pWaitSemaphores=[img_avail[f]],
        pWaitDstStageMask=[vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT],
        commandBufferCount=1,
        pCommandBuffers=[cmd],
        signalSemaphoreCount=1,
        pSignalSemaphores=[rend_done[f]],
    )], in_flight[f])

    vkQueuePresentKHR(present_queue, vk.VkPresentInfoKHR(
        waitSemaphoreCount=1,
        pWaitSemaphores=[rend_done[f]],
        swapchainCount=1,
        pSwapchains=[swapchain],
        pImageIndices=[img_idx],
    ))

    frame += 1

# ── cleanup ───────────────────────────────────────────────────────────────────

vk.vkDeviceWaitIdle(device)
for s in img_avail + rend_done: vk.vkDestroySemaphore(device, s, None)
for f in in_flight:             vk.vkDestroyFence(device, f, None)
vk.vkDestroyCommandPool(device, cmd_pool, None)
vk.vkDestroyDescriptorPool(device, desc_pool, None)
vk.vkDestroyBuffer(device, stor_buf, None)
vk.vkFreeMemory(device, stor_mem, None)
vk.vkDestroyPipeline(device, pipeline, None)
vk.vkDestroyPipelineLayout(device, pipeline_layout, None)
vk.vkDestroyShaderModule(device, vert_mod, None)
vk.vkDestroyShaderModule(device, frag_mod, None)
vk.vkDestroyDescriptorSetLayout(device, dsl, None)
for fb in framebuffers:         vk.vkDestroyFramebuffer(device, fb, None)
vk.vkDestroyRenderPass(device, render_pass, None)
for v in sc_views:              vk.vkDestroyImageView(device, v, None)
vkDestroySwapchainKHR(device, swapchain, None)
vk.vkDestroyDevice(device, None)
vkDestroySurfaceKHR(instance, surface, None)
vk.vkDestroyInstance(instance, None)
glfw.destroy_window(window)
glfw.terminate()
