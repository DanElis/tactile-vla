"""Minimal Vulkan probe via ctypes (no deps): what does the Vulkan loader see on this GPU?

Isaac Sim's renderer is Vulkan; in rtx_smoke it failed with
"Failed to create any GPU devices". This script answers why, step by step:
  instance -> physical devices -> graphics queue? -> ray tracing extensions? -> vkCreateDevice.
Run with VK_LOADER_DEBUG=error,warn,driver to see which ICD files the loader picks.
    python scripts/vk_probe.py [path/to/libvulkan.so.1]
Prints lines starting with "[VKPROBE]".
"""
import ctypes
import glob
import os
import struct
import sys

c_u32 = ctypes.c_uint32
c_p = ctypes.c_void_p

RT_EXTS = ("VK_KHR_ray_tracing_pipeline", "VK_KHR_acceleration_structure", "VK_NV_ray_tracing")
DEV_TYPES = {0: "other", 1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}


def log(msg):
    print(f"[VKPROBE] {msg}", flush=True)


def load_vulkan():
    cands = sys.argv[1:] + ["libvulkan.so.1"]
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        cands += sorted(glob.glob(f"{venv}/lib/python3*/site-packages/**/libvulkan.so.1", recursive=True))
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            log(f"loader: {c}")
            return lib
        except OSError as e:
            log(f"cannot load {c}: {e}")
    return None


class AppInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", c_p), ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", c_u32), ("pEngineName", ctypes.c_char_p),
                ("engineVersion", c_u32), ("apiVersion", c_u32)]


class InstanceCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", c_p), ("flags", c_u32),
                ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", c_u32),
                ("ppEnabledLayerNames", c_p), ("enabledExtensionCount", c_u32),
                ("ppEnabledExtensionNames", c_p)]


class QueueCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", c_p), ("flags", c_u32),
                ("queueFamilyIndex", c_u32), ("queueCount", c_u32),
                ("pQueuePriorities", ctypes.POINTER(ctypes.c_float))]


class DeviceCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", c_p), ("flags", c_u32),
                ("queueCreateInfoCount", c_u32), ("pQueueCreateInfos", ctypes.POINTER(QueueCI)),
                ("enabledLayerCount", c_u32), ("ppEnabledLayerNames", c_p),
                ("enabledExtensionCount", c_u32), ("ppEnabledExtensionNames", c_p),
                ("pEnabledFeatures", c_p)]


def main():
    log(f"VK_ICD_FILENAMES={os.environ.get('VK_ICD_FILENAMES')} "
        f"VK_DRIVER_FILES={os.environ.get('VK_DRIVER_FILES')}")
    vk = load_vulkan()
    if vk is None:
        log("RESULT: NO_LOADER")
        return

    app = AppInfo(0, None, b"vkprobe", 1, b"none", 1, (1 << 22) | (2 << 12))
    ici = InstanceCI(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
    inst = c_p()
    r = vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst))
    log(f"vkCreateInstance -> {r}")
    if r != 0:
        log("RESULT: NO_INSTANCE (-9 = VK_ERROR_INCOMPATIBLE_DRIVER: loader found no usable ICD)")
        return

    n = c_u32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None)
    devs = (c_p * max(n.value, 1))()
    r = vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devs)
    log(f"vkEnumeratePhysicalDevices -> {r}, count={n.value}")
    if n.value == 0:
        log("RESULT: NO_DEVICES")
        return

    any_ok = False
    for i in range(n.value):
        pd = c_p(devs[i])
        props = ctypes.create_string_buffer(8192)
        vk.vkGetPhysicalDeviceProperties(pd, props)
        api, drv, vendor, dev_id, dtype = struct.unpack_from("<5I", props.raw, 0)
        name = props.raw[20:276].split(b"\0")[0].decode()
        log(f"dev{i}: {name} type={DEV_TYPES.get(dtype, dtype)} vendor={vendor:#x} "
            f"api={api >> 22}.{(api >> 12) & 0x3ff}.{api & 0xfff}")

        qn = c_u32(0)
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, ctypes.byref(qn), None)
        qbuf = ctypes.create_string_buffer(24 * max(qn.value, 1))
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, ctypes.byref(qn), qbuf)
        gfx = None
        for q in range(qn.value):
            flags, count = struct.unpack_from("<2I", qbuf.raw, 24 * q)
            log(f"  queue family {q}: flags={flags:#x} "
                f"(graphics={bool(flags & 1)} compute={bool(flags & 2)}) count={count}")
            if gfx is None and flags & 1:
                gfx = q

        en = c_u32(0)
        vk.vkEnumerateDeviceExtensionProperties(pd, None, ctypes.byref(en), None)
        ebuf = ctypes.create_string_buffer(260 * max(en.value, 1))
        vk.vkEnumerateDeviceExtensionProperties(pd, None, ctypes.byref(en), ebuf)
        exts = {ebuf.raw[260 * k:260 * k + 256].split(b"\0")[0].decode() for k in range(en.value)}
        log(f"  extensions: {en.value}; ray tracing: "
            + ", ".join(f"{e}={'yes' if e in exts else 'NO'}" for e in RT_EXTS)
            + f"; swapchain={'VK_KHR_swapchain' in exts}")

        if gfx is None:
            log("  no graphics queue -> RTX renderer impossible on this device")
            continue
        prio = ctypes.c_float(1.0)
        qci = QueueCI(2, None, 0, gfx, 1, ctypes.pointer(prio))
        dci = DeviceCI(3, None, 0, 1, ctypes.pointer(qci), 0, None, 0, None, None)
        dev = c_p()
        r = vk.vkCreateDevice(pd, ctypes.byref(dci), None, ctypes.byref(dev))
        log(f"  vkCreateDevice(graphics queue {gfx}) -> {r}")
        if r == 0:
            any_ok = True
            vk.vkDestroyDevice(dev, None)
    vk.vkDestroyInstance(inst, None)
    log(f"RESULT: {'DEVICE_OK' if any_ok else 'DEVICE_FAIL'}")


if __name__ == "__main__":
    main()
