"""Check one running Nodus instance's CPU-only Vulkan loader policy on Linux."""
import argparse
from contextlib import closing
import ctypes
from ctypes.util import find_library
import json
import os
from pathlib import Path
import sqlite3


# A process's loader mask plus the variables that select Vulkan drivers. Never print the process environment.
DRIVER_ENV = ("VK_LOADER_DRIVERS_DISABLE", "VK_LOADER_DRIVERS_SELECT", "VK_DRIVER_FILES",
              "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES")


def instance_env(database, name, proc=Path("/proc")):
    with closing(sqlite3.connect(Path(database).resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT pid FROM service_instances WHERE name=? AND kind='nodus' AND state='running'",
                         (name,)).fetchone()
    if row is None or not isinstance(row[0], int) or row[0] <= 0:
        raise ValueError("the supervisor has no running Nodus process for that instance")
    directory = proc / str(row[0])
    if directory.stat().st_uid != os.geteuid():
        raise ValueError("run this inventory as the instance's service user")
    data = (directory / "environ").read_bytes().split(b"\0")
    allowed = {k.encode() for k in DRIVER_ENV}
    env = {}
    for item in data:
        key, sep, value = item.partition(b"=")
        if sep and key in allowed:
            env[key.decode()] = os.fsdecode(value)
    if env.get("VK_LOADER_DRIVERS_DISABLE") != "*":
        raise ValueError("this process does not specify VK_LOADER_DRIVERS_DISABLE=*")
    return row[0], env


class InstanceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.c_void_p), ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p)]


def visible_devices(env):
    # This is a fresh standalone process. Only inventory the loader, and never create a Vulkan device or pipeline.
    for key in DRIVER_ENV:
        if key in env:
            os.environ[key] = env[key]
        else:
            os.environ.pop(key, None)
    name = find_library("vulkan")
    if not name:
        raise ValueError("Vulkan loader unavailable for verification")
    lib = ctypes.CDLL(name)
    lib.vkCreateInstance.argtypes = (ctypes.POINTER(InstanceCreateInfo), ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_void_p))
    lib.vkEnumeratePhysicalDevices.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p)
    lib.vkDestroyInstance.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    lib.vkDestroyInstance.restype = None
    handle = ctypes.c_void_p()
    status = lib.vkCreateInstance(ctypes.byref(InstanceCreateInfo(sType=1)), None, ctypes.byref(handle))
    if status == -9:  # VK_ERROR_INCOMPATIBLE_DRIVER: all installed ICDs excluded by the mask on Oracle A1.
        return status, 0
    if status != 0:
        raise ValueError(f"unexpected vkCreateInstance result {status}")
    try:
        count = ctypes.c_uint32()
        status = lib.vkEnumeratePhysicalDevices(handle, ctypes.byref(count), None)
        if status != 0:
            raise ValueError(f"unexpected vkEnumeratePhysicalDevices result {status}")
        return status, count.value
    finally:
        lib.vkDestroyInstance(handle, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervisor-db", required=True, type=Path)
    parser.add_argument("--instance", required=True)
    args = parser.parse_args()
    try:
        pid, env = instance_env(args.supervisor_db, args.instance)
        status, count = visible_devices(env)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"CPU-only inventory failed: {exc}\n")
    print(json.dumps({"instance": args.instance, "pid": pid, "loader_status": status,
                      "vulkan_physical_devices": count}))
    return int(count != 0)


if __name__ == "__main__":
    raise SystemExit(main())
