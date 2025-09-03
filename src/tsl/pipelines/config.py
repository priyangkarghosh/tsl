from typing import Any


class ConfigBase:
    @classmethod
    def dict(cls) -> dict[str, Any]:
        return {
            k: v for k, v in cls.__dict__.items()
            if not k.startswith('__') and not callable(v)
        }


class ShaderConstants(ConfigBase):
    BLOCK_SIZE = 256
    SCAN_ELEMS_PER_THREAD = 4
    RS_RADIX_BITS = 4
    WARP_SIZE = 32