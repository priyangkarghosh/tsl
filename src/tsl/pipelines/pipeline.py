from tlang import Shader, ShaderManager, BufferPool

class Pipeline:
    def __init__(self, shader_manager: ShaderManager, buffer_pool: BufferPool) -> None:
        self._shader_manager = shader_manager
        self._buffer_pool = buffer_pool
        self._shader: Shader | None = None

    @staticmethod
    def block_count_1d(elems: int, block_size_x: int, elems_per_thread: int = 1) -> int:
        return (elems + (block_size_x * elems_per_thread - 1)) // (block_size_x * elems_per_thread)