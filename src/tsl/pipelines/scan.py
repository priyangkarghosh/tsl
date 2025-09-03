from moderngl import Buffer
from tlang import ShaderManager, BufferPool
from pipeline import Pipeline
from config import ShaderConstants

class ScanPipeline(Pipeline):
    def __init__(
        self, 
        shader_manager: ShaderManager, 
        buffer_pool: BufferPool,
    ) -> None:
        super().__init__(shader_manager, buffer_pool)

        # grab shader object
        self._shader = shader_manager.get_shader('algorithms.scan')
        assert self._shader
        
        # grab each kernel in the shader
        kernels = [self._scan, self._propagate] = self._shader.kernels.values()
        assert all(kernels)
    
    # run the algorithm
    def dispatch(self, input_buffer: Buffer, num_elements: int) -> None:
        temp = self._buffer_pool.alloc_temp(
            ScanPipeline._calculate_bs_buffer_size(
                num_elements, ShaderConstants.BLOCK_SIZE, 
                ShaderConstants.SCAN_ELEMS_PER_THREAD
            )
        )

        self._recurse(input_buffer, 0, num_elements, temp, 0)
        self._buffer_pool.free_temp(temp)

    def _recurse(self, in_buffer: Buffer, in_offset: int, num_elements: int, bs_buffer: Buffer, bs_offset: int) -> None:
        # bind buffers and set uniforms
        self._scan.bind_ssbos(Inputs=in_buffer, BlockSums=bs_buffer)
        self._scan.set_uniforms(numElements=num_elements, inputOffset=in_offset, blockSumsOffset=bs_offset)

        # calculate block count and dispatch
        block_count = Pipeline.block_count_1d(num_elements, ShaderConstants.BLOCK_SIZE, ShaderConstants.SCAN_ELEMS_PER_THREAD)
        self._scan.dispatch(block_count)

        # check if the scan can be done in one workgroup
        # -> if it can't, the algorithm must recurse to scan the sums from the block sums of each group
        # -> afterwards, it should propagate sums to earlier passes
        if block_count > 1:
            self._recurse(bs_buffer, bs_offset, block_count, bs_buffer, bs_offset + block_count)

            # bind buffers, update uniforms, and dispatch the propagate kernel
            self._propagate.bind_ssbos(Inputs=in_buffer, BlockSums=bs_buffer)
            self._propagate.set_uniforms(numElements=num_elements, inputOffset=in_offset, blockSumsOffset=bs_offset)
            self._propagate.dispatch(block_count)
            
    @staticmethod
    def _calculate_bs_buffer_size(buffer_length: int, block_size: int, elems_per_thread: int) -> int:
        size = 0
        while (
            coarse_size := (buffer_length + elems_per_thread - 1) // elems_per_thread
        ) > block_size:
            buffer_length = (coarse_size + block_size - 1) // block_size
            size += buffer_length
        return max(4, size * 4)
