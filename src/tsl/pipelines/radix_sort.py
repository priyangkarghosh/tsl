from moderngl import Buffer
import numpy as np
from tlang import ShaderManager, BufferPool
from pipeline import Pipeline
from scan import ScanPipeline
from config import ShaderConstants
from OpenGL.GL import glCopyNamedBufferSubData

KEY_WIDTH = 32
RADIX_BITS = np.uint32(ShaderConstants.RS_RADIX_BITS)
NUM_PASSES = (KEY_WIDTH + RADIX_BITS - 1) // RADIX_BITS

RADIX_BUCKETS = np.uint32(1) << RADIX_BITS
RADIX_MASK = RADIX_BUCKETS - np.uint32(1)

LAST_PASS_BITS = np.uint32(KEY_WIDTH - (NUM_PASSES - 1) * RADIX_BITS)
LAST_PASS_MASK = (np.uint32(1) << LAST_PASS_BITS) - np.uint32(1)

class RadixSortPipeline(Pipeline):
    def __init__(
        self, 
        shader_manager: ShaderManager, 
        buffer_pool: BufferPool,
    ) -> None:
        super().__init__(shader_manager, buffer_pool)
        
        # grab shader object
        self._shader = shader_manager.get_shader('algorithms.radix_sort')
        assert self._shader
        
        # grab each kernel in the shader
        kernels = [self._randomize, self._buildDeviceHistogram, self._scatter] = self._shader.kernels.values()
        assert all(kernels)

        # create a scan instance for use in the sort
        self._scanner = ScanPipeline(shader_manager, buffer_pool)

    def dispatch(self, input_buffer: Buffer, num_elements: int) -> None:
        if num_elements == 0: return

        # set uniforms
        self._buildDeviceHistogram.set_uniforms(numElements=num_elements, mask=RADIX_MASK)
        self._scatter.set_uniforms(numElements=num_elements, mask=RADIX_MASK, passBits=RADIX_BITS)

        # calculate the number of workgroups required for kernel invocation
        block_count = Pipeline.block_count_1d(num_elements, ShaderConstants.BLOCK_SIZE)
        block_sums_size = RadixSortPipeline._get_bs_buffer_size(
            num_elements, ShaderConstants.BLOCK_SIZE, int(RADIX_BUCKETS)
        )

        # allocate temporary buffers
        double_buffer = self._buffer_pool.alloc_temp(input_buffer.size)
        bs_buffer = self._buffer_pool.alloc_temp(block_sums_size)

        for i in range(NUM_PASSES):
            # set dynamic uniforms
            shift = i * RADIX_BITS
            self._buildDeviceHistogram['shift'] = shift
            self._scatter['shift'] = shift

            # check if this is the last pass
            if i == NUM_PASSES - 1:
                self._buildDeviceHistogram.set_uniforms(mask=LAST_PASS_MASK)
                self._scatter.set_uniforms(mask=LAST_PASS_MASK, passBits=LAST_PASS_BITS)

            # bind buffers and uniforms
            self._buildDeviceHistogram.bind_ssbos(InputPairs=input_buffer, DeviceHist=bs_buffer)
            self._buildDeviceHistogram.dispatch(block_count)

            # calculate prefix sum on the block sum buffer for each bucket
            self._scanner.dispatch(bs_buffer, int(block_count * RADIX_BUCKETS))

            # global scatter step
            self._scatter.bind_ssbos(InputPairs=input_buffer, DeviceHist=bs_buffer, OutputPairs=double_buffer)
            self._scatter.dispatch(block_count)

            input_buffer, double_buffer = double_buffer, input_buffer

        # copy buffers if required
        if NUM_PASSES & 1:
            glCopyNamedBufferSubData(
                double_buffer, input_buffer, 
                0, 0, num_elements * 8
            )

        # free temporary buffers
        self._buffer_pool.free_temp(double_buffer)
        self._buffer_pool.free_temp(bs_buffer)
    
    @staticmethod
    def _get_bs_buffer_size(input_length: int, block_size: int, buckets: int) -> int:
        return ((input_length + block_size - 1) // block_size) * buckets * 4