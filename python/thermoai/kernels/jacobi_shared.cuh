// Shared-memory Jacobi stencil with cooperative tile and halo loading.
// Used by the native CUDA library and the Python NVRTC backend.
extern "C" __global__ void jacobi_shared(const double *old_t, double *new_t, const double *q,
                                         const int nx, const int ny, const double cx,
                                         const double cy, const double diagonal) {
    extern __shared__ double tile[];
    const int bx = blockDim.x, by = blockDim.y, stride = bx + 2;
    const int local_id = threadIdx.y * bx + threadIdx.x;
    // Every thread participates, including partial blocks and boundary threads.
    // A cooperative loop fills both the tile and its one-cell halo.
    for (int t = local_id; t < (bx + 2) * (by + 2); t += bx * by) {
        const int gx = blockIdx.x * bx + t % stride - 1;
        const int gy = blockIdx.y * by + t / stride - 1;
        tile[t] = (gx >= 0 && gx < nx && gy >= 0 && gy < ny) ? old_t[gy * nx + gx] : 0.0;
    }
    __syncthreads();
    const int i = blockIdx.x * bx + threadIdx.x;
    const int j = blockIdx.y * by + threadIdx.y;
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        const int t = (threadIdx.y + 1) * stride + threadIdx.x + 1;
        const int p = j * nx + i;
        new_t[p] = stencil(tile + t, stride, q[p], cx, cy) / diagonal;
    }
}
