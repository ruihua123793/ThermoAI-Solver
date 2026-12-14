// Shared source for native nvcc compilation and CuPy RawKernel/NVRTC.
// No fast-math: double precision, row-major index = j*nx+i.
extern "C" __global__ void jacobi_naive(const double *old_t, double *new_t, const double *q,
                                        const int nx, const int ny, const double ax,
                                        const double ay, const double inv_k,
                                        const double inv_diag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        const int p = j * nx + i;
        new_t[p] = (ax * (old_t[p - 1] + old_t[p + 1]) + ay * (old_t[p - nx] + old_t[p + nx]) +
                    q[p] * inv_k) *
                   inv_diag;
    }
}

extern "C" __global__ void residual_field(const double *t, const double *q, double *residual,
                                          const int nx, const int ny, const double ax,
                                          const double ay, const double k) {
    const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<long long>(nx) * ny)
        return;
    const int i = p % nx, j = p / nx;
    residual[p] = (i > 0 && i < nx - 1 && j > 0 && j < ny - 1)
                      ? q[p] + k * (ax * (t[p - 1] - 2.0 * t[p] + t[p + 1]) +
                                    ay * (t[p - nx] - 2.0 * t[p] + t[p + nx]))
                      : 0.0;
}

// Fixed 256-thread reduction. Each block returns its maximum and a scaled sum
// of squares sum((r / maximum)^2), avoiding r*r overflow and underflow. The host
// combines blocks after scaling them to the overall maximum.
extern "C" __global__ void residual_reduce(const double *t, const double *q, double *partial_sum,
                                           double *partial_max, const int nx, const int ny,
                                           const double ax, const double ay, const double k) {
    __shared__ double sums[256];
    __shared__ double maxima[256];
    double sum = 0.0, maximum = 0.0;
    const long long count = static_cast<long long>(nx) * ny;
    const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
    // The final increment can exceed INT_MAX even when count itself does not.
    // Widen the loop counter before multiplication and addition.
    for (long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
         p += step) {
        const int i = p % nx, j = p / nx;
        if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
            const double r = q[p] + k * (ax * (t[p - 1] - 2.0 * t[p] + t[p + 1]) +
                                         ay * (t[p - nx] - 2.0 * t[p] + t[p + nx]));
            const double absolute = r < 0 ? -r : r;
            if (absolute > maximum) {
                const double relative = maximum / absolute;
                sum = 1 + sum * relative * relative;
                maximum = absolute;
            } else if (absolute > 0) {
                const double relative = absolute / maximum;
                sum += relative * relative;
            } else if (r != r) {
                sum = r;
            }
        }
    }
    sums[threadIdx.x] = sum;
    maxima[threadIdx.x] = maximum;
    __syncthreads();
    for (int offset = 128; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            const double own = maxima[threadIdx.x];
            const double other = maxima[threadIdx.x + offset];
            if (other > own) {
                const double relative = own / other;
                sums[threadIdx.x] =
                    sums[threadIdx.x + offset] + sums[threadIdx.x] * relative * relative;
                maxima[threadIdx.x] = other;
            } else if (own > 0) {
                const double relative = other / own;
                sums[threadIdx.x] += sums[threadIdx.x + offset] * relative * relative;
            } else {
                sums[threadIdx.x] += sums[threadIdx.x + offset];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial_sum[blockIdx.x] = sums[0];
        partial_max[blockIdx.x] = maxima[0];
    }
}
