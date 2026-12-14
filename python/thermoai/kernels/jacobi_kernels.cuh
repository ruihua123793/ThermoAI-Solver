// Shared source for native nvcc compilation and CuPy RawKernel/NVRTC.
// No fast-math: double precision, row-major index = j*nx+i.
// Recover the low part of a rounded sum using Neumaier's correction.
__device__ inline double sum_error(double a, double b, double rounded) {
    return fabs(a) >= fabs(b) ? (a - rounded) + b : (b - rounded) + a;
}

struct StencilSum {
    double value, correction;

    __device__ void add(double term) {
        // Explicit rounding prevents contraction with the preceding product.
        const double next = __dadd_rn(value, term);
        correction += sum_error(value, term, next);
        value = next;
    }

    __device__ void add_face(double coefficient, double neighbor, double center) {
        if (center == 0.0) {
            add(coefficient * neighbor);
            return;
        }
        const double difference = neighbor - center;
        if (!isfinite(difference)) {
            // Opposite extreme temperatures can still have a finite weighted flux.
            add(coefficient * neighbor);
            add(-coefficient * center);
            return;
        }
        add(coefficient * difference);
        // Opposite large neighbors can each hide the small center value.
        // Keep the subtraction error separately until after cancellation.
        correction += coefficient * sum_error(neighbor, -center, difference);
    }
};

// A zero center gives the Jacobi numerator. The current center gives the
// physical residual, with exactly the same face weights and summation order.
__device__ inline double stencil(const double *t, int stride, double source, double cx, double cy,
                                 double center = 0.0) {
    StencilSum sum{source, 0.0};
    sum.add_face(cx, t[-1], center);
    sum.add_face(cx, t[1], center);
    sum.add_face(cy, t[-stride], center);
    sum.add_face(cy, t[stride], center);
    return sum.value + sum.correction;
}

extern "C" __global__ void jacobi_naive(const double *old_t, double *new_t, const double *q,
                                        const int nx, const int ny, const double cx,
                                        const double cy, const double diagonal) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        const int p = j * nx + i;
        new_t[p] = stencil(old_t + p, nx, q[p], cx, cy) / diagonal;
    }
}

// Fixed 256-thread reduction. Each block returns its maximum and a scaled sum
// of squares sum((r / maximum)^2), avoiding r*r overflow and underflow. The host
// combines blocks after scaling them to the overall maximum.
extern "C" __global__ void residual_reduce(const double *t, const double *q, double *partial_sum,
                                           double *partial_max, const int nx, const int ny,
                                           const double cx, const double cy) {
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
            const double r = stencil(t + p, nx, q[p], cx, cy, t[p]);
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
