#define FN __device__ __forceinline__
// Signed integral of a disk from (0,0) to (x,y). Pixel areas by
// inclusion-exclusion.
FN double primitive(double x, double y, double r) {
  double a = fmin(fabs(x), r), b = fmin(fabs(y), r), v = a * b;
  if (a * a + b * b > r * r) {
    double c = sqrt(fmax(0., r * r - b * b));
    v = .5 * (c * b + a * sqrt(fmax(0., r * r - a * a)) +
              r * r * (asin(a / r) - asin(c / r)));
  }
  return (x < 0) != (y < 0) ? -v : v;
}
FN double weight(double dx, double dy, double r) {
  double a = fabs(dx) + .5, b = fabs(dy) + .5;
  if (a * a + b * b <= r * r)
    return 1.;
  a = fmax(0., a - 1.);
  b = fmax(0., b - 1.);
  if (a * a + b * b >= r * r)
    return 0.;
  return primitive(dx + .5, dy + .5, r) - primitive(dx - .5, dy + .5, r) -
         primitive(dx + .5, dy - .5, r) + primitive(dx - .5, dy - .5, r);
}
// One block per frame, star and radius. Coordinates are zero-based (x,y).
extern "C" __global__ void circles(const double *im, const double *pos,
                                   const double *rs, double *out, int width,
                                   int height, int ns, int nr, int center) {
  int k = blockIdx.x, j = k / nr, t = threadIdx.x;
  double x = pos[2 * j], y = pos[2 * j + 1], r = rs[k % nr];
  int u = __double2int_rn(x), v = __double2int_rn(y), m = (int)ceil(r),
      side = 2 * m + 1;
  const double *p = im + (long long)(j / ns) * height * width;
  double s = 0, a = 0;
  for (int n = t; n < side * side; n += 256) {
    int i = u + n % side - m, b = v + n / side - m;
    if (i < 0 || i >= width || b < 0 || b >= height)
      continue;
    double dx = i - x, dy = b - y;
    double w = center ? (dx * dx + dy * dy < r * r) : weight(dx, dy, r);
    s += p[(long long)b * width + i] * w;
    a += w;
  }
  __shared__ double sums[256], areas[256];
  sums[t] = s;
  areas[t] = a;
  __syncthreads();
  for (int z = 128; z; z >>= 1) {
    if (t < z) {
      sums[t] += sums[t + z];
      areas[t] += areas[t + z];
    }
    __syncthreads();
  }
  if (!t) {
    out[2 * k] = sums[0];
    out[2 * k + 1] = areas[0];
  }
}
// Match the fixed pattern, first on a coarse grid and then within two pixels.
extern "C" __global__ void match(const double *im, const int *ref, int *shift,
                                 int w, int h, int ng, int rx, int ry,
                                 double cap) {
  int t = threadIdx.x, f = blockIdx.x, nx = 2 * rx + 1, ny = 2 * ry + 1;
  const double *p = im + (long long)f * w * h;
  __shared__ double scores[256];
  __shared__ int keys[256];
  for (int pass = 0; pass < 2; pass++) {
    int coarse = pass ? keys[0] : 0;
    __syncthreads();
    double best = -1;
    int key = 0;
    int sx = (nx + 2) / 3, total = pass ? 25 : sx * ((ny + 2) / 3);
    for (int k = t; k < total; k += 256) {
      int x = pass ? coarse % nx + k % 5 - 2 : 3 * (k % sx);
      int y = pass ? coarse / nx + k / 5 - 2 : 3 * (k / sx);
      if (x < 0 || x >= nx || y < 0 || y >= ny)
        continue;
      double score = 0;
      for (int j = 0; j < ng; j++) {
        int u = ref[2 * j] + x - rx, v = ref[2 * j + 1] + y - ry;
        if (u < 1 || v < 1 || u >= w - 1 || v >= h - 1)
          continue;
        double a = 0;
        for (int l = -1; l <= 1; l++)
          for (int i = -1; i <= 1; i++)
            a += p[(long long)(v + l) * w + u + i];
        score += fmin(cap, fmax(0., a));
      }
      if (score > best) {
        best = score;
        key = y * nx + x;
      }
    }
    scores[t] = best;
    keys[t] = key;
    __syncthreads();
    for (int z = 128; z; z >>= 1) {
      if (t < z && (scores[t + z] > scores[t] ||
                    (scores[t + z] == scores[t] && keys[t + z] < keys[t]))) {
        scores[t] = scores[t + z];
        keys[t] = keys[t + z];
      }
      __syncthreads();
    }
  }
  if (!t) {
    shift[f * 2] = keys[0] % nx - rx;
    shift[f * 2 + 1] = keys[0] / nx - ry;
  }
}
extern "C" __global__ void mode_rows(const double *z, const double *cutoff,
                                     double *out, int n, int rows) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= rows)
    return;
  const double *p = z + (long long)k * n;
  int best = 0, run = 0;
  double value = p[0];
  for (int i = 0; i < n && p[i] <= cutoff[k]; i++) {
    run = (i && p[i] == p[i - 1]) ? run + 1 : 1;
    if (run > best) {
      best = run;
      value = p[i];
    }
  }
  out[k] = value;
}
