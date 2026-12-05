/*
 * fastscore: dot-product scoring and top-k selection over a row-major float32
 * matrix of L2-normalised embeddings. Called from Python through ctypes; the
 * retriever falls back to NumPy when the shared library is not built.
 *
 * Build: cc -O3 -shared -fPIC -o build/libfastscore.so native/fastscore.c
 */
#include <stddef.h>

void score_all(const float *matrix, const float *query, size_t rows, size_t dim, float *out) {
    for (size_t r = 0; r < rows; r++) {
        const float *row = matrix + r * dim;
        float acc = 0.0f;
        for (size_t d = 0; d < dim; d++) {
            acc += row[d] * query[d];
        }
        out[r] = acc;
    }
}

/* Writes the indices of the k highest scores into idx_out, best first.
 * Simple insertion into a small sorted buffer: O(rows * k), ideal for k <= 64. */
size_t top_k(const float *scores, size_t rows, size_t k, long *idx_out) {
    size_t filled = 0;
    for (size_t r = 0; r < rows; r++) {
        if (filled < k || scores[r] > scores[idx_out[filled - 1]]) {
            size_t pos = filled < k ? filled++ : k - 1;
            while (pos > 0 && scores[idx_out[pos - 1]] < scores[r]) {
                idx_out[pos] = idx_out[pos - 1];
                pos--;
            }
            idx_out[pos] = (long)r;
        }
    }
    return filled;
}
