/*
 * mnist_loader.h
 *
 * STANDARD TECHNIQUE
 * Loads the MNIST dataset from IDX binary files.
 * Pixel values are normalised to [0, 1] (float).
 *
 * results:  files in ./data/ :
 *   train-images-idx3-ubyte
 *   train-labels-idx1-ubyte
 *   t10k-images-idx3-ubyte
 *   t10k-labels-idx1-ubyte
 *
 */

#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// IDX binary files are big-endian
static uint32_t read_be32(FILE *f)
{
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "MNIST read error\n"); exit(1); }
    return ((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|b[3];
}

/*
 * Load images from IDX3 file.
 * Returns float array [n x 784], normalised to [0,1].
 * Sets *n_out to number of images.
 */
float *mnist_load_images(const char *path, int *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

    uint32_t magic = read_be32(f);
    if (magic != 0x00000803) { fprintf(stderr, "Bad image magic: %s\n", path); exit(1); }

    int n    = (int)read_be32(f);
    int rows = (int)read_be32(f);
    int cols = (int)read_be32(f);
    int dim  = rows * cols;   // 784 for MNIST

    float   *images = (float *)malloc((size_t)n * dim * sizeof(float));
    uint8_t *buf    = (uint8_t *)malloc(dim);

    for (int i = 0; i < n; i++) {
        fread(buf, 1, dim, f);
        for (int j = 0; j < dim; j++)
            images[i * dim + j] = buf[j] / 255.0f;
    }

    free(buf);
    fclose(f);
    *n_out = n;
    return images;
}

/*
 * Load labels from IDX1 file.
 * Returns int array [n].
 */
int *mnist_load_labels(const char *path, int *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

    uint32_t magic = read_be32(f);
    if (magic != 0x00000801) { fprintf(stderr, "Bad label magic: %s\n", path); exit(1); }

    int n = (int)read_be32(f);

    int     *labels = (int *)malloc(n * sizeof(int));
    uint8_t *buf    = (uint8_t *)malloc(n);
    fread(buf, 1, n, f);
    for (int i = 0; i < n; i++) labels[i] = (int)buf[i];

    free(buf);
    fclose(f);
    *n_out = n;
    return labels;
}
