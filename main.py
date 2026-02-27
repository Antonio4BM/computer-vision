import numpy as np

def padding(X: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.pad(X, ((0, 0), (0, 0), (height, height), (width, width)))


def convolution_2d(
        output_c: int,
        image: np.ndarray,
        kernel_size: int,
        strides: int,
        pad: int
) -> np.ndarray:
    
    n, _, h, w = image.shape

    W = np.random.random_sample((output_c, kernel_size, kernel_size))
    b = np.random.random_sample((output_c,))

    image = padding(image, pad, pad)

    new_h = ((h + 2 * pad - kernel_size) // strides) -1
    new_w = ((w + 2 * pad - kernel_size) // strides) -1

    img_out = np.zeros((n, output_c, new_h, new_w))

    for k in range(n):
        for l in range(output_c):
            for i in range(new_h):
                for j in range(new_w):

                    i_start = i * strides
                    j_start = j * strides

                    patch = image[
                        k,
                        :,
                        i_start:i_start+kernel_size,
                        j_start:j_start+kernel_size
                    ]

                    img_out[k,l,i,j] = (np.sum(patch * W[l]) + b[l])

    return img_out




image = np.random.random_sample((1,3,7,7))

out_image = convolution_2d(6, image, 2, 1, 0)

print(out_image.shape)

