#include "common-context.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// relu(softcap*tanh(scale*x))^2; scale_in and scale_out are the two GGML_OP_SCALE nodes, dst the GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_in, ggml_tensor * scale_out);
