#pragma once
// A fast int8 CONV_2D kernel for TensorFlow Lite Micro, for the 1D convolutions
// of the stroke model (Keras Conv1D becomes CONV_2D on a 1 x W "image").
//
// The library's reference kernel handles every shape with 4D index arithmetic
// for each multiply, about 85 cycles per multiply-accumulate on the ESP32-S3:
// 46 of the 48 ms of an inference. This kernel keeps the library's own Init and
// Prepare (so the per-channel requantization factors are computed exactly as
// before) and replaces only the inner loop for height-1, stride-1, undilated
// int8 convolutions; it uses the same MultiplyByQuantizedMultiplier rounding, so
// the results are bit-exact with the reference kernel. Any other case falls back
// to the reference kernel.
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace TT {
namespace fastconv {

inline void *Init(TfLiteContext *context, const char *, size_t) {
    return context->AllocatePersistentBuffer(context, sizeof(tflite::OpDataConv));
}

inline TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *node) {
    const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, tflite::kConvInputTensor);
    const TfLiteEvalTensor *filter = tflite::micro::GetEvalInput(context, node, tflite::kConvWeightsTensor);
    const TfLiteEvalTensor *bias =
        (tflite::NumInputs(node) == 3) ? tflite::micro::GetEvalInput(context, node, tflite::kConvBiasTensor) : nullptr;
    TfLiteEvalTensor *output = tflite::micro::GetEvalOutput(context, node, tflite::kConvOutputTensor);
    const auto &params = *reinterpret_cast<TfLiteConvParams *>(node->builtin_data);
    const auto &data = *static_cast<const tflite::OpDataConv *>(node->user_data);

    const tflite::RuntimeShape in_shape = tflite::micro::GetTensorShape(input);
    const tflite::RuntimeShape f_shape = tflite::micro::GetTensorShape(filter);
    const tflite::RuntimeShape out_shape = tflite::micro::GetTensorShape(output);
    const bool fast = input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 &&
                      (bias == nullptr || bias->type == kTfLiteInt32) && in_shape.DimensionsCount() == 4 &&
                      in_shape.Dims(1) == 1 && f_shape.Dims(1) == 1 && out_shape.Dims(1) == 1 &&
                      params.stride_width == 1 && params.stride_height == 1 &&
                      params.dilation_width_factor == 1 && params.dilation_height_factor == 1;
    if (!fast) {
        if (input->type != kTfLiteInt8) return kTfLiteError;
        tflite::reference_integer_ops::ConvPerChannel(
            tflite::ConvParamsQuantized(params, data), data.per_channel_output_multiplier,
            data.per_channel_output_shift, in_shape, tflite::micro::GetTensorData<int8_t>(input), f_shape,
            tflite::micro::GetTensorData<int8_t>(filter), tflite::micro::GetTensorShape(bias),
            tflite::micro::GetOptionalTensorData<int32_t>(bias), out_shape,
            tflite::micro::GetTensorData<int8_t>(output));
        return kTfLiteOk;
    }

    const int batches = in_shape.Dims(0);
    const int in_w = in_shape.Dims(2), in_c = in_shape.Dims(3);
    const int k_w = f_shape.Dims(2), out_c = f_shape.Dims(0);
    const int out_w = out_shape.Dims(2);
    const int pad = data.padding.width;
    const int32_t in_off = -data.input_zero_point;
    const int32_t out_off = data.output_zero_point;
    const int32_t act_min = data.output_activation_min, act_max = data.output_activation_max;
    const int8_t *in_all = tflite::micro::GetTensorData<int8_t>(input);
    const int8_t *filt = tflite::micro::GetTensorData<int8_t>(filter);
    const int32_t *b = bias ? tflite::micro::GetOptionalTensorData<int32_t>(bias) : nullptr;
    int8_t *out_all = tflite::micro::GetTensorData<int8_t>(output);
    const int32_t *mult = data.per_channel_output_multiplier;
    const int32_t *shift = data.per_channel_output_shift;

    for (int n = 0; n < batches; ++n) {
        const int8_t *in = in_all + n * in_w * in_c;
        int8_t *out = out_all + n * out_w * out_c;
        for (int ox = 0; ox < out_w; ++ox) {
            const int x0 = ox - pad;
            const int k_lo = x0 < 0 ? -x0 : 0;                       // taps inside the input only
            const int k_hi = (x0 + k_w > in_w) ? in_w - x0 : k_w;
            for (int oc = 0; oc < out_c; ++oc) {
                const int8_t *f = filt + oc * k_w * in_c;
                int32_t acc = 0;
                for (int k = k_lo; k < k_hi; ++k) {
                    const int8_t *ip = in + (x0 + k) * in_c;
                    const int8_t *fp = f + k * in_c;
                    for (int c = 0; c < in_c; ++c) acc += fp[c] * (ip[c] + in_off);
                }
                if (b) acc += b[oc];
                acc = tflite::MultiplyByQuantizedMultiplier(acc, mult[oc], shift[oc]) + out_off;
                acc = acc < act_min ? act_min : acc > act_max ? act_max : acc;
                out[ox * out_c + oc] = static_cast<int8_t>(acc);
            }
        }
    }
    return kTfLiteOk;
}

}  // namespace fastconv

inline TfLiteRegistration RegisterFastConv1D() {
    return tflite::micro::RegisterOp(fastconv::Init, tflite::ConvPrepare, fastconv::Eval);
}
}  // namespace TT
