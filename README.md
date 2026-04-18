# FunASR OpenVINO Runtime

[中文文档](README_zh.md)

OpenVINO-based inference runtime for [FunASR](https://github.com/modelscope/funasr) speech recognition models, with Intel GPU acceleration.

## Features

- **Multi-model support**: Paraformer, SenseVoice, VAD (FSMN), Punctuation (CT-Transformer)
- **Intel GPU acceleration**: Automatic reshape + recompile for dynamic shapes
- **Quantized inference**: INT8 quantized model support via OpenVINO
- **Drop-in replacement**: Compatible API with `funasr-onnx`

## Installation

```bash
pip install -e .
```

### Dependencies

- Python >= 3.8
- OpenVINO >= 2024.0.0
- librosa, scipy, numpy, kaldi-native-fbank, PyYAML, jieba, sentencepiece

## Quick Start

### SenseVoice (recommended for GPU)

```python
from funasr_openvino import SenseVoiceSmall

# CPU inference
model = SenseVoiceSmall("iic/SenseVoiceSmall-onnx", quantize=True)
result = model("test.wav")

# Intel GPU inference (automatic reshape for dynamic shapes)
model = SenseVoiceSmall("iic/SenseVoiceSmall-onnx", quantize=True, device_id="0")
result = model("test.wav")
```

### Paraformer

```python
from funasr_openvino import Paraformer

model = Paraformer(
    "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx",
    quantize=True,
)
result = model("test.wav")
```

### VAD + Punctuation

```python
from funasr_openvino import Fsmn_vad, CT_Transformer

vad = Fsmn_vad("damo/speech_fsmn_vad_zh-cn-16k-common-onnx", quantize=True)
punc = CT_Transformer("damo/punc_ct-transformer_cn-en-common-vocab471067-large-onnx", quantize=True)
```

## Device Options

| `device_id` | Device |
|---|---|
| `"-1"` (default) | CPU |
| `"0"` | Intel GPU |
| `"GPU"` | Intel GPU |
| `"NPU"` | Intel NPU |
| `"AUTO"` | Auto-select |

## GPU Reshape Mechanism

SenseVoice automatically handles dynamic shapes on Intel GPU:

1. On first inference, the model is reshaped to match the actual input shape
2. Subsequent inferences with the same audio length reuse the cached compiled model
3. When audio length changes, the model is automatically reshaped and recompiled

This avoids the i64/i32 type mismatch issue that affects Paraformer on GPU.

## Project Structure

```
funasr_openvino/
  __init__.py               # Public API
  session.py                # OpenVINO session with reshape support
  sensevoice_bin.py         # SenseVoice model
  paraformer_bin.py         # Paraformer / ContextualParaformer / SeacoParaformer
  paraformer_online_bin.py  # Streaming Paraformer
  vad_bin.py                # VAD (FSMN) offline & online
  punc_bin.py               # Punctuation (CT-Transformer)
  utils/                    # Shared utilities
    frontend.py             # Audio frontend (fbank, LFR, CMVN)
    e2e_vad.py              # E2E VAD post-processing
    utils.py                # Tokenizers, helpers
    ...
```

## License

MIT
