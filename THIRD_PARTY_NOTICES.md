# Third-Party Notices

This repository (`selfloop-rl`) incorporates and adapts recurrent-depth Qwen4 adapter,
checkpoint-conversion, and vLLM plugin components from:

- **Project:** `jasontitus/loopedqwen-next` (and `sliderforthewin/Looped-Qwen4-35B-A3B`)
- **Author / Copyright:** Copyright (c) 2026 Jason Titus
- **License:** MIT License

Specifically, the modules under `selfloop_rl/qwen4_adapter/` (`loop_math.py`,
checkpoint conversion utilities in `qwen4_moe_loop.py`, and `vllm_plugin/`)
are adapted from `loopedqwen-next` under the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
