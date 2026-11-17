# Patches for code outside this repository

`ltx-runner-ic-lora-end-image.patch`: for the LTX runner checkout (`ltx-2-mlx-xoc`). The layout-control pipeline
(`ic-lora`) crashed when a shot also had an image at a frame other than 0 (an end picture): "Cannot reshape array of
size 1253376 into shape (1,16,18,32,128)". Its second pass only dropped appended tokens for the control-aware refine;
an end picture appends tokens too. The patch always keeps just the generation tokens, which is a no-op when nothing
was appended.

    cd <runner checkout> && git apply --check <engine>/patches/ltx-runner-ic-lora-end-image.patch && git apply <engine>/patches/ltx-runner-ic-lora-end-image.patch

Apply it between renders, never while one is running. Checked 17 Nov 2026 that it applies; not yet proven by a render.
