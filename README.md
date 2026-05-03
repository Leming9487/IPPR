# IPPR ALPR Baseline

Hybrid Malaysian ALPR prototype:

1. MATLAB preprocesses the input image with CLAHE and top-hat morphology.
2. MATLAB localizes the plate with vertical edges, morphology, connected components, and geometric scoring.
3. MATLAB deskews the selected crop with a Radon transform.
4. PaddleOCR reads the deskewed crop through `paddle_ocr_single_crop.py`.

Run the UI from MATLAB:

```matlab
cd('D:\Codex')
launch_hybrid_alpr_ui
```

Required local runtime:

- MATLAB with Image Processing Toolbox.
- Local Python/PaddleOCR environment at `.venv-paddleocr310`.
- The `.venv-paddleocr310` launcher currently depends on `.pyenv`, so both local folders must remain on the machine even though they are ignored by git.

Current known limitation:

- SRP crops are generally recognized well.
- DRP-like background regions can be selected incorrectly by the heuristic localizer. Future work should add multi-candidate validation and stricter OCR/plate-format feedback.

