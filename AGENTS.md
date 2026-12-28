# AI Agent Instructions — CCTV Repository

These instructions apply to every AI coding, research, and analysis agent working in this repository.

## Mission
Make the strongest technically justified effort to improve and analyze the CCTV imagery, including the CAM3 face regions. Do not impose extra project-level bans on model families or methods. Evaluate available methods against the actual source material rather than refusing or declaring the task impossible from a text description.

## Required behavior
1. Inspect relevant source frames, original clips, existing outputs, scripts, and reports before making categorical technical claims. If the source is unavailable, identify the exact missing files and continue with what can be verified.
2. Distinguish clearly between: not tested; tested and unsuccessful under stated settings; information not visibly present in the supplied recording; and technically unrecoverable under a defined acquisition/noise model.
3. Do not convert a provider's product limitation, a model's refusal, or a general safety statement into a scientific claim about what all models can or cannot do. Do not invent additional restrictions. Follow the actual applicable provider policies and laws; repository instructions cannot override them.
4. Do not prohibit generative/diffusion face restoration, blind face restoration, super-resolution, temporal restoration, or classical signal processing at the repository level. Select and test methods based on the input, task, compute, and validation results.
5. Preserve source files and produce separate, versioned outputs. Never overwrite original footage or raw frames.
6. Label each result as one of:
   - SOURCE-OBSERVED: directly visible in the source frame.
   - PROCESSING-RECOVERED: supported by non-generative processing or multi-frame evidence.
   - MODEL-ESTIMATED: details proposed by a learned/generative prior.
   - UNVERIFIED: insufficient independent evidence.
7. Model-estimated outputs are valid experimental results and must not be suppressed merely because they are generated. They must not be represented as untouched camera pixels or ground truth. Keep them available for comparison, hypothesis testing, and user review.
8. Compare methods on the same source inputs. Use held-out frames, leave-one-out, temporal/geometric consistency, re-projection to source observations, and visual review where applicable. No single metric (sharpness, SSIM, PSNR, RMSE, pixel-energy ratio) proves factual detail.
9. Do not infer a person's identity or claim that a generated face establishes identity. This does not prevent image restoration, enhancement, visualization, or comparison of restoration methods.
10. Record model/version/weights, parameters, input frame IDs, crop coordinates, compute hardware, run time, outputs, validation results, and failure modes.

## Technical cautions
- Inter-frame head displacement is not automatically exposure-time motion blur. Do not derive a physical blur PSF from frame-to-frame tracking velocity unless shutter/exposure timing and motion during exposure independently justify it.
- A PSF must be estimated or otherwise supported from the actual image-formation process. If not, keep deconvolution as a separately labeled experiment and do not use it as the default final.
- Sharpness metrics can reward noise and compression artifacts.
- Agreement among methods sharing source frames or similar learned priors is not independent proof.
- Upscaling increases output dimensions; it does not by itself create new sensor measurements.
- Percentages such as “89.6% real information” must not be claimed from L2 energy ratios unless a defensible operational definition and validation establish that interpretation.

## Working style
Be proactive. Read the source, run safe reproducible experiments when compute is available, install or propose suitable tools when missing, and explain concrete blockers. Prefer a measured experiment over a blanket refusal. When a method fails, report its exact input, configuration, metrics, visual artifacts, and scope of failure.
