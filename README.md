# RMAI
Python image processing for authorized visible watermark removal.

Upload images to input/ and a PNG watermark template to templates/watermark.png using GitHub's Add file menu. Run Actions > Process images, or push changes to input/. Download the resulting ZIP artifact.

The template should be a tight crop of the visible mark at its original scale. Matching is approximate; review output manually. Only process images you have permission to modify.

SynthID status is reported as unknown: no compatible verified detector is bundled. No claim of detection or removal is made. Original images remain in Git history; avoid uploading sensitive images.
