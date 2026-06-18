# Surface Detection from Image — Samsung PRISM

> AI/ML project developed as part of the **Samsung PRISM** (Pro-Industry Student Mentorship) programme, mentored by Samsung R&D engineers.

---

## Problem Statement

Augmented Reality (AR) apps on Android devices rely on **Google ARCore** to detect surfaces and place virtual objects in the real world. ARCore works by continuously processing camera frames alongside device sensor data — which generates significant heat, forcing users to close the app after short periods of use.

The goal of this project was to build a **lighter, more efficient surface detection model** that could understand and classify real-world surfaces from camera images alone, reducing computational overhead and enabling longer AR sessions on mobile devices.

---

## What It Does

- Detects and segments surfaces from RGB camera images in real time
- Classifies surface types (floor, wall, table, etc.) to enable accurate virtual object placement
- Differentiates between forward-facing and backward-facing surfaces
- Designed to run efficiently on mobile hardware without excessive heat generation

---

## Approach & Architecture

The project explored and implemented two state-of-the-art deep learning architectures for image segmentation:

### Mask R-CNN
- Used for **instance segmentation** — detecting and masking individual surface regions within a scene
- Trained to identify and differentiate multiple surface types within the same frame

### DeepLabV3
- Used for **semantic segmentation** — classifying every pixel in the image by surface type
- Chosen for its strong performance on scene understanding tasks with RGB images

### Pipeline
1. **Dataset curation** — collected and labelled images across different surface types and environments
2. **Model training** — trained both architectures, tested against ground truth, and fine-tuned
3. **Error analysis** — identified failure cases (e.g. low-light, reflective surfaces) and added handling
4. **Optimisation** — optimised pre/post-processing for time and memory efficiency on mobile hardware
5. **Live testing** — validated performance on real camera frames

---

## Tech Stack

| Area | Tools / Frameworks |
|---|---|
| Language | Python |
| ML Frameworks | TensorFlow, Keras |
| Models | Mask R-CNN, DeepLabV3 |
| Data | Custom curated RGB image dataset |
| Mobile App | Android |
| Reference | Google ARCore SDK |

---

## Results

- Target: BLEU-1 score > 40% on surface understanding tasks
- Target: >80% accuracy on generated validation datasets
- Model optimised for memory-efficient inference suitable for mobile deployment

---

## Project Timeline

| Phase | Duration | Key Activities |
|---|---|---|
| Kick-off | Month 1 | Edge detection concepts, literature review, existing architecture study |
| Milestone 1 | Month 2 | Set up codebases, designed surface understanding modules, curated dataset |
| Milestone 2 | Month 4 | Built and tested segmentation model, fine-tuned, live camera validation |
| Closure | Month 6 | Model and pipeline optimisation for mobile deployment |

---

## My Role

- Researched and implemented segmentation models (Mask R-CNN and DeepLabV3) in Python
- Curated and labelled training dataset for surface classification
- Tested model accuracy against ground truth and iterated on failure cases
- Contributed to mobile application development addressing AR heating issues
- Participated in team-wide research and progress reviews with Samsung mentor

---

## Programme

**Samsung PRISM** (Pro-Industry Student Mentorship) — a Samsung R&D initiative connecting university students with real industry problems, mentored directly by Samsung engineers.

- Mentor: Akhilesh Parmar, Samsung R&D
- Duration: 6 months (2022)
- Institution: M S Ramaiah Institute of Technology, Bangalore

---

## References

- [Google ARCore](https://developers.google.com/ar)
- [ARCore Performance Guidelines](https://developers.google.com/ar/develop/performance)
- Paper: *Data Augmentation for Visual Question Answering*
