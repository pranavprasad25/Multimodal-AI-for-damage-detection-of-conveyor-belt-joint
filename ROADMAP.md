# SIH26008 roadmap

The [project to-do list](TODO.md) contains all 40 tasks, their dependencies, and their completion criteria. The [repository issue list](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues) is where the team works on current assignments.

## 01 Dataset audit and setup

The team can reproduce the dataset audit and knows the exact inputs and supported labels for the first sensor model.

## 02 Sensor model and manual inference

A teammate can train or load the saved sensor pipeline, enter fresh readings in the documented units, and reproduce the held-out evaluation.

## 03 Camera model

A trained vision checkpoint returns localized predictions on images from held-out sequences.

## 04 Multimodal fusion and replay

The team can replay both branches through documented fusion rules and verify behavior for missing inputs. Paired performance will be measured after bench collection.

## 05 Dashboard and local backend

The local dashboard loads a recorded run and explains the condition output, evidence, and sensor or camera availability.

## 06 Bench validation and SIH demo

The bench demo has synchronized recordings, measured results, a replay fallback, and a handover another teammate can follow.
