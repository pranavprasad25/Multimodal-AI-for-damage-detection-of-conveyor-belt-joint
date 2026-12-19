# Project to-do list

This checklist tracks all 40 SIH26008 project tasks. Each `T` number identifies a checklist item and stays the same as GitHub issues are opened and closed.

## Current assignments

The 18 December handover preserves the open acceptance checks from the previous round. The issue descriptions distinguish work that can start offline from checks requiring an independent operator, verified data or lab approval.

| Team member | First assignment | Second assignment |
| --- | --- | --- |
| Pramit | [#136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136) Package the offline demo and verify a second operator can run it | [#137](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/137) Record the actual rig inventory, lab approval and run register |
| Mithun | [#138](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/138) Verify complete BeltCrack sequences and measure missed cracks | [#139](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/139) Audit joint identification and camera coverage per setting |
| Rohit | [#140](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/140) Calibrate healthy runs and check unsupported settings | [#141](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/141) Freeze a reviewed, paired recording set |
| Pranav | [#142](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/142) Measure clock drift and unusable sensor windows | [#143](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/143) Compare sensor, camera and fusion results and decide demo readiness |

## Daily review

1. Review the evidence or pull request linked from each active issue.
2. Check off the matching item in this file once its completion criteria are met, then close the issue.
3. Pick the next unchecked task whose dependencies are ready. Open one issue for it, include its `T` number, and assign the teammate who will take it.

The [offline dashboard rehearsal](docs/dashboard_recovery.md) passed. A second operator still needs to repeat it. Use the [bench plan](docs/bench_capture_plan.md) to collect lab approval before any physical capture. Complete the camera and timing checks before calibration, then freeze the paired runs before comparison. Keep the [partial BeltCrack checkpoints](docs/beltcrack_run_record.md) out of the demo.

## 01 Dataset audit and setup

The team can reproduce the dataset audit and knows the exact inputs and supported labels for the first sensor model.

- [x] **T01. Set up the software-only development environment** · [#43](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/43)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** Can start immediately.
  - **Work** Add a minimal Python environment, dependency instructions, and a place for local configuration in the implementation repo. Document one setup procedure for the team's Windows machines and how to verify the environment.
  - **Done when** A teammate can clone the implementation repo, install dependencies, and run a basic import check. Generated files, environments, raw datasets, and weights are ignored where appropriate.

- [x] **T02. Inventory dataset sources and redistribution terms** · [#50](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/50)
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** Can start immediately.
  - **Work** Record the supplied-file status and inventory the Figshare CSV, BeltCrack, and separately identified supplementary options. Record source URL, version, usage terms, intended branch, and known access or size constraints for each source.
  - **Done when** The source manifest identifies which files can be shared and how teammates retrieve the others. The public implementation repo contains source documentation without restricted raw files.

- [x] **T03. Audit the original coal-mine conveyor CSV** · [#65](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/65)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T02
  - **Work** Verify the expected 150 rows, headers, blanks, duplicates, label counts, units, and value ranges on the actual downloaded file. Record the missing vibration, timestamps, run identifiers, and splice-specific rupture outcomes.
  - **Done when** The audit records the five operating states and units for each measured column. The original CSV is preserved and the report identifies what the available rows can support.

- [x] **T04. Agree on local dataset paths and a shared file manifest** · [#43](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/43)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T02
  - **Work** Document where each teammate stores raw files, processed outputs, and checkpoints outside the public Git history. Record checksums where available and give loader paths through config or command-line flags.
  - **Done when** A teammate can find and validate the same raw CSV without hard-coded machine paths. Missing or unlicensed files have a documented retrieval path or a recorded blocker.

- [x] **T05. Find a usable vibration benchmark for later experiments** · [#61](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/61)
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T02
  - **Work** Check the lab belt-drive source and any accessible real supplementary datasets for downloadable files, units, grouping IDs, and labels. Document which measurements are simultaneous and keep bearing or drive data separate from mine-conveyor data.
  - **Done when** There is a source-and-feature table with acquisition status for each candidate. The report identifies whether any accessible source supports a justified vibration benchmark and explains the remaining gaps.

- [x] **T06. Verify and stage a BeltCrack download for the vision work** · [#51](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/51)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T02, T04
  - **Work** Plan storage for one complete subset, including all archive parts and extraction space. Check source license and checksums where published, then inspect the extracted image and annotation layout.
  - **Done when** Record which subset is staged and sample the original annotations against a few images. If download access is blocked, document the exact blocker and the minimum authorized sample needed to proceed.

- [x] **T07. Freeze the first sensor model's inputs and prediction target** · [#66](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/66)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T03
  - **Work** Define the v1 features as belt speed in m/s, motor temperature in °C, and motor current in A, subject to the audit. Define the five supported class names and keep the operating-state prediction separate from future rupture forecasting.
  - **Done when** The input order, units, label map, and known limitations are written and agreed on. The manual CLI and model metadata use the same contract.

## 02 Sensor model and manual inference

A teammate can train or load the saved sensor pipeline, enter fresh readings in the documented units, and reproduce the held-out evaluation.

- [x] **T08. Build reproducible sensor CSV preprocessing** · [#42](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/42)
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T01, T03, T04, T07
  - **Work** Normalize headers and translate labels while preserving a mapping to the original source. Validate numeric types, blanks, unknown labels, and source provenance before exporting features.
  - **Done when** A clean run produces the same processed table from the same raw checksum. Preprocessing reports rejected rows and keeps the original CSV untouched.

- [x] **T09. Create fixed sensor splits and check for leakage** · [#42](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/42)
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T08
  - **Work** Use a seeded stratified split for this CSV and keep a record of the selected row IDs. Check exact duplicates across splits and document the limitations caused by missing machine and run IDs. Define grouped splitting for future sources that provide run or machine identifiers.
  - **Done when** Train, validation where used, and test inputs can be recreated from a split manifest. The evaluation states that the CSV is exploratory and cannot verify independence by run.

- [x] **T10. Train a simple supervised sensor baseline** · [#44](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/44)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T08, T09
  - **Work** Fit a majority-class baseline and a small Random Forest using the agreed features. Use training folds for any tuning and keep the frozen test rows for final comparison.
  - **Done when** Training runs reproducibly and records the config, seed, and selected features. Both baselines produce predictions for the same held-out rows.

- [x] **T11. Evaluate the first sensor classifier** · [#53](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/53)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T10
  - **Work** Report precision, recall, macro F1, confusion matrix, and normal-row false alarm rate with denominators. Inspect misclassifications and document how balanced source labels differ from operating prevalence.
  - **Done when** The report ties each predicted label to the actual source label map. The report describes fault-state classification and the limits of the row-level evaluation.

- [x] **T12. Export the trained sensor pipeline and input metadata** · [#44](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/44)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T10, T11
  - **Work** Save fitted preprocessing and classifier together with dependency versions, feature names and units, labels, and metrics. Record checkpoint provenance and provide a retrieval path for the team.
  - **Done when** A fresh Python process loads the artifact and reproduces predictions on saved examples. Manual inference can read its input contract from the saved metadata.

- [x] **T13. Build the manual sensor-input prediction command** · [#44](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/44)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T12
  - **Work** Prompt for speed, motor temperature, and current with units, and call the saved pipeline on the newly entered values. Display the predicted operating class and any documented inspection indicator the model supports.
  - **Done when** A teammate can enter a fresh numerical sample and obtain a genuine model prediction. Input formatting and range checks give actionable errors, and the command uses the saved feature order.

- [x] **T14. Test preprocessing parity and invalid manual inputs** · [#52](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/52)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T08, T13
  - **Work** Exercise missing, nonnumeric, swapped-column, and out-of-range examples. Compare the CLI and direct pipeline outputs for the same valid inputs.
  - **Done when** Tests verify that the CLI invokes the trained pipeline with the documented features. Invalid inputs are rejected or clearly flagged without fabricated predictions.

- [x] **T15. Evaluate a healthy-only vibration anomaly baseline when data supports it** · [#62](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/62)
  - **Evidence** [Held-out vibration benchmark](docs/vibration_anomaly_benchmark.md), using 27 verified Mendeley recordings.
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T05, T09
  - **Work** For an accessible benchmark, document accelerometer units, sample rate, run IDs, and window features such as RMS and peak-to-peak. Fit a healthy threshold and Isolation Forest when suitable, and evaluate on separate runs.
  - **Done when** A report identifies the dataset and whether the anomaly model improved the benchmark. If a suitable raw file is unavailable, document the blocker without delaying the supervised CSV milestone.

- [x] **T16. Run the first sensor milestone from a clean clone** · [#63](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/63) · [#64](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/64)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T11, T12, T13, T14
  - **Work** Write the exact commands for preparation, training, evaluation, and manual inference. Ask a teammate to execute the flow and record setup errors and the final outputs.
  - **Done when** A teammate can enter new readings and get the same output format from a clean setup. The reproduction record links the dataset version, split, checkpoint, and evaluation.

## 03 Camera model

A trained vision checkpoint returns localized predictions on images from held-out sequences.

- [x] **T17. Build the OpenCV belt image preparation script** · [#41](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/41)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T01
  - **Work** Start with an available belt image and load, crop, and resize it using explicit settings. Save a preview and handle unreadable paths and invalid crop regions.
  - **Done when** A teammate can run the script on two images and inspect the outputs locally. Image coordinates and resizing choices are documented for the detection branch.

- [ ] **T18. Convert BeltCrack COCO annotations to YOLO format** · [#59](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/59)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T06, T17
  - **Work** Map the source crack category and convert pixel boxes into normalized YOLO coordinates. Render sample boxes over the images and preserve author attribution and original annotations.
  - **Done when** Converted labels have valid bounds and agree with the source on a reviewed sample. The conversion reports skipped or invalid annotations and never fabricates missing classes.

- [ ] **T19. Prepare sequence-level vision splits** · [#60](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/60)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T06, T18
  - **Work** Use the author's supplied sequence splits where available and record every sequence assignment. Check for duplicate images, absent labels, class mapping, and overlap between train and test.
  - **Done when** An auditable manifest keeps adjacent frames from the same sequence in a single split. The training config references those exact split files.

- [ ] **T20. Fine-tune the first conveyor crack detector** · [#79](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/79)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T16, T18, T19
  - **Work** Start from the selected pretrained detector with a documented image size, seed, and training config. Save the checkpoint and log relevant training environment and dataset versions.
  - **Done when** Training completes with a checkpoint that can be loaded independently. Predictions on a held-out sequence demonstrate the correct class mapping.

- [ ] **T21. Evaluate crack detection on unseen sequences** · [#82](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/82)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T20
  - **Work** Report precision, recall, and detection mAP on the locked test split. Review misses from small cracks, blur, and low light and false positives from seams or belt texture.
  - **Done when** The report includes representative correct predictions, misses, and false positives. Metrics describe the single supported crack class and point to the exact checkpoint.

- [ ] **T22. Deliver a photo-to-prediction command** · [#93](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/93)
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T20, T21
  - **Evidence** [Photo prediction command](docs/photo_to_crack.md). Validation against a qualified BeltCrack checkpoint depends on [#138](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/138).
  - **Work** Accept an image path and emit defect boxes, class, confidence, and an optional annotated image. Use the same preprocessing and class mapping as the trained detector.
  - **Done when** A teammate can test an unseen photo and view the annotated result. The command handles unreadable images and images with no detections.

## 04 Multimodal fusion and replay

The team can replay both branches through documented fusion rules and verify behavior for missing inputs. Paired performance will be measured after bench collection.

- [ ] **T23. Define a common sensor and vision result schema** · [#78](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/78)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T12, T22
  - **Work** Define stable fields for model version, source, time, joint or pass ID when available, evidence, and data quality. Keep class probabilities, anomaly scores, and image confidence identifiable by branch.
  - **Done when** Both model adapters can emit the documented payload. Schema validation covers absent inputs, absent joint IDs, and unknown data quality.

- [ ] **T24. Define synchronization and replay input records** · [#80](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/80)
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T23
  - **Work** Define keys, time units, source IDs, and tolerances for linking images and vibration windows from a single joint pass. Specify how replay identifies simulated fixtures and future real synchronized records.
  - **Done when** The replay contract rejects accidental joins between unrelated datasets. A small fixture demonstrates valid matching and out-of-tolerance input.

- [ ] **T25. Implement explainable fusion and inspection status rules** · [#83](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/83)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T23, T24
  - **Work** Start with documented rules that use sensor evidence, visual evidence, persistence, and availability. Define score direction and warning levels for inspection and preserve high-confidence evidence from either branch.
  - **Done when** Each output includes the contributing evidence and the reason for the alert. Missing or stale input produces an explicit degraded-data status.

- [x] **T26. Build a labeled simulation suite for fusion edge cases** · [#81](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/81)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Fixtures** [Synthetic replay cases](tests/fixtures/fusion_replay_cases.json). Each case is a fixed simulated run with a reason and expected result per pass. Run `python -m pytest tests/test_fusion_replay_fixtures.py -q` to check T24 matching and T25 decisions, reasons, and retained evidence. Results cover inspection logic on constructed examples.
  - **Dependencies** T24, T25
  - **Work** Create minimal replay cases for normal input, sensor-only change, visible damage, missing frames, and conflicting evidence. Mark every synthetic fixture and retain its origin and expected output.
  - **Done when** Tests cover each required branch and missing-input case. Simulation results are reported as checks of alert logic.

- [x] **T27. Write the real-data evaluation protocol for fusion** · [#76](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/76)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Evidence** [Paired fusion evaluation protocol](docs/paired_fusion_evaluation_protocol.md). Measured results depend on paired bench recordings.
  - **Dependencies** T21, T25
  - **Work** Define sensor-only, vision-only, and fused runs over the same future synchronized test recordings. Specify event recall, false alerts per hour, correct joint identification, and lead time to a predefined bench endpoint.
  - **Done when** The protocol defines holdout units and metrics before hardware recordings are collected. The tracker identifies the paired-data evidence needed before claiming that fusion improves results.

- [x] **T28. Create one offline replay command for both models** · [#92](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/92)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T22, T23, T25, T26
  - **Work** Load each versioned checkpoint and process a saved sample or clearly labeled fixture with optional inputs. Return both branch outputs, evidence references, and the condition result in one event.
  - **Done when** A teammate can repeat the replay from the documented command. The output distinguishes real single-branch samples from simulated paired cases.

## 05 Dashboard and local backend

The local dashboard loads a recorded run and explains the condition output, evidence, and sensor or camera availability.

- [x] **T29. Design the dashboard views around operator decisions** · [#104](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/104)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Design** [Operator dashboard wireframes, field map, and API handoff](docs/operator_dashboard_design.md).
  - **Dependencies** T16, T21, T28
  - **Work** Define views for joint or run selection, latest condition, defect evidence, sensor trends, and recent alerts. Specify states for unavailable sensors, no detections, and missing model artifacts.
  - **Done when** Wireframes and interaction notes use the fields provided by the replay schema. An operator can find why a warning appeared and which evidence was available.

- [x] **T30. Implement local storage for inspection events** · [#95](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/95)
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T23, T28
  - **Work** Store timestamps, source and model versions, condition bands, evidence references, and quality flags locally. Support ordered replay and stable event IDs.
  - **Done when** Replaying a recorded run preserves event order and avoids duplicate events on a retry. Records can be retrieved without an external service.

- [x] **T31. Expose local inference and saved-run endpoints** · [#103](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/103)
  - **API** [Submit a sample and read saved inspection runs](docs/local_inspection_api.md).
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T28, T30
  - **Work** Implement the minimum API needed to submit a validated sample, retrieve events, and query data availability. Use the shared model pipeline and return validation errors consistently.
  - **Done when** The API matches the agreed output schema and covers valid and invalid input examples. Tests verify that the endpoints load real checkpoints where applicable.

- [x] **T32. Connect the dashboard to replay and the local API** · [#107](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/107)
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Demo** [Launch and exercise the dashboard](docs/local_inspection_api.md#operator-dashboard-demo).
  - **Dependencies** T29, T31
  - **Work** Build the agreed views and display linked vision and sensor evidence when present. Show the originating run, capture time, quality state, and reason alongside each alert.
  - **Done when** A saved scenario appears end-to-end with a clear alert explanation. The interface renders absent or degraded input states clearly.

- [ ] **T33. Verify the local demo and recovery paths**
  - [Clean-checkout recovery test](docs/dashboard_recovery.md) and [offline handover v1.0](docs/offline_demo_handover.md). See the [evidence log](docs/offline_demo_evidence.md) for independent walkthrough status.
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T28, T32
  - **Work** Check fresh-clone setup, offline replay, missing checkpoints, invalid inputs, and recovery after restarting the local app. Write a short launch checklist and choose a known-good replay recording or fixture.
  - **Done when** Another teammate can start the local demo using the checklist. The test log records timing, failures, and the expected recovery steps.

## 06 Bench validation and SIH demo

The bench demo has synchronized recordings, measured results, a replay fallback, and a handover another teammate can follow.

- [ ] **T34. Prepare the guarded bench integration and sensor plan**
  - [Draft inventory, lab approval fields and recording sheet](docs/bench_capture_plan.md). Real rig details and approval remain open.
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T27, T33
  - **Work** Once the team has access to a bench rig, document its available sensors, mounts, operating conditions, and lab-approved test procedure. Choose the observable bench cases and agree on the recorded units and channels.
  - **Done when** The rig inventory identifies which measurements can actually be collected. The approved capture plan includes healthy comparison runs and safe test cases.

- [ ] **T35. Set up the camera view and joint identification on the bench**
  - **Planned owner** Mithun (`mithunkarthik07`)
  - **Dependencies** T34
  - **Work** Position the camera and lighting to obtain a clear image of the splice and use a reference marker or encoder event to identify passes. Check blur and field of view at the approved test speeds and keep the marker out of the defect crop where practical.
  - **Done when** Saved frames show a readable joint region at each proposed speed. The recorded evidence links each tested pass to the correct joint or reference marker.

- [ ] **T36. Build the sensor logger and synchronize it with video**
  - **Fixture and logger** [Capture contract, replay command and timing audit](docs/bench_sensor_log.md). Physical timing validation is tracked in [#142](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/142).
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T24, T34, T35
  - **Work** Log device times, sample sequence numbers, and encoder or reference events from the available sensors. Verify a shared timing event and document observed frame offset and dropped samples.
  - **Done when** A capture log matches images and sensor windows from the same pass. Clock drift and invalid or dropped samples are detectable in the recording.

- [ ] **T37. Calibrate a healthy baseline on the bench belt**
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T36
  - **Work** Record healthy repeats at two approved speeds and a fixed load as a starting plan. Fit or calibrate on designated healthy runs, tune alerts separately, and reserve an unseen healthy run for each setting.
  - **Done when** The baseline is tied to sensor mounting, units, operating setting, and run manifest. The dashboard can identify operating conditions outside the calibration data.

- [ ] **T38. Collect and label paired bench validation runs**
  - [Freeze and verify the recording split](docs/t38_paired_splits.md). The synthetic example is verified. Approved recordings remain open.
  - **Planned owner** Rohit (`Rohith-N-M`)
  - **Dependencies** T27, T35, T36, T37
  - **Work** Record synchronized healthy runs and lab-approved known-condition trials with joint IDs and observation notes. Label using independent inspection or known sample conditions, then freeze the holdout recordings.
  - **Done when** The dataset manifest links source files, labels, and split roles for each run. The documentation distinguishes visual proxies and actual observed specimen conditions.

- [ ] **T39. Measure end-to-end detection and joint localization**
  - [Run the three-way offline comparison](docs/paired_fusion_evaluation_protocol.md#run-the-offline-comparison). Bench results remain open.
  - **Planned owner** Pranav (`pranavprasad25`)
  - **Dependencies** T27, T32, T37, T38
  - **Work** Compare sensor-only, camera-only, and fusion on the same held-out paired runs. Report event recall, false alerts, joint identification, latency, and lead time when a predefined bench endpoint exists.
  - **Done when** Results are tied to a fixed dataset and model version with failures explained. The conclusions describe bench performance and identify the additional evidence needed for mine forecasting.

- [ ] **T40. Prepare the SIH demo, evidence pack, and handover**
  - [Offline handover v1.0](docs/offline_demo_handover.md) · [Evidence log](docs/offline_demo_evidence.md) · [#136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136).
  - **Planned owner** Pramit (`pramitm1910-droid`)
  - **Dependencies** T33, T39
  - **Work** Package the reproducible launch steps, checkpoints, permitted demo data, model and dataset notes, and final metrics. Prepare a live sequence and a replay backup with the team's limitations presented clearly.
  - **Done when** A teammate completes the demo and replay from the handover checklist. The evidence pack includes attribution, known gaps, and what remains for an industrial pilot.
