# Multimodal AI for damage detection of conveyor-belt joint

A Smart India Hackathon (SIH26008) project by Code Syndicate 6. The goal is to detect early signs of damage in conveyor-belt joints and help operators identify which joint needs inspection.

## Proposed approach

- Use a fixed camera to capture each joint as it passes the inspection point and detect visible cracks and tears.
- Record vibration, belt speed and position, and temperature. Compare readings with a healthy baseline calibrated on the bench conveyor.
- Match images and sensor readings from the same joint pass. Show the joint ID, evidence, and inspection alert on a local dashboard.

## Project status

The first milestone is a software-only sensor model that predicts an operating condition from fresh terminal input. The [project to-do list](TODO.md) tracks the full backlog and current assignments. The [roadmap](ROADMAP.md) summarizes the milestone goals.

## License

The project's original code and documentation are released under the MIT License. Third-party datasets, libraries, and model weights have their own terms. See [LICENSE](LICENSE).
