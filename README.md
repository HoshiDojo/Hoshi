# Introduction
Hoshi is a hybrid framework for critical metascience, epistemic engineering, frontier science, post-normal science, and anomalistics. It's engineered for real-time, multi-scale simulations/games. The following reports guide the physics implementation:

- [Blind Spots in Current Physics: Probe Reference](docs/CurrentPhysicsBlindSpots.md)
- [Hidden Assumptions in Fundamental Physics: A Dialectical Audit](docs/FundamentalAssumptions.md)

The implementation integrates Julia and SDL3 capabilities. The code uses Coefficient32, which is a strict cross-vendor version of IEEE 754 floating-point numbers, for hardware-agnostic determinism. Compute shaders avoid built-in transcendental functions (sin, cos) for strict bit-exactness across GPU vendors by using precise polynomial approximations (like REMEZ). Validation logic for the geometric algebra code is based on matrix isomorphism.
